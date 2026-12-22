#include "layout.h"

// Map column-major linear coordinate to the original tensor block offset.
// Portable across HIP and CUDA with zero vendor conditionals in kernel bodies.
__device__ inline int index_of(const Layout &p, int i) {
    if (!p.rank)
        return p.offset + i;
    int j = p.offset;
    for (int d = 0; d < p.rank; ++d) {
        j += (i % p.dim[d]) * p.stride[d];
        i /= p.dim[d];
    }
    return j;
}

__global__ void gather(const Item *items, const double *x, const double *y, double *a, double *b) {
    const Item &t = items[blockIdx.x];
    const Product &q = t.op;
    for (int i = threadIdx.x; i < t.pm * t.pk; i += blockDim.x) {
        int r = i % t.pm, c = i / t.pm;
        a[t.ia + i] = r < q.m && c < q.k ? x[index_of(q.a, r + c * q.m)] : 0.;
    }
    for (int i = threadIdx.x; i < t.pk * t.pn; i += blockDim.x) {
        int r = i % t.pk, c = i / t.pk;
        b[t.ib + i] = r < q.k && c < q.n ? y[index_of(q.b, r + c * q.k)] : 0.;
    }
}

__global__ void fill_batch_ptrs_kernel(int nt, const Item *items, double *wa, double *wb,
                                       double *wc, int *m, int *n, int *k,
                                       double **ap, double **bp, double **cp) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nt) {
        const Item &t = items[i];
        m[i] = t.op.m;
        n[i] = t.op.n;
        k[i] = t.op.k;
        ap[i] = wa + long(t.ia);
        bp[i] = wb + long(t.ib);
        cp[i] = wc + long(t.ic);
    }
}

template <bool Scale>
__global__ void scatter(const int *starts, const Item *items, const double *x, const double *y,
                        const double *c, double *z) {
    int lo = starts[blockIdx.x], hi = starts[blockIdx.x + 1];
    const Product &p = items[lo].op;
    for (int i = threadIdx.x; i < p.m * p.n; i += blockDim.x) {
        double sum = 0.;
        for (int j = lo; j < hi; ++j) {
            const Item &u = items[j];
            double v = Scale ? x[index_of(u.op.a, i)] * y[u.op.b.offset]
                             : c[u.ic + (i % p.m) + (i / p.m) * u.pm];
            sum += u.op.sign * v;
        }
        z[index_of(p.c, i)] = sum;
    }
}

// Warp-width-agnostic block-sparse inner product reduction (deterministic partials on host).
__global__ void vec_dot_kernel(int nb, const VecBlock *blocks, const double *x, const double *y,
                               double *partials) {
    constexpr int B = 128;
    __shared__ double sdata[B];
    double acc = 0.0;
    for (int b = blockIdx.x; b < nb; b += gridDim.x) {
        const VecBlock vb = blocks[b];
        const double s = double(vb.sign);
        if (!vb.b.rank) {
            const int ao = vb.a_off;
            const int bo = vb.b.offset;
            for (int i = threadIdx.x; i < vb.count; i += B)
                acc += s * x[ao + i] * y[bo + i];
        } else {
            for (int i = threadIdx.x; i < vb.count; i += B)
                acc += s * x[vb.a_off + i] * y[index_of(vb.b, i)];
        }
    }
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = B / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        partials[blockIdx.x] = sdata[0];
}

// Fused block-sparse axpby: r[a_off + i] = beta * r[a_off + i] + (alpha * sign) * t[index(b, i)].
// mode == 1: block present in both r and t; mode == 0: block present in r only.
__global__ void vec_axpby_kernel(int nb, const VecBlock *blocks, double alpha, double beta,
                                 double *r, const double *t) {
    for (int b = blockIdx.x; b < nb; b += gridDim.x) {
        const VecBlock vb = blocks[b];
        const int ao = vb.a_off;
        if (vb.mode == 0) {
            if (beta == 0.0) {
                for (int i = threadIdx.x; i < vb.count; i += blockDim.x)
                    r[ao + i] = 0.0;
            } else {
                for (int i = threadIdx.x; i < vb.count; i += blockDim.x)
                    r[ao + i] *= beta;
            }
        } else {
            const double a = alpha * double(vb.sign);
            if (!vb.b.rank) {
                const int bo = vb.b.offset;
                if (beta == 0.0) {
                    for (int i = threadIdx.x; i < vb.count; i += blockDim.x)
                        r[ao + i] = a * t[bo + i];
                } else {
                    for (int i = threadIdx.x; i < vb.count; i += blockDim.x)
                        r[ao + i] = beta * r[ao + i] + a * t[bo + i];
                }
            } else {
                if (beta == 0.0) {
                    for (int i = threadIdx.x; i < vb.count; i += blockDim.x)
                        r[ao + i] = a * t[index_of(vb.b, i)];
                } else {
                    for (int i = threadIdx.x; i < vb.count; i += blockDim.x)
                        r[ao + i] = beta * r[ao + i] + a * t[index_of(vb.b, i)];
                }
            }
        }
    }
}

extern "C" void pack(GPU_STREAM_T s, int n, const Item *t, const double *x, const double *y,
                     double *a, double *b) {
    GPU_LAUNCH(gather, n, 128, 0, s, t, x, y, a, b);
}

extern "C" void fill_batch_ptrs(GPU_STREAM_T s, int nt, const Item *items, double *wa, double *wb,
                                double *wc, int *m, int *n, int *k,
                                double **ap, double **bp, double **cp) {
    if (nt <= 0)
        return;
    int grid = (nt + 127) / 128;
    GPU_LAUNCH(fill_batch_ptrs_kernel, grid, 128, 0, s, nt, items, wa, wb, wc, m, n, k, ap, bp, cp);
}

extern "C" void finish_products(GPU_STREAM_T s, int ng, const int *starts, const Item *t,
                                const double *x, const double *y, const double *c, double *z) {
    if (c)
        GPU_LAUNCH(scatter<false>, ng, 128, 0, s, starts, t, x, y, c, z);
    else
        GPU_LAUNCH(scatter<true>, ng, 128, 0, s, starts, t, x, y, c, z);
}

extern "C" void launch_vec_dot(GPU_STREAM_T s, int grid, int nb, const VecBlock *blocks,
                               const double *x, const double *y, double *partials) {
    GPU_LAUNCH(vec_dot_kernel, grid, 128, 0, s, nb, blocks, x, y, partials);
}

extern "C" void launch_vec_axpby(GPU_STREAM_T s, int grid, int nb, const VecBlock *blocks,
                                 double alpha, double beta, double *r, const double *t) {
    GPU_LAUNCH(vec_axpby_kernel, grid, 128, 0, s, nb, blocks, alpha, beta, r, t);
}
