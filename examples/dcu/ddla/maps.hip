#include <hip/hip_runtime.h>
#include "layout.h"

// Map column-major matrix coordinates to the original tensor block.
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
// Each output block has a single owner. A pure scaling stage skips GEMM.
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
extern "C" void pack(hipStream_t s, int n, const Item *t, const double *x, const double *y,
                     double *a, double *b) {
    hipLaunchKernelGGL(gather, dim3(n), dim3(128), 0, s, t, x, y, a, b);
}
extern "C" void finish_products(hipStream_t s, int ng, const int *starts, const Item *t,
                                const double *x, const double *y, const double *c, double *z) {
    if (c)
        hipLaunchKernelGGL(scatter<false>, dim3(ng), dim3(128), 0, s, starts, t, x, y, c, z);
    else
        hipLaunchKernelGGL(scatter<true>, dim3(ng), dim3(128), 0, s, starts, t, x, y, c, z);
}
