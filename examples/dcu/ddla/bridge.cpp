#include <cassert>
#include <cstdio>
#ifdef WITH_DDLA
#include <ddla/ddla.h>
#include <mpi.h>
#endif
#include <rocblas.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <list>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "layout.h"

namespace {

void check(bool ok, const char *s) {
    if (!ok)
        throw std::runtime_error(s);
}
void hip_ok(GPU_ERR_T e) { check(e == GPU_SUCCESS, gpu_get_error_string(e)); }
void rb(rocblas_status s) { check(s == rocblas_status_success, "rocBLAS failure"); }
#ifdef WITH_DDLA
using namespace ddla;
using Handle = DdlaHandle_t;
template <class T> using Buffer = ddla::vector<T>;
GPU_STREAM_T native_stream(Handle h) { return (GPU_STREAM_T)ddlaGetStream(h); }
void sync_device(Handle h) { DDLA_CHECK(ddlaSynchronize(h)); }
#else
using Handle = GPU_STREAM_T;
GPU_STREAM_T native_stream(Handle h) { return h; }
void sync_device(Handle h) { hip_ok(gpu_stream_sync(h)); }
template <class T> class Buffer {
    struct Deleter {
        void operator()(T *ptr) const noexcept { (void)gpu_free(ptr); }
    };
    std::unique_ptr<T, Deleter> ptr;

  public:
    explicit Buffer(Handle, size_t n = 0) {
        if (n) {
            void *raw = nullptr;
            hip_ok(gpu_malloc(&raw, n * sizeof(T)));
            ptr.reset(static_cast<T *>(raw));
        }
    }
    T *data() { return ptr.get(); }
};
#endif
using Shape = std::array<int, 3>;
struct Group {
    int m, n, k, ia, ib, ic, count;
};
template <class T> Buffer<T> upload(Handle h, const std::vector<T> &x) {
    Buffer<T> out(h, x.size());
#ifdef WITH_DDLA
    DDLA_CHECK(ddlaMemcpy(h, out.data(), x.data(), x.size() * sizeof(T)));
#else
    hip_ok(gpu_memcpy(out.data(), x.data(), x.size() * sizeof(T), gpu_h2d));
#endif
    return out;
}
void validate(const Layout &p, long count, int size) {
    check(p.offset >= 0 && p.rank >= 0 && p.rank <= 6 && long(p.offset) + count <= size, "bounds");
    if (!p.rank)
        return;
    long prod = 1;
    std::vector<std::pair<int, int>> axes;
    for (int i = 0; i < p.rank; ++i) {
        check(p.dim[i] > 0 && p.stride[i] > 0, "bad axis");
        if (p.dim[i] > 1)
            axes.emplace_back(p.stride[i], p.dim[i]);
    }
    std::sort(axes.begin(), axes.end());
    for (auto [s, d] : axes) {
        check(s == prod && prod * d <= count, "bad stride");
        prod *= d;
    }
    check(prod == count, "bad block");
}

// Single shared scratch buffer for BOTH WITH_DDLA and standalone rocBLAS.
// Avoids duplicating gigabytes of a/b/c buffers across cached plans.
struct Workspace {
    std::unique_ptr<Buffer<double>> data;
    long capacity = 0;
    void clear() {
        data.reset();
        capacity = 0;
    }
    double *reserve(Handle h, long size) {
        if (size > capacity) {
            clear();
            data.reset(new Buffer<double>(h, size_t(size)));
            capacity = size;
        }
        return data ? data->data() : nullptr;
    }
};
Workspace scratch;

#ifdef WITH_DDLA
// Single shared pointer/dimension metadata buffer for gemmVbatched.
struct BatchWorkspace {
    std::unique_ptr<Buffer<int>> m, n, k;
    std::unique_ptr<Buffer<double *>> ap, bp, cp;
    long capacity = 0;
    void clear() {
        m.reset();
        n.reset();
        k.reset();
        ap.reset();
        bp.reset();
        cp.reset();
        capacity = 0;
    }
    void reserve(Handle h, long nt) {
        if (nt > capacity) {
            clear();
            long next = std::max(nt, 1024L);
            m.reset(new Buffer<int>(h, size_t(next)));
            n.reset(new Buffer<int>(h, size_t(next)));
            k.reset(new Buffer<int>(h, size_t(next)));
            ap.reset(new Buffer<double *>(h, size_t(next)));
            bp.reset(new Buffer<double *>(h, size_t(next)));
            cp.reset(new Buffer<double *>(h, size_t(next)));
            capacity = next;
        }
    }
};
BatchWorkspace batch_ws;
#endif

struct VecWorkspace {
    std::unique_ptr<Buffer<VecBlock>> blocks;
    std::unique_ptr<Buffer<double>> partials;
    long cap_blocks = 0;
    double host_partials[256];
    void clear() {
        blocks.reset();
        partials.reset();
        cap_blocks = 0;
    }
    void ensure(Handle h, long nb) {
        if (nb > cap_blocks) {
            long next = std::max(nb, 1024L);
            blocks.reset(new Buffer<VecBlock>(h, size_t(next)));
            cap_blocks = next;
        }
        if (!partials)
            partials.reset(new Buffer<double>(h, 256));
    }
};
VecWorkspace vec_ws;

struct Plan {
    long a_words = 0, b_words = 0, c_words = 0;
    int step, nt, ng;
    Shape lengths;
    bool scale = true;
    size_t bytes = 0;
    std::vector<Product> key;
    std::vector<Group> groups;
    Buffer<Item> items;
    Buffer<int> starts;
    Plan(Handle h, int pad, const Product *p, int count, int nx, int ny, int nz)
        : step(pad), nt(count), lengths{nx, ny, nz}, key(p, p + nt), items(h), starts(h) {
        std::vector<Item> tmp(nt);
        std::vector<int> off;
        std::map<int, int> spans;
        std::map<Shape, std::vector<int>> batches;
        auto up = [&](long v) { return int(pad ? ((v + pad - 1) / pad) * pad : v); };
        for (int i = 0; i < nt; ++i) {
            auto &q = key[i];
            check(q.m > 0 && q.n > 0 && q.k > 0 && (q.sign == 1 || q.sign == -1), "bad product");
            validate(q.a, long(q.m) * q.k, nx);
            validate(q.b, long(q.k) * q.n, ny);
            validate(q.c, long(q.m) * q.n, nz);
            if (!i || p[i - 1].c.offset != q.c.offset) {
                off.push_back(i);
                check(spans.emplace(q.c.offset, q.m * q.n).second, "split output group");
            } else {
                check(p[i - 1].m == q.m && p[i - 1].n == q.n &&
                          !std::memcmp(&p[i - 1].c, &q.c, sizeof(Layout)),
                      "inconsistent output");
            }
            tmp[i].op = q;
            scale = scale && q.n == 1 && q.k == 1;
            batches[{up(q.m), up(q.n), up(q.k)}].push_back(i);
        }
        int pos = 0;
        for (auto [idx, len] : spans) {
            check(idx == pos, "incomplete output");
            pos += len;
        }
        check(pos == nz, "wrong output size");
        ng = off.size();
        off.push_back(nt);
        long na = 0, nb = 0, nc = 0;
        bytes = nt * 320ULL;
        if (!scale) {
            for (auto &entry : batches) {
                auto [u, v, w] = entry.first;
                groups.push_back({u, v, w, int(na), int(nb), int(nc), int(entry.second.size())});
                for (int i : entry.second) {
                    auto &z = tmp[i];
                    z.ia = na;
                    z.ib = nb;
                    z.ic = nc;
                    z.pm = u;
                    z.pn = v;
                    z.pk = w;
                    na += long(u) * w;
                    nb += long(w) * v;
                    nc += long(u) * v;
                    check(na + nb + nc <= (1L << 27), "plan exceeds 1 GiB");
                }
            }
            a_words = na;
            b_words = nb;
            c_words = nc;
        }
        starts = upload(h, off);
        items = upload(h, tmp);
        sync_device(h);
    }
    void run(Handle h, rocblas_handle rh, const double *x, const double *y, double *out) {
        auto stream = native_stream(h);
        double *wc = nullptr;
        if (!scale) {
            double *wa = scratch.reserve(h, a_words + b_words + c_words);
            double *wb = wa + a_words;
            wc = wb + b_words;
            pack(stream, nt, items.data(), x, y, wa, wb);
            hip_ok(gpu_get_last_error());
            if (!step) {
#ifdef WITH_DDLA
                batch_ws.reserve(h, nt);
                fill_batch_ptrs(stream, nt, items.data(), wa, wb, wc,
                                batch_ws.m->data(), batch_ws.n->data(), batch_ws.k->data(),
                                batch_ws.ap->data(), batch_ws.bp->data(), batch_ws.cp->data());
                hip_ok(gpu_get_last_error());
                gemmVbatched<double>(h, 'N', 'N', batch_ws.m->data(), batch_ws.n->data(),
                                     batch_ws.k->data(), 1.,
                                     const_cast<const double *const *>(batch_ws.ap->data()),
                                     batch_ws.m->data(),
                                     const_cast<const double *const *>(batch_ws.bp->data()),
                                     batch_ws.k->data(), 0., batch_ws.cp->data(),
                                     batch_ws.m->data(), nt);
#else
                throw std::runtime_error("variable-size GEMM requires WITH_DDLA");
#endif
            } else {
                double one = 1., zero = 0.;
                for (auto &g : groups)
                    rb(rocblas_dgemm_strided_batched(
                        rh, rocblas_operation_none, rocblas_operation_none, g.m, g.n, g.k, &one,
                        wa + g.ia, g.m, g.m * g.k, wb + g.ib, g.k, g.k * g.n, &zero, wc + g.ic, g.m,
                        g.m * g.n, g.count));
            }
        }
        finish_products(stream, ng, starts.data(), items.data(), x, y, scale ? nullptr : wc, out);
        hip_ok(gpu_get_last_error());
        sync_device(h);
    }
};

struct Context {
    Handle handle = nullptr;
    rocblas_handle roc = nullptr;
    std::thread::id owner;
    std::list<Plan> cache;
    size_t bytes = 0;
    bool own_mpi = false;
    int device = -1;
    void verify() {
        check(handle && owner == std::this_thread::get_id(), "call from the initializing thread");
        int dev;
        hip_ok(gpu_get_device(&dev));
        check(dev == device, "device changed");
    }
};
Context ctx;
thread_local char message[512];
template <class F> int guard(F fn) noexcept {
    try {
        fn();
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(message, sizeof(message), "%s", e.what());
    } catch (...) {
        std::snprintf(message, sizeof(message), "unknown backend error");
    }
    return -1;
}
} // namespace

extern "C" const char *it_error() { return message; }
extern "C" long long it_scratch_bytes() { return scratch.capacity * 8LL; }
extern "C" int it_mem_info(long long *free_b, long long *total_b) {
    return guard([&] {
        size_t f = 0, t = 0;
        hip_ok(gpu_mem_get_info(&f, &t));
        if (free_b)
            *free_b = static_cast<long long>(f);
        if (total_b)
            *total_b = static_cast<long long>(t);
    });
}
extern "C" int it_has_ddla() {
#ifdef WITH_DDLA
    return 1;
#else
    return 0;
#endif
}
extern "C" int it_start() {
    return guard([] {
        check(!ctx.handle, "already active");
        int count = 0;
        hip_ok(gpu_get_device_count(&count));
        check(count == 1, "expected one visible DCU");
        hip_ok(gpu_get_device(&ctx.device));
        ctx.owner = std::this_thread::get_id();
#ifdef WITH_DDLA
        int done = 0, started = 0, level = 0, main = 0;
        MPI_Finalized(&done);
        check(!done, "MPI already finalized");
        MPI_Initialized(&started);
        if (!started) {
            check(MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &level) == MPI_SUCCESS,
                  "MPI init");
            ctx.own_mpi = true;
        } else
            MPI_Query_thread(&level);
        MPI_Is_thread_main(&main);
        check(main && level >= MPI_THREAD_FUNNELED, "MPI thread contract");
        MPI_Comm_size(MPI_COMM_WORLD, &count);
        check(count == 1, "expected one MPI rank");
        DDLA_CHECK(ddlaInit(ctx.handle, DdlaBackend::GPU));
        DDLA_CHECK(ddlaSetCommunication(ctx.handle, DdlaCommunication::CCL));
        DDLA_CHECK(ddlaSet(ctx.handle, MPI_COMM_WORLD, 1, 1, 'R'));
#else
        hip_ok(gpu_stream_create(&ctx.handle, gpu_stream_nonblocking));
#endif
        rb(rocblas_create_handle(&ctx.roc));
        rb(rocblas_set_stream(ctx.roc, native_stream(ctx.handle)));
    });
}
extern "C" int it_clear() {
    return guard([] {
        ctx.verify();
        ctx.cache.clear();
        scratch.clear();
#ifdef WITH_DDLA
        batch_ws.clear();
#endif
        vec_ws.clear();
        ctx.bytes = 0;
    });
}
extern "C" int it_stop() {
    return guard([] {
        ctx.verify();
        ctx.cache.clear();
        scratch.clear();
#ifdef WITH_DDLA
        batch_ws.clear();
#endif
        vec_ws.clear();
        ctx.bytes = 0;
        rb(rocblas_destroy_handle(ctx.roc));
        ctx.roc = nullptr;
#ifdef WITH_DDLA
        DDLA_CHECK(ddlaDestroy(ctx.handle));
        if (ctx.own_mpi) {
            ctx.own_mpi = false;
            check(MPI_Finalize() == MPI_SUCCESS, "MPI finalize");
        }
#else
        hip_ok(gpu_stream_destroy(ctx.handle));
#endif
        ctx.handle = nullptr;
    });
}
extern "C" int it_contract(int pad, const Product *ops, int nt, int nx, int ny, int nz,
                           const double *x, const double *y, double *out) {
    int hit = 0;
    int result = guard([&] {
        ctx.verify();
        check(pad >= 0 && pad <= 256 && nt > 0 && nt <= 1000000 && x && y && out && ops,
              "invalid parameters");
        check(pad || it_has_ddla(), "use positive padding or build with LibDDLA");
        auto &q = ctx.cache;
        auto it = std::find_if(q.begin(), q.end(), [&](auto &p) {
            return p.lengths == Shape{nx, ny, nz} && p.step == pad && p.nt == nt &&
                   !std::memcmp(ops, p.key.data(), nt * sizeof(Product));
        });
        if (it != q.end()) {
            q.splice(q.begin(), q, it);
            hit = 1;
        } else {
            size_t next_bytes = size_t(nt) * 320ULL;
            while (!q.empty() && (q.size() >= 16 || ctx.bytes + next_bytes > (256ULL << 20))) {
                ctx.bytes -= q.back().bytes;
                q.pop_back();
            }
            q.emplace_front(ctx.handle, pad, ops, nt, nx, ny, nz);
            ctx.bytes += q.front().bytes;
        }
        q.front().run(ctx.handle, ctx.roc, x, y, out);
    });
    return result ? result : hit;
}

extern "C" int it_vec_dot(const VecBlock *blocks, int nb, int nx, int ny, const double *x,
                          const double *y, double *out_val) {
    return guard([&] {
        ctx.verify();
        check(out_val != nullptr, "null output");
        if (nb == 0) {
            *out_val = 0.0;
            return;
        }
        check(blocks && x && y && nb > 0 && nb <= 1000000, "invalid vec_dot args");
        for (int i = 0; i < nb; ++i) {
            const auto &vb = blocks[i];
            check(vb.count >= 0 && (vb.sign == 1 || vb.sign == -1), "bad vec_dot block");
            check(vb.a_off >= 0 && long(vb.a_off) + vb.count <= nx, "vec_dot a bounds");
            validate(vb.b, vb.count, ny);
        }
        auto stream = native_stream(ctx.handle);
        vec_ws.ensure(ctx.handle, nb);
        hip_ok(gpu_memcpy_async(vec_ws.blocks->data(), blocks, size_t(nb) * sizeof(VecBlock),
                                gpu_h2d, stream));
        int grid = std::min(nb, 256);
        launch_vec_dot(stream, grid, nb, vec_ws.blocks->data(), x, y, vec_ws.partials->data());
        hip_ok(gpu_get_last_error());
        hip_ok(gpu_memcpy_async(vec_ws.host_partials, vec_ws.partials->data(),
                                size_t(grid) * sizeof(double), gpu_d2h, stream));
        sync_device(ctx.handle);
        double sum = 0.0;
        for (int i = 0; i < grid; ++i)
            sum += vec_ws.host_partials[i];
        *out_val = sum;
    });
}

extern "C" int it_vec_axpby(const VecBlock *blocks, int nb, int nr, int nt, double alpha,
                            double beta, double *r, const double *t) {
    return guard([&] {
        ctx.verify();
        if (nb == 0)
            return;
        check(blocks && r && nb > 0 && nb <= 1000000, "invalid vec_axpby args");
        for (int i = 0; i < nb; ++i) {
            const auto &vb = blocks[i];
            check(vb.count >= 0 && (vb.mode == 0 || vb.mode == 1) && (vb.sign == 1 || vb.sign == -1),
                  "bad vec_axpby block");
            check(vb.a_off >= 0 && long(vb.a_off) + vb.count <= nr, "vec_axpby r bounds");
            if (vb.mode == 1) {
                check(t != nullptr, "null t pointer");
                validate(vb.b, vb.count, nt);
            }
        }
        auto stream = native_stream(ctx.handle);
        vec_ws.ensure(ctx.handle, nb);
        hip_ok(gpu_memcpy_async(vec_ws.blocks->data(), blocks, size_t(nb) * sizeof(VecBlock),
                                gpu_h2d, stream));
        int grid = std::min(nb, 1024);
        launch_vec_axpby(stream, grid, nb, vec_ws.blocks->data(), alpha, beta, r, t);
        hip_ok(gpu_get_last_error());
        sync_device(ctx.handle);
    });
}
