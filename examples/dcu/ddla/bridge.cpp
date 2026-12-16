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
void hip_ok(hipError_t e) { check(e == hipSuccess, hipGetErrorString(e)); }
void rb(rocblas_status s) { check(s == rocblas_status_success, "rocBLAS failure"); }
#ifdef WITH_DDLA
using namespace ddla;
using Handle = DdlaHandle_t;
template <class T> using Buffer = ddla::vector<T>;
hipStream_t native_stream(Handle h) { return (hipStream_t)ddlaGetStream(h); }
void sync_device(Handle h) { DDLA_CHECK(ddlaSynchronize(h)); }
#else
using Handle = hipStream_t;
hipStream_t native_stream(Handle h) { return h; }
void sync_device(Handle h) { hip_ok(hipStreamSynchronize(h)); }
template <class T> class Buffer {
    struct Deleter {
        void operator()(T *ptr) const noexcept { (void)hipFree(ptr); }
    };
    std::unique_ptr<T, Deleter> ptr;

  public:
    explicit Buffer(Handle, size_t n = 0) {
        if (n) {
            void *raw = nullptr;
            hip_ok(hipMalloc(&raw, n * sizeof(T)));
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
    hip_ok(hipMemcpy(out.data(), x.data(), x.size() * sizeof(T), hipMemcpyHostToDevice));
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
#ifndef WITH_DDLA
// The standalone rocBLAS path never stores workspace addresses in a plan.
// One synchronized stream owns this scratch space across changing layouts.
struct Workspace {
    Buffer<double> data{nullptr};
    long capacity = 0;
    void clear() {
        data = Buffer<double>(nullptr);
        capacity = 0;
    }
    double *reserve(Handle h, long size) {
        if (size > capacity) {
            clear();
            data = Buffer<double>(h, size);
            capacity = size;
        }
        return data.data();
    }
};
Workspace scratch;
#endif
struct Plan {
    long a_words = 0, b_words = 0, c_words = 0;
    int step, nt, ng;
    Shape lengths;
    bool scale = true;
    size_t bytes = 0;
    std::vector<Product> key;
    std::vector<Group> groups;
    Buffer<Item> items;
    Buffer<int> starts, m, n, k;
    Buffer<double> a, b, c;
    Buffer<double *> ap, bp, cp;
    Plan(Handle h, int pad, const Product *p, int count, int nx, int ny, int nz)
        : step(pad), nt(count), lengths{nx, ny, nz}, key(p, p + nt), items(h), starts(h), m(h),
          n(h), k(h), a(h), b(h), c(h), ap(h), bp(h), cp(h) {
        std::vector<Item> tmp(nt);
        std::vector<int> off, M, N, K;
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
            M.push_back(q.m);
            N.push_back(q.n);
            K.push_back(q.k);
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
#ifndef WITH_DDLA
            a_words = na;
            b_words = nb;
            c_words = nc;
#else
            bytes += 8 * (na + nb + nc);
            a = Buffer<double>(h, na);
            b = Buffer<double>(h, nb);
            c = Buffer<double>(h, nc);
            if (!step) {
                std::vector<double *> A, B, C;
                for (const auto &z : tmp) {
                    A.push_back(a.data() + z.ia);
                    B.push_back(b.data() + z.ib);
                    C.push_back(c.data() + z.ic);
                }
                m = upload(h, M);
                n = upload(h, N);
                k = upload(h, K);
                ap = upload(h, A);
                bp = upload(h, B);
                cp = upload(h, C);
                sync_device(h);
            }
#endif
        }
        starts = upload(h, off);
        items = upload(h, tmp);
        sync_device(h);
    }
    void run(Handle h, rocblas_handle rh, const double *x, const double *y, double *out) {
        auto stream = native_stream(h);
        double *wc = nullptr;
        if (!scale) {
#ifdef WITH_DDLA
            double *wa = a.data(), *wb = b.data();
            wc = c.data();
#else
            double *wa = scratch.reserve(h, a_words + b_words + c_words);
            double *wb = wa + a_words;
            wc = wb + b_words;
#endif
            pack(stream, nt, items.data(), x, y, wa, wb);
            hip_ok(hipGetLastError());
            if (!step) {
#ifdef WITH_DDLA
                gemmVbatched<double>(h, 'N', 'N', m.data(), n.data(), k.data(), 1.,
                                     const_cast<const double *const *>(ap.data()), m.data(),
                                     const_cast<const double *const *>(bp.data()), k.data(), 0.,
                                     cp.data(), m.data(), nt);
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
        hip_ok(hipGetLastError());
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
        hip_ok(hipGetDevice(&dev));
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
        hip_ok(hipGetDeviceCount(&count));
        check(count == 1, "expected one visible DCU");
        hip_ok(hipGetDevice(&ctx.device));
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
        hip_ok(hipStreamCreateWithFlags(&ctx.handle, hipStreamNonBlocking));
#endif
        rb(rocblas_create_handle(&ctx.roc));
        rb(rocblas_set_stream(ctx.roc, native_stream(ctx.handle)));
    });
}
extern "C" int it_clear() {
    return guard([] {
        ctx.verify();
        ctx.cache.clear();
#ifndef WITH_DDLA
        scratch.clear();
#endif
        ctx.bytes = 0;
    });
}
extern "C" int it_stop() {
    return guard([] {
        ctx.verify();
        ctx.cache.clear();
#ifndef WITH_DDLA
        scratch.clear();
#endif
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
        hip_ok(hipStreamDestroy(ctx.handle));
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
            q.emplace_front(ctx.handle, pad, ops, nt, nx, ny, nz);
            ctx.bytes += q.front().bytes;
            while (q.size() > 16 || ctx.bytes > (2ULL << 30)) {
                ctx.bytes -= q.back().bytes;
                q.pop_back();
            }
        }
        q.front().run(ctx.handle, ctx.roc, x, y, out);
    });
    return result ? result : hit;
}
