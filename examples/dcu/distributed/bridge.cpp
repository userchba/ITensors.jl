// Collective, single-node test bridge. One Julia main thread per MPI rank.
#include <cassert>
#include <ddla/ddla.h>
#include <mpi.h>
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace ddla;
DdlaHandle_t h = nullptr;
int side, rank_id, device;
std::thread::id owner;
void require(bool ok, const char *msg) {
    if (!ok) {
        std::fprintf(stderr, "Rank %d: %s\n", rank_id, msg);
        MPI_Abort(MPI_COMM_WORLD, 2);
        std::abort();
    }
}
void check_device() {
    int current = -1;
    require(owner == std::this_thread::get_id() && hipGetDevice(&current) == hipSuccess &&
                current == device,
            "device or thread changed");
}
template <class F> double timed(F f) {
    check_device();
    require(hipDeviceSynchronize() == hipSuccess, "HIP synchronization");
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    try {
        f();
        DDLA_CHECK(ddlaSynchronize(h));
    } catch (const std::exception &e) {
        require(false, e.what());
    }
    double t = MPI_Wtime() - start, worst;
    MPI_Allreduce(&t, &worst, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return worst;
}
struct Matrix {
    int d[DDLA_DLEN_];
    Matrix(int rows, int cols, int nb) {
        DDLA_CHECK(ddlaDescInit(d, h, rows, cols, nb, nb, 0, 0));
        require(d[DDLA_LLD_] == num_loc(rows, nb, rank_id / side, 0, side),
                "local leading dimension");
    }
};
void validate(int n, int k, int nb, long a, long b, long c) {
    int lo[3] = {n, k, nb}, hi[3] = {n, k, nb};
    MPI_Allreduce(MPI_IN_PLACE, lo, 3, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, hi, 3, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    require(std::equal(lo, lo + 3, hi) && n >= k && k >= nb * side && nb > 0,
            "inconsistent descriptor");
    long mloc = num_loc(n, nb, rank_id / side, 0, side),
         nloc = num_loc(n, nb, rank_id % side, 0, side);
    long kr = num_loc(k, nb, rank_id / side, 0, side), kc = num_loc(k, nb, rank_id % side, 0, side);
    require(a == mloc * kc && b == kr * nloc && c == mloc * nloc, "wrong shard length");
}
} // namespace
extern "C" int it_grid_start(int *out) {
    int active = 0, level = 0;
    MPI_Initialized(&active);
    if (active || MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &level) != MPI_SUCCESS)
        return -1;
    int p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_id);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    require((p == 1 || p == 4) && level >= MPI_THREAD_FUNNELED, "use one or four ranks");
    side = p == 1 ? 1 : 2;
    int cnt = 0;
    require(hipGetDeviceCount(&cnt) == hipSuccess && cnt >= p, "insufficient devices");
    owner = std::this_thread::get_id();
    DDLA_CHECK(ddlaInit(h, DdlaBackend::GPU));
    DDLA_CHECK(ddlaSetCommunication(h, DdlaCommunication::CCL));
    DDLA_CHECK(ddlaSet(h, MPI_COMM_WORLD, side, side, 'R'));
    DDLA_CHECK(ddlaSetDevice(h));
    char pci[40] = {}, all[160] = {};
    require(hipGetDevice(&device) == hipSuccess &&
                hipDeviceGetPCIBusId(pci, 40, device) == hipSuccess,
            "PCI ID");
    MPI_Allgather(pci, 40, MPI_CHAR, all, 40, MPI_CHAR, MPI_COMM_WORLD);
    std::set<std::string> ids;
    for (int j = 0; j < p; ++j)
        ids.insert(all + j * 40);
    require(int(ids.size()) == p, "duplicate PCI ID");
    std::printf("GRID rank=%d size=%d device=%d PCI=%s\n", rank_id, p, device, pci);
    std::fflush(stdout);
    out[0] = rank_id;
    out[1] = side;
    out[2] = device;
    return 0;
}
extern "C" double it_svd(int n, int nb, double *a, long na, double *u, long nu, double *vt, long nv,
                         double *s) {
    check_device();
    validate(n, n, nb, nu, nv, na);
    Matrix d(n, n, nb);
    int info = -1;
    double t = timed([&] {
        pgesvd(h, 'V', 'V', n, n, a, d.d, s, u, d.d, vt, d.d, info);
        require(info == 0, "pgesvd failed");
    });
    std::vector<double> ref(s, s + n);
    MPI_Bcast(ref.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    for (int i = 0; i < n; i++)
        require(std::isfinite(s[i]) && s[i] >= 0 && (!i || s[i] <= s[i - 1]) &&
                    std::abs(s[i] - ref[i]) <= 1e-11 * std::max(1., ref[0]),
                "inconsistent singular values");
    return t;
}
extern "C" double it_product(int n, int k, int nb, const double *a, long na, const double *b,
                             long nbv, double *c, long nc) {
    check_device();
    validate(n, k, nb, na, nbv, nc);
    Matrix x(n, k, nb), y(k, n, nb), z(n, n, nb);
    return timed([&] { pgemm(h, 'N', 'N', n, n, k, 1., a, x.d, b, y.d, 0., c, z.d); });
}
extern "C" double it_sum(double x) {
    double sum;
    MPI_Allreduce(&x, &sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return sum;
}
extern "C" double it_time(int start) {
    static double t0;
    require(hipDeviceSynchronize() == hipSuccess, "HIP timing fence");
    if (start) {
        MPI_Barrier(MPI_COMM_WORLD);
        t0 = MPI_Wtime();
        return 0.;
    }
    double t = MPI_Wtime() - t0, tmax;
    MPI_Allreduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return tmax;
}
extern "C" void it_grid_stop() {
    check_device();
    DDLA_CHECK(ddlaDestroy(h));
    MPI_Finalize();
}
extern "C" void it_grid_abort() { MPI_Abort(MPI_COMM_WORLD, 3); }
