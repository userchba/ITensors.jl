#pragma once
#include <hip/hip_runtime_api.h>

struct Layout {
    int offset, rank, dim[6], stride[6];
};
struct Product {
    int m, n, k, sign;
    Layout a, b, c;
};
static_assert(sizeof(Product) == 46 * sizeof(int), "Julia descriptor");
struct Item {
    Product op;
    int ia, ib, ic, pm, pn, pk;
};
extern "C" void pack(hipStream_t, int, const Item *, const double *, const double *, double *,
                     double *);
extern "C" void finish_products(hipStream_t, int, const int *, const Item *, const double *,
                                const double *, const double *, double *);
