#pragma once
#include "gpu_compat.h"

struct Layout {
    int offset, rank, dim[6], stride[6];
};
struct Product {
    int m, n, k, sign;
    Layout a, b, c;
};
static_assert(sizeof(Product) == 46 * sizeof(int), "Julia Product descriptor");

struct VecBlock {
    int count, sign, mode, a_off;
    Layout b;
};
static_assert(sizeof(VecBlock) == 18 * sizeof(int), "Julia VecBlock descriptor");

struct Item {
    Product op;
    int ia, ib, ic, pm, pn, pk;
};

extern "C" void pack(GPU_STREAM_T, int, const Item *, const double *, const double *, double *,
                     double *);
extern "C" void fill_batch_ptrs(GPU_STREAM_T, int, const Item *, double *, double *, double *,
                                int *, int *, int *, double **, double **, double **);
extern "C" void finish_products(GPU_STREAM_T, int, const int *, const Item *, const double *,
                                const double *, const double *, double *);
extern "C" void launch_vec_dot(GPU_STREAM_T, int grid, int nb, const VecBlock *blocks,
                               const double *x, const double *y, double *partials);
extern "C" void launch_vec_axpby(GPU_STREAM_T, int grid, int nb, const VecBlock *blocks,
                                 double alpha, double beta, double *r, const double *t);
