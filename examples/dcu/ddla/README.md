# Optional block-sparse contractions and fused vector ops on one DCU

The [native example](../README.md) works without LibDDLA, MPI or this
library. This experiment replaces the execution of block-sparse matrix
contractions inside NDTensors and (when explicitly opted in) Krylov vector
operations in `VectorInterface` / `ITensors.inner`. ITensors still handles
QNs, the contraction order and DMRG. The default build uses HIP and rocBLAS
only.

* With the optional LibDDLA build, `Backend(pad = 0)` packs matrices,
  populates variable-batch pointer arrays on-device via
  `fill_batch_ptrs_kernel`, and runs variable-size FP64 GEMMs.
* `Backend(pad = 16)` (or `32` / `64`) rounds each dimension up to a multiple
  of the step, groups equal shapes and uses rocBLAS strided batched GEMMs.
* For both modes, one HIP kernel reduces signed contributions per output
  block. When every product has N = K = 1, that kernel applies the scalar
  factors directly.
* Both builds share a single high-water packed scratch buffer across cached
  plans (and a single pointer/dimension metadata buffer in the LibDDLA build).
  Plan metadata uses an evict-before-allocate cap of 16 plans / 256 MiB.
* Calling `ITensorDDLA.install_vector_hooks!()` and running with
  `Backend(; vec_opt = true)` replaces per-block `inner`, `scale!`, `add!`,
  and `add` launches with flat BLAS calls (matching layouts) or fused
  single-launch kernels (`vec_dot_kernel`, `vec_axpby_kernel`). Without
  calling `install_vector_hooks!()` or outside `execute(b)` with
  `vec_opt = true`, calls use stock ITensors behavior.
* Calling `ParBlockSVD.install_svd_hook!()` (from `par_svd.jl`) and wrapping
  execution in `ParBlockSVD.with_par_svd()` replaces per-block host-fallback
  SVD with one bulk D2H transfer, LPT-scheduled host SVDs across
  `Threads.nthreads()` threads (keep `BLAS.set_num_threads(1)` and zero GPU
  calls in worker threads), host-side truncation and arrow/fermion signs, and
  three bulk H2D transfers. Without installing the hook or outside
  `with_par_svd()`, calls dispatch verbatim to stock `NDTensors.svd`.
* `gpu_compat.h` keeps the kernel translation unit single-source across HIP
  and CUDA (no vendor conditionals inside kernel bodies or hard-coded warp
  widths). Only the HIP backend (`gfx906`, DTK 25.04.3) has been built and
  measured; the CUDA path has not yet been built or run on hardware.

## Build and test

Use the [parent Julia project](../README.md) and matching checkouts. Load
DTK and a compatible GCC. Set `GCC_TOOLCHAIN` to the GCC prefix if
needed. The default `GPU_ARCH` is `gfx906`. From this directory, in an
allocation with one visible DCU, run

```sh
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=false
bash build.sh
julia --startup-file=no --project=.. check.jl --sweep
```

To also enable variable-size GEMMs, load Open MPI, make the HIP + CCL
build of LibDDLA and its dependencies visible to the dynamic linker and
rebuild before starting Julia. Set `lib` to the LibDDLA source directory
with its build in `build/`. For the single-rank HPC-X configuration use

```sh
export lib=/path/to/LibDDLA
export LD_LIBRARY_PATH="$lib/build/src:$LD_LIBRARY_PATH"
WITH_DDLA=1 bash build.sh
export UCX_HANDLE_ERRORS=none OMPI_MCA_osc=pt2pt
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,tcp
mpirun -np 1 --bind-to none julia --startup-file=no --project=.. check.jl --sweep
```

To enable the fused vector ops and device memory-pool guard in a DMRG sweep:

```julia
using AMDGPU, ITensors, ITensorMPS
include("ITensorDDLA.jl")
include("par_svd.jl")
ITensors.disable_threaded_blocksparse()
AMDGPU.allowscalar(false)
ITensorDDLA.install_vector_hooks!()
ParBlockSVD.install_svd_hook!()
energy, state = ITensorDDLA.session() do
    b = ITensorDDLA.Backend(; vec_opt = true, min_free_bytes = 3 << 30)
    result = ParBlockSVD.with_par_svd() do
        ITensorDDLA.execute(b) do
            dmrg(H, psi; nsweeps = 1, maxdim = 2048, which_decomp = "svd", outputlevel = 0)
        end
    end
    @show b.calls b.hits b.skipped b.vec_dots b.vec_axpbys b.vec_scales b.reclaims ParBlockSVD.svd_calls[]
    return result
end
```

## Limits

- Run on the main thread. Always call `ITensors.disable_threaded_blocksparse()`
  before GPU execution so per-thread rocBLAS handles are not leaked across
  Julia threads. Call `ITensorDDLA.install_vector_hooks!()` and
  `ParBlockSVD.install_svd_hook!()` at top level (before calling `dmrg`, `svd`,
  or `inner`) to avoid Julia world-age lag.
- On DTK 25.04.3, `librocsolver.so` triggers a reproducible `VMFault` in
  `factorize_eigen` when `cutoff > 1e-12` and `χ >= 512` (also reproduced with
  stock ITensors + AMDGPU.jl). Pass `which_decomp = "svd"` on GPU sweeps.
- The LibDDLA build needs one MPI rank and initializes and finalizes MPI if
  it owns MPI. Use one session per process and `MPI_THREAD_FUNNELED` or higher.
- Only flat FP64 ROCArray storage with up to six labels per tensor and 32-bit
  offsets is supported. Scalar outputs, complex tensors, auto-fermion mode,
  aliased non-identical updates, unsupported layouts and oversized packed
  buffers fall back to NDTensors.
- `min_free_bytes` triggers `GC.gc(false)` and `AMDGPU.HIP.reclaim(0)` (and
  `clear!()` plus full GC if still short) between contractions when device
  free memory drops below `min_free_bytes + growth`. At `cutoff = 0.0, χ = 2048`
  on 16 GiB HBM2, AMDGPU.jl pool retention can still push peaks close to the
  device limit.
- `ParBlockSVD` targets `Float64` order-2 `BlockSparse` tensors (1D/2D
  `U(1)×U(1)` QN-conserving sweeps where `max_blk ≈ 0.35χ`). For dense no-QN
  bonds (`n >= 4096`), use the [distributed `pgesvd` example](../distributed/README.md).
- Environment management keeps the existing implementation. Without
  `ParBlockSVD`, the AMDGPU SVD extension falls back to serial host SVD.
