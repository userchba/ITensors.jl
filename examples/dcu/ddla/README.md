# Optional block-sparse contractions on one DCU

The [native example](../README.md) works without LibDDLA, MPI or this
library. This experiment replaces the execution of a group of block
products inside NDTensors. ITensors still handles QNs, the contraction
order and DMRG. The default build uses HIP and rocBLAS only.

* With the optional LibDDLA build, `Backend(pad = 0)` packs matrices
  and runs variable-size FP64 GEMMs.
* `Backend(pad = 16)` rounds each dimension up to a multiple of 16,
  groups equal shapes and uses rocBLAS strided batched GEMMs.
* For both modes, one HIP kernel reduces signed contributions per output
  block. When every product has N = K = 1, that kernel applies the scalar
  factors directly.

Inside the session, `Backend()` selects padding 32 in the standalone
build and variable-size GEMMs in the LibDDLA build. Use explicit padding
to compare algorithms. The LibDDLA build shares its workspace allocator
and stream between both modes.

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

The test compares two inputs against the CPU, verifies cache reuse and
native fallback, and optionally checks a full four-site Hubbard sweep.
The following example assumes initialized DCU tensors `H` and `psi`,
a single visible DCU and a fresh process.

```julia
using AMDGPU, ITensors, ITensorMPS
include("ITensorDDLA.jl")
ITensors.disable_threaded_blocksparse()
AMDGPU.allowscalar(false)
energy, state = ITensorDDLA.session() do
    b = ITensorDDLA.Backend()
    result = ITensorDDLA.execute(b) do
        dmrg(H, psi; nsweeps = 1, maxdim = 64, outputlevel = 0)
    end
    @show b.calls b.hits b.skipped
    return result
end
```

## Limits

- Run on the main thread. The LibDDLA build needs one MPI rank and
  initializes and finalizes MPI if it owns MPI. Use one session per process.
  An existing MPI environment must support at least MPI_THREAD_FUNNELED.
  Concurrent execution and switching devices are unsupported.
- The task-local callback is experimental. Other tasks use normal
  NDTensors dispatch. Only flat FP64 ROCArray storage with up to six
  labels per tensor and 32-bit offsets is supported. Scalar outputs,
  unsupported layouts and oversized packed buffers fall back to NDTensors.
  A backend error during execution stops the calculation.
- Each call rebuilds block descriptors and synchronizes streams. Up to 16
  matching plans are retained with an estimated 2 GiB budget and a 1 GiB
  packed-data limit per plan. The standalone build shares a single packed
  workspace across layouts. The LibDDLA build retains its packed buffers
  with the plans. Neither stores Julia input or output pointers. Use
  `ITensorDDLA.clear!()` inside the session to release cached plans and
  workspaces.
- SVD, truncation, vector algebra and environment management keep the
  existing implementation. The AMDGPU SVD extension can use the host.
  Measure complete sweeps with representative bond sizes before enabling
  this experiment for a workload.
