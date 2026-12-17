# Distributed bond split experiment

This example uses one Julia process per DCU on a single node. Each rank
owns a dense real FP64 four-index ITensor with axes in the order
(left link, site 1, site 2, right link). The first two axes form a local
matrix row. The last two form a local column. The input must already be
sharded in a square, source-(0,0), row-major block-cyclic process grid.
Flattening uses Julia column-major storage within each shard.

The supported configurations are one rank and four ranks on one host.
A rank represents a coordinate of a shared tensor. Local row and column
indices are not the global tensor indices. Each process owns its local
entries of U and Vᵀ and a copy of the one-dimensional singular spectrum.
The example returns full and compact half-rank factors for validation.
The global retained prefix also forms a prefix on every process.
The operation still computes the full singular spectrum and vectors.
Discarding the full pair after validation reduces retained storage.

Use the [parent Julia environment](../README.md) with ITensors, NDTensors
and AMDGPU already instantiated. Start in this directory. Load DTK, Open MPI, and a HIP + CCL build of LibDDLA with
matching compiler and library paths. Set ROCM_PATH and optionally
GCC_TOOLCHAIN. Set lib to the source root with build/src/libddla.so.
Build once and expose all four devices to the four local ranks.

```sh
export JULIA_PROJECT="$(cd .. && pwd)"
export LD_LIBRARY_PATH="$lib/build/src:$ROCM_PATH/lib:$LD_LIBRARY_PATH"
bash build.sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export UCX_HANDLE_ERRORS=none OMPI_MCA_osc=pt2pt
export OMPI_MCA_btl=self,tcp OMPI_MCA_pml=ob1 UCX_MEMTYPE_CACHE=n
mpirun -np 4 --bind-to none julia --startup-file=no --project="$JULIA_PROJECT" check.jl 4096 8192
```

Run in a fresh process. The bridge owns MPI initialization and finalization.
It requires the main thread and the same collective call order on every
rank. A rank failure aborts the MPI job. Use the allocated node's
per-rank CPU affinity policy. For the one-rank comparison, use one visible DCU and replace
`-np 4` with `-np 1`. The benchmark uses seven physical cores per process.

Leave `ITENSOR_SHARDS` unset for synthetic inputs. For a four-rank
204-order fixture it can name a directory of C0.bin through C3.bin.
Each file must contain the rank's column-major Float64 shard, without a
header, for block size 16. Use only compatible fixtures. The synthetic
cases run without external data.
The larger synthetic inputs use identical per-block random seeds for
one and four ranks. Repetition 0 is a warm-up. Each RESULT line lists
rank count, n, block size, repetition, distributed SVD seconds, split
seconds including slicing, full reconstruction GEMM seconds, relative
full residual, relative truncated residual, discarded weight, absolute
discarded-weight discrepancy, relative error in the sum of squared singular values,
largest and smallest singular values. The split timing includes copying the input, the solve, spectrum
checks and local slicing. It excludes input generation and reconstruction. Timers use the slowest rank.

This is an explicit experiment on pre-distributed tensors. It does not
replace ITensors.svd or distribute a DMRG sweep. It does not implement
cross-sector QN truncation or a globally sharded MPS.
