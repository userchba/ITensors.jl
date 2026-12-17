# Native Julia on a Hygon DCU

This example checks the Julia AMDGPU backend with double precision and
quantum-number conserving tensors. It uses the ITensors and NDTensors
sources in this checkout, together with the matching ITensorMPS fork.
No LibDDLA library or exported contraction trace is needed.

## Run on a compute node

Place the two checkouts side by side. Use `master_hbchen` in each.

```sh
git clone -b master_hbchen https://github.com/userchba/ITensors.jl.git
git clone -b master_hbchen https://github.com/userchba/ITensorMPS.jl.git
cd ITensors.jl/examples/dcu
```

Use one visible DCU. The tested module stack uses Julia 1.11.1, DTK 25.04.3
and gfx906. Adjust module names for the installation. On an offline node,
provide a Julia depot with the registry, package sources and artifacts
already staged, with a writable depot first for precompilation.

```sh
module load compiler/devtoolset/9.3.1 compiler/rocm/dtk/25.04.3 apps/julia/1.11.1
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
julia --startup-file=no --project=. -e 'using Pkg; Pkg.resolve(); Pkg.instantiate(); Pkg.precompile()'
julia --startup-file=no --project=. hubbard.jl
```

The first test checks ROCArray matrix multiplication and elementwise
broadcast separately. The second converts a positioned ProjMPO with a
partially initialized environment, then applies it twice to a two-site
tensor. It checks device storage and compares both outputs against the
CPU with scalar indexing disabled.

To include one complete two-site DMRG sweep, run

```sh
julia --startup-file=no --project=. hubbard.jl --sweep
```

The sweep checks the final energy and MPS storage. Some decompositions
can run on the host, including the SVD fallback in the NDTensors AMDGPU
extension. This is a correctness test, not a timing benchmark.

## Troubleshooting

- Keep default compiled modules enabled during the first run. In a cold
  depot, `--compiled-modules=existing` can load LLVM.jl 9.13.2 from source
  and produce a world-age error for `tbaa_addrspace` during code generation.
  This may surface as an InvalidIRError for `pointerref` or `pointerset`
  even when rocBLAS works. Precompile on a node with device access.
- A missing `hipGetDevicePropertiesR0600` indicates a mismatch between
  AMDGPU.jl and the HIP runtime. The local project pins AMDGPU.jl 2.0.0
  and the compiler dependencies for this DTK installation. It leaves the
  parent package's compatibility bounds unchanged.
- An UndefRefError while converting a projected operator can indicate
  that the stock ITensorMPS package was loaded. Check the paths printed
  by the example and verify the sibling checkout and branch.

## Optional experiments

The [LibDDLA and rocBLAS comparison](ddla/README.md) uses the same Julia
environment. It enables a task-local backend for selected FP64 QN
contractions. The native example above does not load the bridge.

The [distributed SVD example](distributed/README.md) uses LibDDLA on
one or four DCUs. It splits an already sharded four-index dense ITensor
and checks both full reconstruction and the discarded weight after
truncation. Run the two examples in separate Julia processes.
