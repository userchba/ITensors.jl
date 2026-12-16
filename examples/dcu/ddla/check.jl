# Modified by userchba to test live QN contractions on one DCU.
# Run with --project=.. from this directory.
using Test, LinearAlgebra, Random, AMDGPU, ITensors, ITensorMPS, NDTensors
using NDTensors.AMDGPUExtensions: roc
using NDTensors.GPUArraysCoreExtensions: cpu
include("ITensorDDLA.jl")
const D = ITensorDDLA

BLAS.set_num_threads(1)
NDTensors.Strided.disable_threads()
ITensors.disable_threaded_blocksparse()
AMDGPU.allowscalar(false)
@assert AMDGPU.functional() && length(AMDGPU.devices()) == 1
function fixture()
    Random.seed!(241215)
    sites = siteinds("Electron", 4; conserve_qns = true)
    os = OpSum()
    for j in 1:3, (cd, c) in (("Cdagup", "Cup"), ("Cdagdn", "Cdn"))
        os += -1.0, cd, j, c, j + 1
        os += -1.0, cd, j + 1, c, j
    end
    for j in 1:4
        os += 2.0, "Nupdn", j
    end
    H = MPO(os, sites)
    psi = random_mps(sites, ["Up", "Emp", "Dn", "Emp"]; linkdims = 4)
    orthogonalize!(psi, 2)
    return H, psi
end

device_tensor(t) = NDTensors.data(ITensors.storage(t)) isa ROCArray

function check()
    H, psi = fixture()
    p = position!(ProjMPO(H), psi, 2)
    x = psi[2] * psi[3]
    dp, dx = roc(p), roc(x)
    reference = p(x)
    @testset "QN contractions" begin
        fallback = D.Backend(; min_products = typemax(Int))
        @test norm(cpu(D.execute(() -> dp(dx), fallback)) - reference) < 1e-11
        @test fallback.skipped > 0 && fallback.calls == 0
        for pad in (D.has_ddla() ? (0, 16) : (32, 16))
            backend = D.Backend(; pad)
            @test norm(D.execute(() -> p(x), backend) - reference) < 1e-11
            @test backend.calls == 0
            for a in (1.0, -0.5)
                y = D.execute(backend) do
                    dp(a * dx)
                end
                @test device_tensor(y)
                @test norm(cpu(y) - a * reference) < 1e-11
            end
            @test backend.calls > 0 && backend.hits > 0
            D.clear!()
        end
        @test isnothing(get(task_local_storage(), :NDTensors_block_contraction, nothing))
        @test norm(cpu(dp(dx)) - reference) < 1e-11
    end
    if "--sweep" in ARGS
        @testset "DMRG sweep" begin
            opts = (; nsweeps = 1, maxdim = 8, cutoff = 1e-12, outputlevel = 0)
            e, _ = dmrg(H, deepcopy(psi); opts...)
            b = D.Backend()
            de, y = D.execute(b) do
                dmrg(roc(H), roc(psi); opts...)
            end
            AMDGPU.synchronize()
            @test all(device_tensor, y)
            @test b.calls > 0
            @test isapprox(de, e; atol = 1e-9, rtol = 1e-9)
        end
    end
end
D.session(check)
