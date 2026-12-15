# Native Julia DCU regression. Run with the environment in this directory.
using AMDGPU: AMDGPU, ROCArray
using LinearAlgebra: BLAS, norm
using Random: Random
using Test: @test, @testset
using ITensors, ITensorMPS, NDTensors
using NDTensors.AMDGPUExtensions: roc
using NDTensors.GPUArraysCoreExtensions: cpu

BLAS.set_num_threads(1)
AMDGPU.functional() || error("AMDGPU did not initialize a HIP device")
AMDGPU.allowscalar(false)
println("Running on ", AMDGPU.device())
for pkg in (AMDGPU, ITensors, ITensorMPS, NDTensors)
    println(nameof(pkg), " ", pkgversion(pkg), " ", pathof(pkg))
end

on_device(t) = NDTensors.data(ITensors.storage(t)) isa ROCArray
assigned(p) = findall(i -> isassigned(p.LR, i), eachindex(p.LR))

@testset "FP64 device arrays" begin
    a = reshape(collect(1.0:64.0), 8, 8)
    g = ROCArray(a)
    @test Array(g * g) ≈ a * a
    @test Array(2 .* g .+ g) == 3 .* a
end
flush(stdout)

function hubbard()
    sites = siteinds("Electron", 4; conserve_qns = true)
    ops = OpSum()
    for j in 1:3, (cd, c) in (("Cdagup", "Cup"), ("Cdagdn", "Cdn"))
        ops += -1.0, cd, j, c, j + 1
        ops += -1.0, cd, j + 1, c, j
    end
    for j in 1:4
        ops += 2.0, "Nupdn", j
    end
    psi = random_mps(sites, ["Up", "Emp", "Dn", "Emp"]; linkdims = 4)
    orthogonalize!(psi, 2)
    return MPO(ops, sites), psi
end

Random.seed!(241215)
H, psi = hubbard()
@testset "QN Hubbard effective Hamiltonian" begin
    p = position!(ProjMPO(H), psi, 2)
    q = roc(p)
    @test assigned(q) == assigned(p) == [1, 4]
    @test all(i -> on_device(q.LR[i]), assigned(q))
    @test all(on_device, q.H)
    x = psi[2] * psi[3]
    dx = roc(x)
    @test on_device(dx)
    for _ in 1:2
        x = p(x)
        dx = q(dx)
        AMDGPU.synchronize()
        @test on_device(dx)
        @test norm(cpu(dx) - x) <= 1.0e-11 * norm(x)
    end
end
flush(stdout)

if "--sweep" in ARGS
    @testset "One two-site DMRG sweep" begin
        options = (; nsweeps = 1, maxdim = 8, cutoff = 1.0e-12, outputlevel = 0)
        e, _ = dmrg(H, deepcopy(psi); options...)
        de, dpsi = dmrg(roc(H), roc(psi); options...)
        AMDGPU.synchronize()
        @test all(on_device, dpsi)
        @test isapprox(de, e; atol = 1.0e-9, rtol = 1.0e-9)
        println("CPU energy = ", e, ", DCU energy = ", de)
    end
end
