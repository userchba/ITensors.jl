# Modified by userchba to test live QN contractions and fused vector ops on one DCU.
# Run with --project=.. from this directory.
using Test, LinearAlgebra, Random, AMDGPU, ITensors, ITensorMPS, NDTensors
using NDTensors.AMDGPUExtensions: roc
using NDTensors.GPUArraysCoreExtensions: cpu
include("ITensorDDLA.jl")
include("par_svd.jl")
const D = ITensorDDLA
const PS = ParBlockSVD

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
            @test backend.max_scratch_bytes >= 0
            D.clear!()
            @test D.scratch_bytes() == 0
        end
        @test isnothing(get(task_local_storage(), :NDTensors_block_contraction, nothing))
        @test norm(cpu(dp(dx)) - reference) < 1e-11
    end
    @testset "Fused vector ops and memory guard" begin
        info = D.mem_info()
        @test info.total > 0 && 0 < info.free <= info.total
        # Before installing hooks, vec_opt=true leaves VectorInterface untouched.
        unhooked = D.Backend(; vec_opt = true)
        dy = D.execute(() -> dp(dx), unhooked)
        @test unhooked.vec_dots == 0 && unhooked.vec_axpbys == 0
        # Explicitly install opt-in hooks and verify identical numerical semantics.
        # Call install_vector_hooks!() at top level in applications; invokelatest is used
        # here only so the same check() function can test before and after installation.
        D.install_vector_hooks!()
        D.install_vector_hooks!() # idempotent
        Base.invokelatest() do
            b_off = D.Backend(; vec_opt = false)
            @test isapprox(D.execute(() -> inner(dx, dy), b_off), inner(x, cpu(dy)); atol = 1e-12)
            @test b_off.vec_dots == 0
            b_on = D.Backend(; vec_opt = true)
            p_dx = permute(dx, reverse(inds(dx)))
            dx_copy = copy(dx)
            dy_perm = permute(dy, reverse(inds(dy)))
            ref_x, ref_y = cpu(dx), cpu(dy)
            ref_xp = permute(ref_x, reverse(inds(ref_x)))
            ref_yp = permute(ref_y, reverse(inds(ref_y)))
            D.execute(b_on) do
                @test isapprox(inner(dx, dy), inner(ref_x, ref_y); atol = 1e-12, rtol = 1e-12)
                @test isapprox(inner(dx, p_dx), inner(ref_x, ref_xp); atol = 1e-12, rtol = 1e-12)
                @test isapprox(inner(dx, dy_perm), inner(ref_x, ref_yp); atol = 1e-12, rtol = 1e-12)
                @test D.try_vec_scale!(dx_copy, -0.75)
                @test norm(cpu(dx_copy) - (-0.75 * ref_x)) < 1e-12
                @test D.try_vec_axpby!(dx_copy, dy_perm, 0.5, -2.0)
                @test norm(cpu(dx_copy) - (-2.0 * (-0.75 * ref_x) + 0.5 * ref_yp)) < 1e-12
            end
            @test b_on.vec_dots >= 3 && b_on.vec_scales == 1 && b_on.vec_axpbys == 1
            @test b_on.vec_fallbacks == 0
        end
        # Exercise reclaim path cleanly without crashing.
        b_mem = D.Backend(; min_free_bytes = info.total + 1)
        @test D.maybe_reclaim!(b_mem)
        @test b_mem.reclaims == 1
    end
    if "--sweep" in ARGS
        PS.install_svd_hook!()
        PS.install_svd_hook!() # idempotent
        Base.invokelatest() do
            @testset "Sector-parallel SVD and DMRG sweep" begin
                phi = psi[2] * psi[3]
                Linds = commoninds(phi, (inds(psi[2])[1], inds(psi[2])[2]))
                ref = svd(phi, Linds...; maxdim = 16, cutoff = 0.0)
                got_cpu = PS.with_par_svd() do
                    svd(phi, Linds...; maxdim = 16, cutoff = 0.0)
                end
                got_gpu = PS.with_par_svd() do
                    svd(roc(phi), Linds...; maxdim = 16, cutoff = 0.0)
                end
                @test isapprox(norm(got_cpu.U * got_cpu.S * got_cpu.V - phi), 0.0; atol = 1e-12)
                @test isapprox(norm(cpu(got_gpu.U) * cpu(got_gpu.S) * cpu(got_gpu.V) - phi), 0.0; atol = 1e-12)
                @test maximum(abs.(ref.spec.eigs .- got_cpu.spec.eigs)) < 1e-12
                @test maximum(abs.(ref.spec.eigs .- got_gpu.spec.eigs)) < 1e-12

                opts = (; nsweeps = 1, maxdim = 8, cutoff = 1e-12, which_decomp = "svd", outputlevel = 0)
                e, _ = dmrg(H, deepcopy(psi); opts...)
                b = D.Backend(; vec_opt = true)
                PS.svd_calls[] = 0
                de, y = PS.with_par_svd() do
                    D.execute(b) do
                        dmrg(roc(H), roc(psi); opts...)
                    end
                end
                AMDGPU.synchronize()
                @test all(device_tensor, y)
                @test b.calls > 0 && b.vec_dots > 0 && b.vec_axpbys > 0 && b.vec_scales > 0
                @test PS.svd_calls[] > 0
                @test isapprox(de, e; atol = 1e-9, rtol = 1e-9)
            end
        end
    end
end
D.session(check)
