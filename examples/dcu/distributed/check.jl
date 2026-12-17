using AMDGPU: AMDGPU, ROCArray
using ITensors: itensor, Index
using LinearAlgebra: norm, BLAS
using Random: Xoshiro, randn!
include("shards.jl")
const G = ITensorGrid
BLAS.set_num_threads(1)

# Deterministic block seeds give the same global matrix on one and four ranks.
function local_input(g, n, nb)
    rows = G.owned(n, nb, G.row(g), g.side)
    cols = G.owned(n, nb, G.col(g), g.side)
    m, l = length(rows), length(cols)
    @assert iseven(m) && iseven(l)
    a = Matrix{Float64}(undef, m, l)
    if n == 204 && haskey(ENV, "ITENSOR_SHARDS")
        path = joinpath(ENV["ITENSOR_SHARDS"], "C$(g.rank).bin")
        @assert filesize(path) == 8*m*l
        read!(path, a)
    else
        for j in 1:nb:l, i in 1:nb:m
            tile = view(a, i:min(i+nb-1,m), j:min(j+nb-1,l))
            randn!(Xoshiro(rows[i] + n * cols[j]), tile)
        end
        a ./= n
    end
    return itensor(ROCArray(a), Index(m÷2,"L"), Index(2,"s1"), Index(2,"s2"), Index(l÷2,"R"))
end
function trial(g, n, nb, rep)
    A = local_input(g, n, nb)
    g.rank == 0 && println("BEGIN n=$n block=$nb rep=$rep")
    flush(stdout)
    G.fence(true)
    f = G.split_bond(g, A, n, nb, n÷2)
    wall = G.fence(false)
    uncut, tg = G.reconstruct(g, f.full)
    cut, _ = G.reconstruct(g, f.truncated)
    a = Array(G.raw(A))
    weight = G.total(sum(abs2, a))
    err(t) = sqrt(G.total(sum(abs2, Array(G.raw(t)) - a)) / weight)
    e = err(uncut)
    ek = err(cut)
    gap = abs(ek^2 - f.discarded)
    energy = abs(sum(abs2, f.full.sigma) / weight - 1)
    if g.rank == 0
        println("RESULT ", join((g.side^2,n,nb,rep,f.secs,wall,tg,e,ek,f.discarded,gap,energy,
                                 first(f.full.sigma),last(f.full.sigma)), " "))
        flush(stdout)
    end
    @assert e < 1e-9 && gap < 1e-9 && energy < 1e-9
    return nothing
end
G.session() do g
    trial(g, 204, 16, 0)
    for size in ARGS
        n = parse(Int, size)
        for r in 0:3
            GC.gc()
            trial(g, n, 128, r)
        end
    end
end
println("PASS GRID")
