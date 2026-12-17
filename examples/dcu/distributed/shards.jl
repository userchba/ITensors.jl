module ITensorGrid
using AMDGPU: AMDGPU, ROCArray
using ITensors: ITensors, ITensor, Index, itensor, inds, dim
using NDTensors: NDTensors
using LinearAlgebra: norm
using Libdl: Libdl
const library = joinpath(@__DIR__, "libitgrid.so")
struct Grid
    rank::Int
    side::Int
end
row(g) = div(g.rank, g.side)
col(g) = mod(g.rank, g.side)

function session(f)
    Threads.threadid() == 1 || error("Use the Julia main thread")
    Libdl.dlopen(library, Libdl.RTLD_NOW | Libdl.RTLD_GLOBAL)
    cfg = zeros(Cint, 3)
    ccall((:it_grid_start, library), Cint, (Ptr{Cint},), cfg) == 0 ||
        error("Start in a new process without an existing MPI session")
    try
        AMDGPU.device!(AMDGPU.devices()[Int(cfg[3]) + 1])
        AMDGPU.allowscalar(false)
        result = f(Grid(cfg[1], cfg[2]))
        ccall((:it_grid_stop, library), Cvoid, ())
        return result
    catch err
        showerror(stderr, err, catch_backtrace())
        println(stderr)
        flush(stderr)
        ccall((:it_grid_abort, library), Cvoid, ())
        rethrow()
    end
end

# Map rank-local offsets to the global two-dimensional cyclic layout.
function owned(n, nb, coord, side)
    return [i for i in 1:n if mod(div(i - 1, nb), side) == coord]
end
raw(t::ITensor) = NDTensors.data(ITensors.storage(t))::ROCArray{Float64,1}
total(x) = ccall((:it_sum, library), Cdouble, (Cdouble,), x)
fence(beginning) = ccall((:it_time, library), Cdouble, (Cint,), beginning)

# Each rank stores one dense, local ITensor with four indices in physical
# storage order. The first two indices form the left matrix dimension.
function split_bond(g, t::ITensor, n::Int, nb::Int, keep::Int)
    n >= keep >= g.side * nb > 0 || error("Require one block per coordinate")
    length(inds(t)) == 4 || error("Expected a four-index shard")
    i, s, p, j = inds(t)
    m, l = dim(i) * dim(s), dim(p) * dim(j)
    m == length(owned(n, nb, row(g), g.side)) || error("Wrong row size")
    l == length(owned(n, nb, col(g), g.side)) || error("Wrong column size")
    a = copy(raw(t))
    length(a) == m*l || error("Only dense FP64 shards are supported")
    u, vt, sigma = similar(a), similar(a), zeros(n)
    AMDGPU.synchronize()
    secs = GC.@preserve a u vt sigma begin
        ccall((:it_svd, library), Cdouble,
              (Cint, Cint, Ptr{Cdouble}, Clong, Ptr{Cdouble}, Clong,
               Ptr{Cdouble}, Clong, Ptr{Cdouble}),
              n, nb, pointer(a), length(a), pointer(u), length(u),
              pointer(vt), length(vt), pointer(sigma))
    end
    left = itensor(u, i, s, Index(l, "LeftSVD"))
    right = itensor(vt, Index(m, "RightSVD"), p, j)
    full = (; left, right, sigma, n, nb, k=n)
    keep == n && return (; full, truncated=full, discarded=0.0, secs)
    kr = length(owned(keep, nb, row(g), g.side))
    kc = length(owned(keep, nb, col(g), g.side))
    # Locally owned indices of the retained global prefix are a prefix too.
    uk = reshape(u, m, l)[:, 1:kc]
    vk = reshape(vt, m, l)[1:kr, :]
    aleft = itensor(uk, i, s, Index(kc, "LeftSVD"))
    aright = itensor(vk, Index(kr, "RightSVD"), p, j)
    truncated = (; left=aleft, right=aright, sigma=sigma[1:keep], n, nb, k=keep)
    weight = sum(abs2, sigma)
    discarded = iszero(weight) ? 0.0 : sum(abs2, sigma[(keep + 1):end]) / weight
    return (; full, truncated, discarded, secs)
end

function reconstruct(g, factors)
    (; left, right, sigma, n, nb, k) = factors
    i, s, _ = inds(left)
    _, p, j = inds(right)
    m = dim(i) * dim(s)
    cols = owned(k, nb, col(g), g.side)
    us = reshape(raw(left), m, length(cols)) .* ROCArray(reshape(sigma[cols], 1, :))
    vt = raw(right)
    c = similar(vt, m * dim(p) * dim(j))
    AMDGPU.synchronize()
    secs = GC.@preserve us vt c begin
        ccall((:it_product, library), Cdouble,
              (Cint, Cint, Cint, Ptr{Cdouble}, Clong, Ptr{Cdouble}, Clong, Ptr{Cdouble}, Clong),
              n, k, nb, pointer(us), length(us), pointer(vt), length(vt), pointer(c), length(c))
    end
    return itensor(c, i, s, p, j), secs
end
end
