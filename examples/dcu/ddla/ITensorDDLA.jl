module ITensorDDLA

using AMDGPU: AMDGPU, ROCArray
using NDTensors: NDTensors
using Libdl: Libdl

const library = get(ENV, "ITENSOR_DDLA_LIBRARY", joinpath(@__DIR__, "libitddla.so"))

function checked(rc)
    rc >= 0 && return rc
    error(unsafe_string(ccall((:it_error, library), Cstring, ())))
end

function session(f)
    Threads.threadid() == 1 || error("Start the backend on the Julia main thread")
    # Open MPI plugins need symbols from libmpi to be visible.
    Libdl.dlopen(library, Libdl.RTLD_NOW | Libdl.RTLD_GLOBAL)
    checked(ccall((:it_start, library), Cint, ()))
    try
        return f()
    finally
        checked(ccall((:it_stop, library), Cint, ()))
    end
end

has_ddla() = ccall((:it_has_ddla, library), Cint, ()) == 1
clear!() = checked(ccall((:it_clear, library), Cint, ()))

Base.@kwdef mutable struct Backend
    pad::Int = has_ddla() ? 0 : 32 # zero selects variable sizes, otherwise use rocBLAS
    min_products::Int = 1
    calls::Int = 0
    hits::Int = 0
    products::Int = 0
    skipped::Int = 0
    flops::Int = 0
end

function execute(f, backend::Backend)
    return task_local_storage(f, :NDTensors_block_contraction, backend)
end

function layout!(meta, j, pos, T, block, dims, order)
    meta[pos, j] = NDTensors.offset(T, block)
    canonical = true
    stride = 1
    for i in eachindex(order)
        src = order[i]
        d = dims[src]
        pitch = prod(k -> dims[k], 1:(src - 1); init = 1)
        meta[pos + 1 + i, j] = d
        meta[pos + 7 + i, j] = pitch
        canonical &= d == 1 || stride == pitch
        stride *= d
    end
    meta[pos + 1, j] = canonical ? 0 : length(order)
    return nothing
end

function describe!(meta, C, lc, A, la, B, lb, groups, pa, pb, pc, nl)
    j = 0
    ops = 0
    for group in groups.values, (ia, ib, ic) in group
        j += 1
        da = NDTensors.blockdims(NDTensors.inds(A), ia)
        db = NDTensors.blockdims(NDTensors.inds(B), ib)
        dc = NDTensors.blockdims(NDTensors.inds(C), ic)
        m = prod(i -> da[pa[i]], 1:nl; init = 1)
        k = prod(da) ÷ m
        n = prod(db) ÷ k
        prod(dc) == m * n && prod(db) == n * k || error("inconsistent block sizes")
        sign = NDTensors.compute_alpha(
            Float64, lc, ic, NDTensors.inds(C), la, ia, NDTensors.inds(A),
            lb, ib, NDTensors.inds(B)
        )
        meta[1, j] = m
        meta[2, j] = n
        meta[3, j] = k
        meta[4, j] = sign
        layout!(meta, j, 5, A, ia, da, pa)
        layout!(meta, j, 19, B, ib, db, pb)
        layout!(meta, j, 33, C, ic, dc, pc)
        ops += 2 * m * n * k
    end
    return ops
end

function contract!(b, C, lc, A, la, B, lb, groups)
    # Inner products can expand into large padded workspaces. Leave them native.
    isempty(lc) && return false
    x, y, z = NDTensors.data(A), NDTensors.data(B), NDTensors.data(C)
    all(v -> v isa ROCArray{Float64,1}, (x, y, z)) || return false
    maximum(length, (x, y, z)) <= typemax(Cint) || return false
    all(l -> length(l) <= 6 && allunique(l), (la, lb, lc)) || return false
    nt = sum(length, groups.values; init = 0)
    max(b.min_products, 1) <= nt <= 1_000_000 || return false
    left = filter(x -> !(x in lb), la)
    shared = filter(x -> x in lb, la)
    right = filter(x -> !(x in la), lb)
    perm(labels, want) = map(x -> Int(findfirst(==(x), labels)), want)
    length(lc) == length(left) + length(right) || return false
    pa = perm(la, (left..., shared...))
    pb = perm(lb, (shared..., right...))
    pc = perm(lc, (left..., right...))
    meta = zeros(Cint, 46, nt)
    ops = describe!(meta, C, lc, A, la, B, lb, groups, pa, pb, pc, length(left))
    0 <= b.pad <= 256 || throw(ArgumentError("expected padding in 0:256"))
    if !all(j -> meta[2, j] == meta[3, j] == 1, axes(meta, 2))
        padded(t) = iszero(b.pad) ? Int(t) : cld(Int(t), b.pad) * b.pad
        words = 0
        for j in axes(meta, 2)
            m, n, k = padded(meta[1, j]), padded(meta[2, j]), padded(meta[3, j])
            words += m * k + n * k + m * n
            words <= (1 << 27) || return false
        end
    end
    # Julia and the external handle can have different streams. Complete
    # producer work first. The C entry point synchronizes before returning.
    AMDGPU.synchronize()
    hit = GC.@preserve x y z meta begin
        checked(ccall(
            (:it_contract, library), Cint,
            (Cint, Ptr{Cint}, Cint, Cint, Cint, Cint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
            b.pad, meta, nt, length(x), length(y), length(z), pointer(x), pointer(y), pointer(z)
        ))
    end
    b.calls += 1
    b.hits += hit
    b.products += nt
    b.flops += ops
    return true
end

function (b::Backend)(args...)
    ok = contract!(b, args...)
    b.skipped += !ok
    return ok
end
end
