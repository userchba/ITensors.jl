module ITensorDDLA

using AMDGPU: AMDGPU, ROCArray
using ITensors: ITensors, ITensor, inds, dir, hasqns, tensor
using LinearAlgebra: LinearAlgebra, dot, rmul!
using NDTensors: NDTensors, BlockSparseTensor
using Libdl: Libdl

const library = get(ENV, "ITENSOR_DDLA_LIBRARY", joinpath(@__DIR__, "libitddla.so"))
const _vec_hooks_installed = Ref(false)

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
scratch_bytes() = Int(ccall((:it_scratch_bytes, library), Clonglong, ()))

function mem_info()
    free_b = Ref{Clonglong}(0)
    total_b = Ref{Clonglong}(0)
    checked(ccall((:it_mem_info, library), Cint, (Ptr{Clonglong}, Ptr{Clonglong}), free_b, total_b))
    return (free = Int(free_b[]), total = Int(total_b[]))
end

Base.@kwdef mutable struct Backend
    pad::Int = has_ddla() ? 0 : 32 # zero selects variable sizes, otherwise use rocBLAS
    min_products::Int = 1
    vec_opt::Bool = false
    min_free_bytes::Int = 2 << 30 # trigger pool reclaim when device free memory falls below this
    calls::Int = 0
    hits::Int = 0
    products::Int = 0
    skipped::Int = 0
    flops::Int = 0
    reclaims::Int = 0
    max_scratch_bytes::Int = 0
    vec_dots::Int = 0
    vec_axpbys::Int = 0
    vec_scales::Int = 0
    vec_fallbacks::Int = 0
end

function execute(f, backend::Backend)
    return task_local_storage(f, :NDTensors_block_contraction, backend)
end

function maybe_reclaim!(b::Backend, extra_bytes::Int = 0)
    b.min_free_bytes > 0 || return false
    need = b.min_free_bytes + max(extra_bytes, 0)
    free_b, _ = mem_info()
    free_b >= need && return false
    GC.gc(false)
    AMDGPU.HIP.reclaim(0)
    b.reclaims += 1
    free_b, _ = mem_info()
    if free_b < need
        clear!()
        GC.gc(true)
        AMDGPU.HIP.reclaim(0)
    end
    return true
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
    extra_bytes = 0
    if !all(j -> meta[2, j] == meta[3, j] == 1, axes(meta, 2))
        padded(t) = iszero(b.pad) ? Int(t) : cld(Int(t), b.pad) * b.pad
        words = 0
        for j in axes(meta, 2)
            m, n, k = padded(meta[1, j]), padded(meta[2, j]), padded(meta[3, j])
            words += m * k + n * k + m * n
            words <= (1 << 27) || return false
        end
        cur = scratch_bytes()
        extra_bytes = max(0, 8 * words - cur)
    end
    # Julia and the external handle can have different streams. Complete
    # producer work first. The C entry point synchronizes before returning.
    AMDGPU.synchronize()
    maybe_reclaim!(b, extra_bytes)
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
    b.max_scratch_bytes = max(b.max_scratch_bytes, scratch_bytes())
    return true
end

function (b::Backend)(args...)
    ok = contract!(b, args...)
    b.skipped += !ok
    return ok
end

# ---- Opt-in fused single-launch GPU vector ops for BlockSparse ROCArray{Float64,1} ----

function active_vec_backend()
    b = get(task_local_storage(), :NDTensors_block_contraction, nothing)
    (b isa Backend && b.vec_opt) ? b : nothing
end

function try_vec_scale!(a::ITensor, α::Real)
    b = active_vec_backend()
    isnothing(b) && return false
    T = tensor(a)
    T isa BlockSparseTensor || return false
    x = NDTensors.data(T)
    x isa ROCArray{Float64,1} || return false
    rmul!(x, Float64(α))
    b.vec_scales += 1
    return true
end

function try_vec_dot(a::ITensor, b_t::ITensor)
    b = active_vec_backend()
    isnothing(b) && return (false, 0.0)
    Ta = tensor(a); Tb = tensor(b_t)
    (Ta isa BlockSparseTensor && Tb isa BlockSparseTensor) || return (false, 0.0)
    x = NDTensors.data(Ta); y = NDTensors.data(Tb)
    (x isa ROCArray{Float64,1} && y isa ROCArray{Float64,1}) || return (false, 0.0)
    (length(x) <= typemax(Cint) && length(y) <= typemax(Cint)) || return (false, 0.0)
    NDTensors.using_auto_fermion() && (b.vec_fallbacks += 1; return (false, 0.0))
    ia = inds(a); ib = inds(b_t)
    N = length(ia)
    (N == length(ib) && N <= 6) || (b.vec_fallbacks += 1; return (false, 0.0))
    N == 0 && return (false, 0.0)
    perm = NDTensors.getperm(ia, ib)
    isperm(perm) || (b.vec_fallbacks += 1; return (false, 0.0))
    if hasqns(a) && hasqns(b_t)
        for k in 1:N
            if dir(ia[k]) != dir(ib[perm[k]])
                b.vec_fallbacks += 1
                return (false, 0.0)
            end
        end
    end
    ident = perm == ntuple(identity, N)
    bo_a = NDTensors.blockoffsets(Ta)
    bo_b = NDTensors.blockoffsets(Tb)
    if ident && bo_a == bo_b
        val = dot(x, y)
        b.vec_dots += 1
        return (true, val)
    end
    nb_a = length(bo_a)
    nb_a <= 1_000_000 || (b.vec_fallbacks += 1; return (false, 0.0))
    meta = zeros(Cint, 18, nb_a)
    j = 0
    tinds_a = NDTensors.inds(Ta)
    tinds_b = NDTensors.inds(Tb)
    for ablk in NDTensors.eachnzblock(Ta)
        bblk = ident ? ablk : NDTensors.permute(ablk, invperm(perm))
        isassigned(bo_b, bblk) || continue
        j += 1
        aoff = NDTensors.offset(Ta, ablk)
        da = NDTensors.blockdims(tinds_a, ablk)
        db = NDTensors.blockdims(tinds_b, bblk)
        meta[1, j] = prod(da)
        meta[2, j] = 1
        meta[3, j] = 1
        meta[4, j] = aoff
        layout!(meta, j, 5, Tb, bblk, db, perm)
    end
    if j == 0
        b.vec_dots += 1
        return (true, 0.0)
    end
    out = Ref{Cdouble}(0.0)
    AMDGPU.synchronize()
    GC.@preserve x y meta out begin
        checked(ccall(
            (:it_vec_dot, library), Cint,
            (Ptr{Cint}, Cint, Cint, Cint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
            meta, j, length(x), length(y), pointer(x), pointer(y), out
        ))
    end
    b.vec_dots += 1
    return (true, out[])
end

function try_vec_axpby!(r_t::ITensor, s_t::ITensor, α::Real, β::Real)
    b = active_vec_backend()
    isnothing(b) && return false
    Tr = tensor(r_t); Ts = tensor(s_t)
    (Tr isa BlockSparseTensor && Ts isa BlockSparseTensor) || return false
    xr = NDTensors.data(Tr); xs = NDTensors.data(Ts)
    (xr isa ROCArray{Float64,1} && xs isa ROCArray{Float64,1}) || return false
    (length(xr) <= typemax(Cint) && length(xs) <= typemax(Cint)) || return false
    NDTensors.using_auto_fermion() && (b.vec_fallbacks += 1; return false)
    ir = inds(r_t); is_ = inds(s_t)
    N = length(ir)
    (N == length(is_) && 1 <= N <= 6) || (b.vec_fallbacks += 1; return false)
    perm = NDTensors.getperm(ir, is_)
    isperm(perm) || (b.vec_fallbacks += 1; return false)
    if hasqns(r_t) && hasqns(s_t)
        for k in 1:N
            if dir(ir[k]) != dir(is_[perm[k]])
                b.vec_fallbacks += 1
                return false
            end
        end
    end
    ident = perm == ntuple(identity, N)
    bo_r = NDTensors.blockoffsets(Tr)
    bo_s = NDTensors.blockoffsets(Ts)
    af = Float64(α); bf = Float64(β)
    if ident && bo_r == bo_s
        if bf == 0.0
            xr .= af .* xs
        elseif bf == 1.0
            LinearAlgebra.axpy!(af, xs, xr)
        else
            LinearAlgebra.axpby!(af, xs, bf, xr)
        end
        b.vec_axpbys += 1
        return true
    end
    if xr === xs
        b.vec_fallbacks += 1
        return false
    end
    invp = ident ? perm : invperm(perm)
    for sblk in NDTensors.eachnzblock(Ts)
        rblk = ident ? sblk : NDTensors.permute(sblk, perm)
        if !isassigned(bo_r, rblk)
            b.vec_fallbacks += 1
            return false
        end
    end
    nb_r = length(bo_r)
    nb_r <= 1_000_000 || (b.vec_fallbacks += 1; return false)
    meta = zeros(Cint, 18, nb_r)
    tinds_r = NDTensors.inds(Tr)
    tinds_s = NDTensors.inds(Ts)
    j = 0
    for rblk in NDTensors.eachnzblock(Tr)
        sblk = ident ? rblk : NDTensors.permute(rblk, invp)
        has_s = isassigned(bo_s, sblk)
        (!has_s && bf == 1.0) && continue
        dr = NDTensors.blockdims(tinds_r, rblk)
        j += 1
        meta[1, j] = prod(dr)
        meta[2, j] = 1
        meta[4, j] = NDTensors.offset(Tr, rblk)
        if has_s
            meta[3, j] = 1
            ds = NDTensors.blockdims(tinds_s, sblk)
            layout!(meta, j, 5, Ts, sblk, ds, perm)
        else
            meta[3, j] = 0
        end
    end
    j == 0 && (b.vec_axpbys += 1; return true)
    AMDGPU.synchronize()
    GC.@preserve xr xs meta begin
        checked(ccall(
            (:it_vec_axpby, library), Cint,
            (Ptr{Cint}, Cint, Cint, Cint, Cdouble, Cdouble, Ptr{Cdouble}, Ptr{Cdouble}),
            meta, j, length(xr), length(xs), af, bf, pointer(xr), pointer(xs)
        ))
    end
    b.vec_axpbys += 1
    return true
end

"""
    install_vector_hooks!()

Explicitly install opt-in `VectorInterface` and `ITensors.inner` hooks that
dispatch to single-launch GPU kernels only while executing inside
`execute(backend)` with `backend.vec_opt == true`. Outside that scope, calls
fall straight through to native ITensors implementations. Call this at top
level (before calling `dmrg` or `inner`) to avoid Julia world-age lag.
"""
function install_vector_hooks!()
    _vec_hooks_installed[] && return nothing
    ext = Base.get_extension(ITensors, :ITensorsVectorInterfaceExt)
    isnothing(ext) && error("ITensorsVectorInterfaceExt is not loaded")
    modref = @__MODULE__
    Core.eval(ext, :(const _ITDDLA_MOD = $modref))
    Core.eval(ITensors, :(const _ITDDLA_MOD = $modref))
    Base.include_string(ext, """
        function VectorInterface.inner(a::ITensor, b::ITensor)
            ok, val = _ITDDLA_MOD.try_vec_dot(a, b)
            return ok ? val : ITensors.inner(a, b)
        end
        function VectorInterface.scale!(a::ITensor, α::Number)
            if α isa Real && _ITDDLA_MOD.try_vec_scale!(a, α)
                return a
            end
            a .= a .* α
            return a
        end
        function VectorInterface.scale!(a_dest::ITensor, a_src::ITensor, α::Number)
            if α isa Real && _ITDDLA_MOD.try_vec_axpby!(a_dest, a_src, α, 0.0)
                return a_dest
            end
            a_dest .= a_src .* α
            return a_dest
        end
        function VectorInterface.add!(a::ITensor, b::ITensor)
            _ITDDLA_MOD.try_vec_axpby!(a, b, 1.0, 1.0) && return a
            a .= a .+ b
            return a
        end
        function VectorInterface.add!(a::ITensor, b::ITensor, α::Number)
            if α isa Real && _ITDDLA_MOD.try_vec_axpby!(a, b, α, 1.0)
                return a
            end
            a .= a .+ b .* α
            return a
        end
        function VectorInterface.add!(a::ITensor, b::ITensor, α::Number, β::Number)
            if α isa Real && β isa Real && _ITDDLA_MOD.try_vec_axpby!(a, b, α, β)
                return a
            end
            a .= a .* β .+ b .* α
            return a
        end
        function VectorInterface.add(a::ITensor, b::ITensor)
            if !isnothing(_ITDDLA_MOD.active_vec_backend())
                out = copy(a)
                _ITDDLA_MOD.try_vec_axpby!(out, b, 1.0, 1.0) && return out
            end
            return a + b
        end
        function VectorInterface.add(a::ITensor, b::ITensor, α::Number)
            if α isa Real && !isnothing(_ITDDLA_MOD.active_vec_backend())
                out = copy(a)
                _ITDDLA_MOD.try_vec_axpby!(out, b, α, 1.0) && return out
            end
            return a + b * α
        end
        function VectorInterface.add(a::ITensor, b::ITensor, α::Number, β::Number)
            if α isa Real && β isa Real && !isnothing(_ITDDLA_MOD.active_vec_backend())
                out = copy(a)
                _ITDDLA_MOD.try_vec_axpby!(out, b, α, β) && return out
            end
            return a * β + b * α
        end
    """, "itensor_ddla_vi_hooks.jl")
    Base.include_string(ITensors, """
        function inner(y::ITensor, x::ITensor)
            ok, val = _ITDDLA_MOD.try_vec_dot(y, x)
            return ok ? val : (dag(y) * x)[]
        end
    """, "itensor_ddla_it_hooks.jl")
    _vec_hooks_installed[] = true
    return nothing
end

end
