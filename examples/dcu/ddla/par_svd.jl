module ParBlockSVD

using AMDGPU: ROCArray
using LinearAlgebra: LinearAlgebra, DivideAndConquer, QRIteration
using NDTensors: NDTensors, Tensor, BlockSparse, BlockSparseTensor, DiagBlockSparseTensor,
                 Block, Spectrum, data, inds, ind, nzblocks, eachnzblock, blockdims, blockview,
                 offset, block, setblock!, resize, setindex, truncate!!,
                 replace_nothing, right_arrow_sign, left_arrow_sign, block_sign,
                 using_auto_fermion, svd_catch_error, svd_recursive,
                 permute, dag, sim
using NDTensors.AMDGPUExtensions: roc
using NDTensors.Expose: expose

const _hook_installed = Ref(false)
const svd_time_ns = Ref{Int64}(0)
const svd_calls = Ref{Int64}(0)

function with_par_svd(f, enabled::Bool = true)
    return task_local_storage(f, :NDTensors_block_par_svd, enabled)
end

function _host_block_svd!(mat::Matrix{Float64}, alg_in)
    alg = replace_nothing(alg_in, "divide_and_conquer")
    if alg == "divide_and_conquer"
        res = svd_catch_error(mat; alg = DivideAndConquer())
        if isnothing(res)
            res = svd_catch_error(mat; alg = QRIteration())
            isnothing(res) && (res = svd_recursive(mat))
        end
        return res
    elseif alg == "qr_iteration"
        res = svd_catch_error(mat; alg = QRIteration())
        isnothing(res) && (res = svd_recursive(mat))
        return res
    elseif alg == "recursive"
        return svd_recursive(mat)
    else
        return nothing
    end
end

function _trunc_host_dim(sv::Vector{Float64}, docut::Real, min_blockdim)
    mb = replace_nothing(min_blockdim, 0)
    full_dim = length(sv)
    mb = min(mb, full_dim)
    newdim = 0
    while newdim + 1 <= full_dim && sv[newdim + 1]^2 > docut
        newdim += 1
    end
    return newdim >= mb ? newdim : mb
end

"""
    par_svd(T::Tensor{Float64,2,<:BlockSparse}; kwargs...)

Host sector-parallel block-sparse SVD with longest-processing-time (LPT)
dynamic scheduling across `Threads.nthreads()` Julia threads (keep
`BLAS.set_num_threads(1)`). On `ROCArray` storage, performs one bulk D2H copy
of `data(T)`, runs pure-CPU SVDs with zero GPU calls from worker threads,
truncates and applies fermion/arrow signs on the host, and uploads `U, S, V`
in three bulk H2D transfers.
"""
function par_svd(
    T::Tensor{Float64, 2, <:BlockSparse};
    min_blockdim = nothing,
    mindim = nothing,
    maxdim = nothing,
    cutoff = nothing,
    alg = nothing,
    use_absolute_cutoff = nothing,
    use_relative_cutoff = nothing
)
    alg_str = replace_nothing(alg, "divide_and_conquer")
    if !(alg_str in ("divide_and_conquer", "qr_iteration", "recursive"))
        return nothing, false
    end
    raw = data(T)
    is_gpu = raw isa ROCArray{Float64, 1}
    (is_gpu || raw isa Vector{Float64}) || return nothing, false
    nb = NDTensors.nnzblocks(T)
    nb == 0 && return nothing, false

    host_data = is_gpu ? Array(raw) : raw
    nzb = collect(eachnzblock(T))
    tinds = inds(T)
    ms = Vector{Int}(undef, nb)
    ns = Vector{Int}(undef, nb)
    mats = Vector{Matrix{Float64}}(undef, nb)
    total_work = 0
    for k in 1:nb
        b = nzb[k]
        m, n = blockdims(tinds, b)
        ms[k] = m
        ns[k] = n
        off = offset(T, b)
        mats[k] = Matrix{Float64}(reshape(@view(host_data[(off + 1):(off + m * n)]), m, n))
        mn = min(m, n)
        mx = max(m, n)
        total_work += mn * mn * mx
    end

    Us = Vector{Matrix{Float64}}(undef, nb)
    Ss = Vector{Vector{Float64}}(undef, nb)
    Vs = Vector{Matrix{Float64}}(undef, nb)
    failed = Threads.Atomic{Bool}(false)

    use_threads = Threads.nthreads() > 1 && nb > 1 && total_work >= 500_000
    if use_threads
        order = sortperm(1:nb; by = k -> -(min(ms[k], ns[k])^2 * max(ms[k], ns[k])))
        next_idx = Threads.Atomic{Int}(1)
        Threads.@threads :static for _ in 1:Threads.nthreads()
            while true
                pos = Threads.atomic_add!(next_idx, 1)
                pos > nb && break
                k = order[pos]
                res = _host_block_svd!(mats[k], alg_str)
                if isnothing(res)
                    Threads.atomic_cas!(failed, false, true)
                else
                    Ub, Sb, Vb = res
                    Us[k] = Matrix{Float64}(Ub)
                    Ss[k] = Vector{Float64}(Sb)
                    Vs[k] = Matrix{Float64}(Vb)
                end
            end
        end
    else
        for k in 1:nb
            res = _host_block_svd!(mats[k], alg_str)
            if isnothing(res)
                failed[] = true
                break
            end
            Ub, Sb, Vb = res
            Us[k] = Matrix{Float64}(Ub)
            Ss[k] = Vector{Float64}(Sb)
            Vs[k] = Matrix{Float64}(Vb)
        end
    end
    failed[] && return nothing, true

    d = Vector{Float64}()
    sizehint!(d, sum(length, Ss))
    for k in 1:nb
        append!(d, Ss[k])
    end
    d .= d .^ 2
    sort!(d; rev = true)

    nzblocksT = copy(nzblocks(T))
    dropblocks = Int[]
    if any(!isnothing, (maxdim, cutoff))
        d, truncerr, docut = truncate!!(
            d; mindim, maxdim, cutoff, use_absolute_cutoff, use_relative_cutoff
        )
        for k in 1:nb
            bdim = _trunc_host_dim(Ss[k], docut, min_blockdim)
            if bdim == 0
                push!(dropblocks, k)
            elseif bdim < length(Ss[k])
                Us[k] = Us[k][:, 1:bdim]
                Ss[k] = Ss[k][1:bdim]
                Vs[k] = Vs[k][:, 1:bdim]
            end
        end
        if !isempty(dropblocks)
            deleteat!(Us, dropblocks)
            deleteat!(Ss, dropblocks)
            deleteat!(Vs, dropblocks)
            deleteat!(nzblocksT, dropblocks)
        end
    else
        truncerr = 0.0
    end

    nnz_out = length(nzblocksT)
    i1 = ind(T, 1)
    i2 = ind(T, 2)
    uind = dag(sim(i1))
    vind = dag(sim(i2))
    resize!(uind, nnz_out)
    resize!(vind, nnz_out)
    nzblocksU = Vector{Block{2}}(undef, nnz_out)
    nzblocksS = Vector{Block{2}}(undef, nnz_out)
    nzblocksV = Vector{Block{2}}(undef, nnz_out)
    for (n, blockT) in enumerate(nzblocksT)
        Udim = size(Us[n], 2)
        setblock!(uind, resize(block(i1, blockT[1]), Udim), n)
        Vdim = size(Vs[n], 2)
        setblock!(vind, resize(block(i2, blockT[2]), Vdim), n)
        nzblocksU[n] = (blockT[1], UInt(n))
        nzblocksS[n] = (n, n)
        nzblocksV[n] = (blockT[2], UInt(n))
    end

    indsU = setindex(tinds, uind, 2)
    indsV = permute(setindex(tinds, vind, 1), (2, 1))
    indsS = setindex(setindex(tinds, dag(uind), 1), dag(vind), 2)

    U_h = BlockSparseTensor(Vector{Float64}, undef, nzblocksU, indsU)
    S_h = DiagBlockSparseTensor(Vector{Float64}, undef, nzblocksS, indsS)
    V_h = BlockSparseTensor(Vector{Float64}, undef, nzblocksV, indsV)

    auto_f = using_auto_fermion()
    for n in 1:nnz_out
        Ub = Us[n]
        Sb = Ss[n]
        Vb = Vs[n]
        bU = nzblocksU[n]
        bS = nzblocksS[n]
        bV = nzblocksV[n]
        if right_arrow_sign(uind, bU[2]) == -1
            Ub .*= -1.0
        end
        copyto!(expose(blockview(U_h, bU)), expose(Ub))
        copyto!(expose(data(blockview(S_h, bS))), expose(Sb))
        sV = left_arrow_sign(vind, bV[2])
        sVP = auto_f ? -block_sign(vind, bV[2]) : 1
        if (sV * sVP) == -1
            Vb .*= -1.0
        end
        copyto!(blockview(V_h, bV), Vb)
    end

    spec = Spectrum(d, truncerr)
    if is_gpu
        return (roc(U_h), roc(S_h), roc(V_h), spec), true
    else
        return (U_h, S_h, V_h, spec), true
    end
end

"""
    install_svd_hook!()

Explicitly install an opt-in `NDTensors.svd` hook for `Float64` order-2
`BlockSparse` tensors that activates only inside `with_par_svd(f, true)`.
Outside that scope, calls dispatch verbatim to stock `NDTensors.svd`. Call at
top level (before calling `svd` or `dmrg`) to avoid Julia world-age lag.
"""
function install_svd_hook!()
    _hook_installed[] && return nothing
    stock_path = joinpath(dirname(pathof(NDTensors)), "blocksparse", "linearalgebra.jl")
    lines = readlines(stock_path)
    i1 = findfirst(l -> startswith(l, "function svd("), lines)
    i2 = findfirst(i -> i > i1 && startswith(lines[i], "    return U, S, V, Spectrum"), eachindex(lines))
    src = join(lines[i1:(i2 + 1)], "\n")
    src = replace(src, "function svd(" => "function _stock_blocksparse_svd_f64("; count = 1)
    src = replace(src, "T::Tensor{ElT, 2, <:BlockSparse};" => "T::Tensor{Float64, 2, <:BlockSparse};"; count = 1)
    src = replace(src, ") where {ElT}" => ")"; count = 1)
    src = replace(src, "ElT" => "Float64")
    Base.include_string(NDTensors, src, "stock_blocksparse_svd_f64.jl")

    modref = @__MODULE__
    Core.eval(NDTensors, :(const _PAR_SVD_MOD = $modref))
    Base.include_string(NDTensors, """
        function svd(
            T::Tensor{Float64, 2, <:BlockSparse};
            min_blockdim = nothing,
            mindim = nothing,
            maxdim = nothing,
            cutoff = nothing,
            alg = nothing,
            use_absolute_cutoff = nothing,
            use_relative_cutoff = nothing
        )
            if get(task_local_storage(), :NDTensors_block_par_svd, false)
                t0 = time_ns()
                res, handled = _PAR_SVD_MOD.par_svd(
                    T; min_blockdim, mindim, maxdim, cutoff, alg,
                    use_absolute_cutoff, use_relative_cutoff
                )
                if handled
                    _PAR_SVD_MOD.svd_time_ns[] += Int64(time_ns() - t0)
                    _PAR_SVD_MOD.svd_calls[] += 1
                    return res
                end
            end
            return _stock_blocksparse_svd_f64(
                T; min_blockdim, mindim, maxdim, cutoff, alg,
                use_absolute_cutoff, use_relative_cutoff
            )
        end
    """, "par_svd_hook.jl")
    _hook_installed[] = true
    return nothing
end

end
