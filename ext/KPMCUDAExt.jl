module KPMCUDAExt

using KPM
using CUDA
using CUDA.CUSPARSE
using SparseArrays
using LinearAlgebra
import LinearAlgebra: mul!

# GPU execution device. All methods below are defined on CUDA-specific types
# (CUDADevice, CuArray, CuSparseMatrixCSR) so nothing in the base package is
# overwritten and the extension precompiles normally.
struct CUDADevice <: KPM.AbstractDevice end

function __init__()
    if CUDA.functional()
        KPM.ACTIVE_DEVICE[] = CUDADevice()
        @info "KPM.jl: CUDA GPU support active (experimental)."
    end
end

# --- device transfer & allocation -----------------------------------------

# Sparse matrices go to CSR (CUSPARSE's preferred layout for SpMM) and are cast
# to `expect_eltype` so mul! against the complex Chebyshev vectors is supported.
KPM.to_device(::CUDADevice, x::SparseMatrixCSC, expect_eltype) =
    CuSparseMatrixCSR{expect_eltype}(x)
KPM.to_device(::CUDADevice, x::Array, expect_eltype) = CuArray{expect_eltype}(x)
KPM.to_device(
    ::CUDADevice,
    x::Union{AbstractCuSparseMatrix,CuSparseMatrixCSR,CuSparseMatrixCSC},
    expect_eltype,
) = x
KPM.to_device(::CUDADevice, x::CuArray, expect_eltype) = x

KPM.maybe_to_host(x::CuArray) = Array(x)
# Views of device arrays (e.g. the kpm_2d! GEMM result block) must copy too;
# the base SubArray method would hand a device view to host code.
KPM.maybe_to_host(x::SubArray{<:Any,<:Any,<:CuArray}) = Array(x)
KPM.maybe_to_host(x::CuSparseMatrixCSR) = SparseMatrixCSC(x)
KPM.maybe_to_host(x::CuSparseMatrixCSC) = SparseMatrixCSC(x)

KPM.device_zeros(::CUDADevice, args...) = CUDA.zeros(args...)
KPM.device_rand(::CUDADevice, args...) = CUDA.rand(args...)
KPM.device_free_memory(::CUDADevice) = CUDA.available_memory()

# --- BdG operators -----------------------------------------------------------

# The GPU path for BdG runs on the assembled sparse matrix: blockwise
# matrix-free mul! would need strided CUSPARSE views, so instead the operator
# is materialized (cheap, O(nnz)) and moved as one CSR matrix. Matrix-free
# blocks cannot be assembled, and a dense h would blow up into a near-full
# sparse matrix rebuilt every SCF iteration — both stay on the host, and
# every workspace follows them there via to_device_of/device_zeros_of.
function KPM.to_device(dev::CUDADevice, op::KPM.BdGOperator, expect_eltype)
    (KPM._bdg_assemblable(op) && getfield(op, :h) isa SparseArrays.AbstractSparseMatrix) ||
        return op
    return KPM.to_device(dev, KPM.bdg_assemble(op), expect_eltype)
end

KPM.to_device(dev::CUDADevice, S::KPM.ScaledOperator, expect_eltype) =
    KPM.ScaledOperator(KPM.to_device(dev, S.op, expect_eltype), S.a, S.b)

# Residence-following workspace helpers keyed on device-resident references.
# CUDA.jl >= 5.11 rebases the CUSPARSE matrix types onto GPUArrays abstract
# sparse types, so CuSparseMatrixCSR is no longer <: AbstractCuSparseMatrix;
# list the concrete formats alongside the legacy abstract type.
const _CuOpRef = Union{AbstractCuSparseMatrix,CuSparseMatrixCSR,CuSparseMatrixCSC,CuArray}
KPM.to_device_of(::_CuOpRef, x::Array) = CuArray(x)
KPM.to_device_of(::_CuOpRef, x::CuArray) = x
KPM.device_zeros_of(::_CuOpRef, T::Type, dims...) = CUDA.zeros(T, dims...)

# Device-resident probe blocks seed the action recurrence by direct
# assignment; the slot is complex, so mixed-eltype assignment widens in the
# broadcast. Only fires when both sides live on the GPU (a host slot with a
# CuArray V falls back to the generic host path, which copies through Array).
KPM._seed_slot!(slot::CuMatrix, Hn, V::CuMatrix) = (slot .= V; nothing)

# --- Chebyshev three-term recurrence ---------------------------------------

# α_{n+1} = 2 H α_n - α_{n-1}, fused into one 5-arg mul! that overwrites the
# α_{n-1} buffer. Contiguous views of CuArrays are CuArrays, so these methods
# catch the whole GPU path of kpm_1d!/kpm_2d!.
function KPM.chebyshev_iter_single(H, V_pp_in::CuArray, V_p_in::CuArray)
    T = eltype(V_pp_in)
    mul!(V_pp_in, H, V_p_in, T(2), T(-1))
    return nothing
end

function KPM.chebyshev_iter_single(H, V_pp_in::CuArray, V_p_in::CuArray, V_out::CuArray)
    V_out === V_pp_in || (V_out .= V_pp_in)
    KPM.chebyshev_iter_single(H, V_out, V_p_in)
end

# Index-based variants on a 3D workspace V_all[:, :, i].
function KPM.chebyshev_iter_single(H, V_all::CuArray, i_pp_in::Int64, i_p_in::Int64)
    KPM.chebyshev_iter_single(H, view(V_all, :, :, i_pp_in), view(V_all, :, :, i_p_in))
    return nothing
end

function KPM.chebyshev_iter_single(
    H,
    V_all::CuArray,
    i_pp_in::Int64,
    i_p_in::Int64,
    i_out::Int64,
)
    view(V_all, :, :, i_out) .= view(V_all, :, :, i_pp_in)
    KPM.chebyshev_iter_single(H, V_all, i_out, i_p_in)
end

function KPM.chebyshev_iter(H, ψviews::Array{<:CuArray}, n::Int64)
    for i = 3:n
        KPM.chebyshev_iter_single(H, ψviews[i-2], ψviews[i-1], ψviews[i])
    end
end

function KPM.chebyshev_iter_wrap(H, ψviews::Array{<:CuArray}, n::Int64)
    KPM.chebyshev_iter_single(H, ψviews[n-1], ψviews[n], ψviews[1])
    KPM.chebyshev_iter_single(H, ψviews[n], ψviews[1], ψviews[2])
end

# --- moment reductions ------------------------------------------------------

KPM.moment_accumulator(A::CuArray, target::Union{Array,SubArray}) =
    CUDA.zeros(eltype(target), size(target))

function KPM.columnwise_dot!(
    target::CuArray,
    n::Int,
    A::CuArray,
    B::CuArray;
    alpha::Number = 1,
    beta_col::Int = 0,
    beta_scale::Number = 0,
)
    # fused reduction: no NH×NR temporary per Chebyshev step
    reduced = vec(mapreduce((a, b) -> conj(a) * b, +, A, B; dims = 1))
    if beta_col == 0
        view(target, :, n) .= alpha .* reduced
    else
        view(target, :, n) .= alpha .* reduced .+ beta_scale .* view(target, :, beta_col)
    end
    return nothing
end

function KPM.copy_moment_accumulator!(target::Union{Array,SubArray}, source::CuArray)
    copyto!(target, Array(source))
    return nothing
end

# --- Chebyshev polynomial evaluation (DoS reconstruction) -------------------

function KPM.chebyshev_lin_trans(x_grid::CuArray, n_grid::CuArray, mu_tilde::CuArray)
    Nx = length(x_grid)
    Nn = length(n_grid)
    y = CUDA.zeros(complex(eltype(x_grid)), Nx)
    Nx == 0 && return y  # empty in-band grid: dos() permits this
    threads = 256
    blocks = min(cld(Nx, threads), 1024)
    @cuda threads=threads blocks=blocks chebyshev_lin_trans_cuda!(
        x_grid,
        n_grid,
        mu_tilde,
        Nx,
        Nn,
        y,
    )
    return y
end

function chebyshev_lin_trans_cuda!(x_grid, n_grid, mu_tilde, Nx, Nn, y)
    index0 = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x
    for nx = index0:stride:Nx
        acc = zero(eltype(y))
        for nn = 1:Nn
            acc += cos(n_grid[nn] * acos(x_grid[nx])) * mu_tilde[nn]
        end
        y[nx] = acc
    end
    return nothing
end

# --- dc_long accumulation ---------------------------------------------------

function KPM.broadcast_assign!(
    y_all::CuArray,
    y_all_views,
    x::CuArray,
    c_all::CuArray,
    idx_max::Int,
)
    threads = 512
    block_count_x = min(cld(length(x), threads), 1024)
    @cuda threads=threads blocks=(block_count_x, idx_max) cu_broadcast_assign!(
        y_all,
        x,
        c_all,
    )
    return nothing
end

function cu_broadcast_assign!(y_all, x, c_all)
    index = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x
    c_idx = blockIdx().y
    x_l = length(x)
    for i = index:stride:x_l
        @inbounds y_all[i+(c_idx-1)*x_l] += x[i] * c_all[c_idx]
    end
    return nothing
end

end # module
