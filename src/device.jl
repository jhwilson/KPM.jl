using Random
using SparseArrays
using LinearAlgebra

"""
    AbstractDevice

Execution device for KPM workspaces. The base package provides `CPUDevice`;
the CUDA package extension (`ext/KPMCUDAExt.jl`) adds a GPU device and
activates it automatically when a functional GPU is present.
"""
abstract type AbstractDevice end

struct CPUDevice <: AbstractDevice end

# Set once by the CUDA extension's `__init__`; never mutated elsewhere.
const ACTIVE_DEVICE = Ref{AbstractDevice}(CPUDevice())

"""
    whichcore()

Return `true` when GPU support is active (CUDA loaded and a functional GPU
present), `false` for CPU-only operation.
"""
whichcore() = !(ACTIVE_DEVICE[] isa CPUDevice)

"""
    to_device(x[, T = eltype(x)])

Move the operator or array `x` to the active device with element type `T`
(real or complex floating-point).

With no GPU active ([`whichcore`](@ref) is `false`) this returns `x` itself,
whatever `x` is, and never throws. With the CUDA extension active:

- a host `Array` becomes a `CuArray{T}`, and a `SparseMatrixCSC` a
  `CuSparseMatrixCSR{T}`, CUSPARSE's preferred layout. Device sparse indices
  are 32-bit (`Cint`): dimensions and nnz must stay below `typemax(Int32)`;
- a [`BdGOperator`](@ref) with a sparse `h` and matrix `h_hole` and `D`
  blocks (a dense matrix `D` is fine) is assembled with
  [`bdg_assemble`](@ref) and moved as one CSR matrix;
- a [`ScaledOperator`](@ref) moves the operator it wraps; for it, `T` and
  its default refer to the wrapped operator's storage, so placing an
  already-placed `ScaledOperator` returns it unchanged;
- an operand already on the device (`CuArray`, CUSPARSE matrix) is returned
  unchanged when its element type is `T`, and throws an `ArgumentError`
  otherwise: convert the element type before uploading, e.g.
  `KPM.to_device(H, ComplexF64)`. A contiguous view of a `CuArray` is itself
  a `CuArray` and passes;
- any other type throws an `ArgumentError`. This includes the `SubArray`,
  `Hermitian`, `Symmetric`, `Adjoint` and `Transpose` wrappers, of host or
  device matrices; a `BdGOperator` whose `h` is not sparse or whose `h_hole`
  or `D` is matrix-free; and other matrix-free operators. Materialize such an
  operand first (`sparse(x)`, `Matrix(x)`, `collect(x)`).

The flag-placed entry points ([`kpm_1d!`](@ref), [`kpm_1d_current!`](@ref),
[`kpm_2d!`](@ref), [`kpm_3d!`](@ref), the typed [`evolve`](@ref),
[`fermi_projector`](@ref), [`chern_marker`](@ref),
[`chern_marker_region`](@ref), [`superfluid_stiffness`](@ref),
[`diamagnetic_term`](@ref)) call this on their operators, so with a GPU
active they throw for an operator that cannot move. Calling it yourself
places an operator once for reuse across calls, or for the caller-placed
routines ([`chebyshev_action!`](@ref), [`evolve!`](@ref),
[`bdg_channel_moments`](@ref)), which run where the operator lives. The
moment recurrences run in `ComplexF64` by default, so place operators for
them with `T = ComplexF64`; the two `kpm_1d!` methods instead place with
`eltype(α_all)`, so a `ComplexF32` workspace takes a `ComplexF32` operator.
Copy a device array back to the host with `Array(x)`.
"""
to_device(x) = whichcore() ? device_transfer(ACTIVE_DEVICE[], x, _storage_eltype(x)) : x
to_device(x, T::Type) = whichcore() ? device_transfer(ACTIVE_DEVICE[], x, T) : x

# The element type `to_device` requests by default; a lazy wrapper defers to
# the storage it wraps (see the `ScaledOperator` method).
_storage_eltype(x) = eltype(x)

# Device hook behind `to_device`; only reached with a non-CPU device active.
device_transfer(dev::AbstractDevice, x, T) = throw(
    ArgumentError(
        "KPM.to_device: cannot move a $(typeof(x)) to the active device $(typeof(dev)); " *
        "materialize it first (e.g. sparse(x), Matrix(x) or collect(x))",
    ),
)

# For device hooks: an operand that is already resident moves nowhere, and a
# silent element-type change is refused.
function _keep_resident(x, T)
    eltype(x) == T || throw(
        ArgumentError(
            "KPM.to_device: the $(typeof(x)) is already on the device with element type " *
            "$(eltype(x)), not the requested $T; convert the element type before uploading",
        ),
    )
    return x
end

# Flag-placed entry points: `to_device` with the call site named in the error.
function _place_operator(x, T, context::AbstractString, hint::AbstractString = "")
    try
        return to_device(x, T)
    catch err
        err isa ArgumentError || rethrow()
        throw(ArgumentError("$context: $(err.msg)$hint"))
    end
end

# Lenient transfer for probe blocks and internal data: a plain `Array` or
# `SparseMatrixCSC` moves, anything else (views, arrays already on the
# device) is returned unchanged.
maybe_to_device(x::Union{Array,SparseMatrixCSC}, T = eltype(x)) = to_device(x, T)
maybe_to_device(x, T = eltype(x)) = x

"""
    maybe_to_host(x)

Copy `x` back to host memory; no-op for host arrays and numbers.
"""
maybe_to_host(x::Union{Array,SparseMatrixCSC,SubArray,Number}) = x

"""
    maybe_on_device_zeros(args...)
    maybe_on_device_rand(args...)

Allocate like `zeros`/`rand`, on the active device.
"""
maybe_on_device_zeros(args...) = device_zeros(ACTIVE_DEVICE[], args...)
maybe_on_device_rand(args...) = device_rand(ACTIVE_DEVICE[], args...)

device_zeros(::CPUDevice, args...) = zeros(args...)
device_rand(::CPUDevice, args...) = rand(args...)

"""
    device_free_memory([device])

Return the number of bytes currently available for workspace allocations on
`device`. The no-argument form queries the active device.
"""
device_free_memory() = device_free_memory(ACTIVE_DEVICE[])
device_free_memory(::CPUDevice) = Sys.free_memory()

on_host_rand(args...) = rand(args...)
on_host_zeros(args...) = zeros(args...)

"""
    to_device_of(ref, x)
    device_zeros_of(ref, T, dims...)

Residence-following helpers: place `x` (or a fresh zeros array) on the same
device as the operator/array `ref`, regardless of the globally active device.
Host references leave host arrays untouched; the CUDA extension adds methods
for device-resident references. Used by the BdG paths, where the caller
decides device residence once (by converting the operator) and every
workspace follows it.
"""
to_device_of(ref, x) = x
device_zeros_of(ref, T::Type, dims...) = zeros(T, dims...)
