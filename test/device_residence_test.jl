# Wrapped in a module: runtests.jl includes every file into one namespace.
module DeviceResidenceTest

using Test
using KPM
using LinearAlgebra
using SparseArrays
using Random

include("ed_reference.jl")
using .EDReference: square_model

# A stand-in device, so the placement contract of `KPM.to_device` and of the
# flag-placed entry points is testable without a GPU. "Device" arrays are host
# arrays; a moved sparse matrix becomes a `MockResident`, which stands for a
# device-resident operator. It is deliberately not an `AbstractMatrix`, so its
# `mul!` methods cannot collide with LinearAlgebra's.
struct MockDevice <: KPM.AbstractDevice end

struct MockResident{T,M<:AbstractMatrix{T}}
    data::M
end
Base.eltype(::Type{<:MockResident{T}}) where {T} = T
Base.size(A::MockResident, d...) = size(A.data, d...)
Base.adjoint(A::MockResident) = MockResident(copy(adjoint(A.data)))
LinearAlgebra.mul!(
    Y::AbstractVecOrMat,
    A::MockResident,
    X::AbstractVecOrMat,
    α::Number,
    β::Number,
) = mul!(Y, A.data, X, α, β)
LinearAlgebra.mul!(Y::AbstractVecOrMat, A::MockResident, X::AbstractVecOrMat) =
    mul!(Y, A.data, X)
Base.:*(A::MockResident, X::AbstractVecOrMat) = A.data * X

KPM.device_transfer(::MockDevice, x::Array, T) = Array{T}(x)
# Counts sparse uploads, so a skipped placement fails the positive tests.
const SPARSE_UPLOADS = Ref(0)
function KPM.device_transfer(::MockDevice, x::SparseMatrixCSC, T)
    SPARSE_UPLOADS[] += 1
    return MockResident(SparseMatrixCSC{T}(x))
end
function uploads(f)
    SPARSE_UPLOADS[] = 0
    result = f()
    return result, SPARSE_UPLOADS[]
end
KPM.device_transfer(::MockDevice, x::MockResident, T) = KPM._keep_resident(x, T)
KPM.device_zeros(::MockDevice, args...) = zeros(args...)
KPM.device_rand(::MockDevice, args...) = rand(args...)
KPM.device_free_memory(::MockDevice) = Sys.free_memory()

# Under KPM_TEST_GPU=1 the CUDA device is active; every testset below picks
# its device explicitly and restores the previous one.
function with_device(f, device)
    previous = KPM.ACTIVE_DEVICE[]
    KPM.ACTIVE_DEVICE[] = device
    try
        return f()
    finally
        KPM.ACTIVE_DEVICE[] = previous
    end
end

# A matrix-free operator: supports mul!, nothing else.
struct ShiftOperator
    A::SparseMatrixCSC{Float64,Int}
end
Base.size(S::ShiftOperator, d...) = size(S.A, d...)
Base.eltype(::Type{ShiftOperator}) = Float64
LinearAlgebra.mul!(
    Y::AbstractVecOrMat,
    S::ShiftOperator,
    X::AbstractVecOrMat,
    α::Number,
    β::Number,
) = mul!(Y, S.A, X, α, β)
LinearAlgebra.mul!(Y::AbstractVecOrMat, S::ShiftOperator, X::AbstractVecOrMat) =
    mul!(Y, S.A, X)

# An operand whose element type cannot be computed.
struct NoEltype end
Base.eltype(::Type{NoEltype}) = error("NoEltype has no element type")

# A matrix-free operator whose recurrence must never start.
struct ExplodingOperator
    n::Int
end
Base.size(E::ExplodingOperator, d...) = (E.n, E.n)[d...]
LinearAlgebra.mul!(Y::AbstractVecOrMat, E::ExplodingOperator, X::AbstractVecOrMat, α::Number, β::Number) =
    error("ExplodingOperator: recurrence ran")
LinearAlgebra.mul!(Y::AbstractVecOrMat, E::ExplodingOperator, X::AbstractVecOrMat) =
    error("ExplodingOperator: recurrence ran")

# The ArgumentError thrown by f(), or nothing.
function caught(f)
    try
        f()
    catch err
        err isa ArgumentError && return err
        rethrow()
    end
    return nothing
end

const NH = 12
const NC = 8
const NR = 2
const CHAIN = spdiagm(1 => fill(-0.4, NH - 1), -1 => fill(-0.4, NH - 1))
const CURRENT = spdiagm(1 => fill(0.3im, NH - 1), -1 => fill(-0.3im, NH - 1))
const PSI = KPM.random_phase_vectors(Xoshiro(7), NH, NR)

const BDG_H, BDG_POS, BDG_DISP = square_model(2, 2)
const BDG_KW = (mu = -0.3, U = 1.0, n = fill(0.5, 4), Delta = fill(0.2 + 0.0im, 4))
bdg_sparse() = KPM.BdGOperator(BDG_H; BDG_KW...)
bdg_dense() = KPM.BdGOperator(Matrix(BDG_H); BDG_KW...)

# Operands that cannot be placed, with the error text each must produce.
const UNMOVABLE = [
    ("SubArray", view(CHAIN, :, :), r"cannot move a SubArray"),
    ("Hermitian", Hermitian(CHAIN), r"cannot move a \S*Hermitian"),
    ("Adjoint", CHAIN', r"cannot move a \S*Adjoint"),
    ("matrix-free", ShiftOperator(CHAIN), r"cannot move a \S*ShiftOperator"),
    (
        "resident, wrong eltype",
        MockResident(CHAIN),
        r"element type Float64, not the requested ComplexF64; convert the element type",
    ),
]

@testset "CPU: to_device is the identity for every operand" begin
    with_device(KPM.CPUDevice()) do
        @test !KPM.whichcore()
        operands = Any[
            Matrix(CHAIN),
            CHAIN,
            view(CHAIN, :, :),
            Hermitian(CHAIN),
            CHAIN',
            bdg_sparse(),
            bdg_dense(),
            KPM.ScaledOperator(bdg_dense(), 2.0, 0.0),
            ShiftOperator(CHAIN),
            x->2x,
            MockResident(CHAIN),
        ]
        for x in operands
            @test KPM.to_device(x) === x
            @test KPM.to_device(x, ComplexF32) === x
        end
        # the one-argument CPU call never asks for an element type
        @test KPM.to_device(Union{}) === Union{}
        @test KPM.to_device(NoEltype()) === NoEltype()
    end
end

@testset "mock device: what to_device moves and what it refuses" begin
    with_device(MockDevice()) do
        @test KPM.whichcore()
        Hd = KPM.to_device(CHAIN, ComplexF64)
        @test Hd isa MockResident{ComplexF64}
        @test Hd.data == CHAIN
        @test KPM.to_device(Hd, ComplexF64) === Hd
        @test KPM.to_device(Matrix(CHAIN), ComplexF64) isa Matrix{ComplexF64}

        # BdG: a sparse h assembles; dense blocks throw; ScaledOperator recurses
        op = bdg_sparse()
        @test KPM.to_device(op).data == KPM.bdg_assemble(op)
        S = KPM.to_device(KPM.ScaledOperator(op, 3.0, 0.5))
        @test S isa KPM.ScaledOperator && S.op isa MockResident{ComplexF64}
        @test (S.a, S.b) == (3.0, 0.5)
        err = caught(() -> KPM.to_device(bdg_dense()))
        @test err isa ArgumentError && occursin("sparse matrix h", err.msg)
        @test caught(() -> KPM.to_device(KPM.ScaledOperator(bdg_dense(), 3.0, 0.0))) isa
              ArgumentError
        # a dense matrix D passes the gate
        op_dense_D = KPM.BdGOperator(BDG_H; BDG_KW..., Delta = nothing, D = Matrix{ComplexF64}(0.2I, 4, 4))
        @test KPM.to_device(op_dense_D) isa MockResident{ComplexF64}

        # ScaledOperator: T names the wrapped storage, so re-placement is the identity
        for T in (Float32, ComplexF32)
            S1 = KPM.to_device(KPM.ScaledOperator(SparseMatrixCSC{T}(CHAIN), 2.0, 0.0), T)
            @test S1.op isa MockResident{T}
            @test KPM.to_device(S1) === S1
            @test KPM.to_device(S1, T) === S1
            @test caught(() -> KPM.to_device(S1, ComplexF64)) isa ArgumentError
        end

        for (kind, x, msg) in UNMOVABLE
            err = caught(() -> KPM.to_device(x, ComplexF64))
            @test err isa ArgumentError
            @test occursin(msg, err.msg)
        end
        err = caught(() -> KPM.to_device(x -> 2x))
        @test err isa ArgumentError && occursin("materialize it first", err.msg)

        # the lenient internal path moves plain arrays and sparse matrices
        # (data, not operators) and leaves anything else where it is
        @test KPM.maybe_to_device(view(PSI, :, 1:1)) isa SubArray
        @test KPM.maybe_to_device(CHAIN) isa MockResident{Float64}
        @test KPM.maybe_to_device(CHAIN, ComplexF64) isa MockResident{ComplexF64}
        @test KPM.maybe_to_device(Hermitian(CHAIN)) isa Hermitian
        @test KPM.maybe_to_device(Hd) === Hd
        sparse_moments = sparse(ComplexF64[1 0 0; 0 0.5 0; 0 0 0.25])
        @test KPM.mu2D_apply_kernel_and_h(sparse_moments, 3, KPM.JacksonKernel; dims = Int[]) isa
              MockResident{ComplexF64}
        @test KPM.maybe_to_device(sparse(PSI)) isa MockResident{ComplexF64}
    end
end

kpm1(H; kw...) =
    (mu = zeros(ComplexF64, NR, NC); KPM.kpm_1d!(H, NC, NR, NH, mu, copy(PSI); kw...); mu)
kpm1lr(H) = (
    mu = zeros(ComplexF64, NR, NC);
    KPM.kpm_1d!(H, NC, NR, NH, mu, copy(PSI), copy(PSI));
    mu
)
kpm1c(H, J) = (
    mu = zeros(ComplexF64, NR, NC);
    KPM.kpm_1d_current!(H, J, NC, NR, NH, mu, copy(PSI));
    mu
)
kpm2(H, Jα, Jβ; kw...) = (
    μ = zeros(ComplexF64, NC, NC);
    KPM.kpm_2d!(H, Jα, Jβ, NC, NR, NH, μ, copy(PSI); kw...);
    μ
)
kpm3(H, Jα, Jβ, Jγ) = (
    μ = zeros(ComplexF64, NC, NC, NC);
    KPM.kpm_3d!(H, Jα, Jβ, Jγ, NC, NR, NH, μ, copy(PSI), copy(PSI));
    μ
)

const RH = KPM.RescaledHamiltonian(CHAIN, 2.0, 0.1)
const XS = collect(1.0:NH)
const YS = collect(Float64, mod.(1:NH, 3))
typed_calls(h) = [
    ("evolve", () -> KPM.evolve(h, PSI[:, 1], 0.7)),
    ("fermi_projector", () -> KPM.fermi_projector(h, PSI; Ef = 0.0, NC = 16)),
    ("chern_marker", () -> KPM.chern_marker(h, XS, YS; Ef = 0.0, sites = 1:3, NC = 16)),
    (
        "chern_marker_region",
        () -> KPM.chern_marker_region(
            h,
            XS,
            YS;
            Ef = 0.0,
            region = 2:5,
            rng = Xoshiro(1),
            NR = 2,
            NC = 16,
        ),
    ),
]

@testset "mock device: flag-placed entry points throw for an operator that cannot move" begin
    with_device(MockDevice()) do
        for (kind, x, msg) in UNMOVABLE
            @testset "$kind" begin
                calls = [
                    ("kpm_1d!: H", () -> kpm1(x)),
                    ("kpm_1d!: H", () -> kpm1lr(x)),
                    (
                        "kpm_1d!: H",
                        () -> KPM.kpm_1d!(x, NC, NR, NH, zeros(ComplexF64, NR, NC)),
                    ),
                    ("kpm_1d_current!: H", () -> kpm1c(x, CURRENT)),
                    ("kpm_1d_current!: Jα", () -> kpm1c(CHAIN, x)),
                    ("kpm_2d!: H", () -> kpm2(x, CURRENT, CURRENT)),
                    ("kpm_2d!: Jα", () -> kpm2(CHAIN, x, CURRENT)),
                    ("kpm_2d!: Jβ", () -> kpm2(CHAIN, CURRENT, x)),
                    ("kpm_3d!: H", () -> kpm3(x, CURRENT, CURRENT, CURRENT)),
                    ("kpm_3d!: Jα", () -> kpm3(CHAIN, x, CURRENT, CURRENT)),
                    ("kpm_3d!: Jβ", () -> kpm3(CHAIN, CURRENT, x, CURRENT)),
                    ("kpm_3d!: Jγ", () -> kpm3(CHAIN, CURRENT, CURRENT, x)),
                ]
                for (context, f) in calls
                    err = caught(f)
                    @test err isa ArgumentError
                    @test startswith(err.msg, context)
                    @test occursin(msg, err.msg)
                end
                # typed entry points point at the caller-placed alternatives
                for (name, f) in typed_calls(KPM.RescaledHamiltonian(x, 2.0, 0.1))
                    err = caught(f)
                    @test err isa ArgumentError
                    @test startswith(err.msg, name * ": ")
                    @test occursin(msg, err.msg)
                    @test occursin("KPM.evolve!", err.msg) &&
                          occursin("KPM.chebyshev_action!", err.msg)
                end
            end
        end

        # a dense-h BdG operator as H, through the raw and typed entry points
        Hs = KPM.ScaledOperator(bdg_dense(), 4.0, 0.0)
        NB = size(Hs, 1)
        mu = zeros(ComplexF64, NR, NC)
        err = caught(
            () -> KPM.kpm_1d!(
                Hs,
                NC,
                NR,
                NB,
                mu,
                KPM.random_phase_vectors(Xoshiro(2), NB, NR),
            ),
        )
        @test err isa ArgumentError &&
              occursin("kpm_1d!: H", err.msg) &&
              occursin("sparse matrix h", err.msg)
        err = caught(
            () -> KPM.evolve(
                KPM.RescaledHamiltonian(Hs, 4.0, 0.0),
                ones(ComplexF64, NB),
                0.3,
            ),
        )
        @test err isa ArgumentError && occursin("evolve: ", err.msg)
        q = [0.0, pi]
        for f in (
            () -> KPM.superfluid_stiffness(
                bdg_dense(),
                BDG_POS,
                q;
                beta = 4.0,
                eta = 0.3,
                disp = BDG_DISP,
                NC = 16,
                NR = 2,
                volume = 4.0,
            ),
            () -> KPM.diamagnetic_term(
                bdg_dense(),
                BDG_POS;
                disp = BDG_DISP,
                beta = 4.0,
                NC = 16,
                NR = 2,
                volume = 4.0,
            ),
        )
            err = caught(f)
            @test err isa ArgumentError && occursin("sparse matrix h", err.msg)
        end
    end
end

@testset "mock device: no output or supplied workspace is written before the throw" begin
    with_device(MockDevice()) do
        bad = Hermitian(CHAIN)
        sentinel = complex(NaN, NaN)
        μ2 = fill(sentinel, NC, NC)
        @test caught(
            () -> KPM.kpm_2d!(bad, CURRENT, CURRENT, NC, NR, NH, μ2, copy(PSI)),
        ) isa ArgumentError
        @test all(isequal(sentinel), μ2)
        ψ0r = fill(sentinel, NH, NR)
        ψ0l = fill(sentinel, NH, NR)
        μ3 = fill(sentinel, NC, NC, NC)
        @test caught(
            () -> KPM.kpm_3d!(
                bad,
                CURRENT,
                CURRENT,
                CURRENT,
                NC,
                NR,
                NH,
                μ3,
                copy(PSI),
                copy(PSI);
                ψ0r,
                ψ0l,
            ),
        ) isa ArgumentError
        @test all(isequal(sentinel), ψ0r) &&
              all(isequal(sentinel), ψ0l) &&
              all(isequal(sentinel), μ3)
        α_all = fill(sentinel, NH, NR, 2)
        mu = fill(sentinel, NR, NC)
        @test caught(() -> KPM.kpm_1d!(bad, NC, NR, NH, mu, copy(PSI); α_all)) isa
              ArgumentError
        @test all(isequal(sentinel), α_all) && all(isequal(sentinel), mu)
        Jα_psi = fill(sentinel, NH, NR)
        @test caught(
            () -> KPM.kpm_1d_current!(CHAIN, bad, NC, NR, NH, mu, copy(PSI); α_all, Jα_psi),
        ) isa ArgumentError
        @test all(isequal(sentinel), α_all) && all(isequal(sentinel), Jα_psi)
    end
end

@testset "mock device: movable operators pass placement and reproduce the CPU" begin
    ref1, ref1lr, ref1c, ref2, ref3, ref_typed, ref_dc = with_device(KPM.CPUDevice()) do
        (
            kpm1(CHAIN),
            kpm1lr(CHAIN),
            kpm1c(CHAIN, CURRENT),
            kpm2(CHAIN, CURRENT, CURRENT),
            kpm3(CHAIN, CURRENT, CURRENT, CURRENT),
            [f() for (_, f) in typed_calls(RH)],
            KPM.dc_long(CHAIN, CURRENT, 2.0, [NC], NR, NH; psi_in = copy(PSI)),
        )
    end
    with_device(MockDevice()) do
        @test kpm1(CHAIN) ≈ ref1
        @test kpm1lr(CHAIN) ≈ ref1lr
        @test kpm1c(CHAIN, CURRENT) ≈ ref1c
        @test kpm2(CHAIN, CURRENT, CURRENT) ≈ ref2
        μ3, n3 = uploads(() -> kpm3(CHAIN, CURRENT, CURRENT, CURRENT))
        @test μ3 ≈ ref3
        @test n3 == 4
        # an operator placed once, as a resident ComplexF64 operand
        Hd = KPM.to_device(CHAIN, ComplexF64)
        @test kpm2(Hd, CURRENT, CURRENT) ≈ ref2
        for ((name, f), ref) in zip(typed_calls(RH), ref_typed)
            @test f() ≈ ref
        end
        # dc_long materializes with sparse() first: a Hermitian H is accepted
        dc, ndc = uploads(
            () -> KPM.dc_long(Hermitian(CHAIN), CURRENT, 2.0, [NC], NR, NH; psi_in = copy(PSI)),
        )
        @test dc ≈ ref_dc
        @test ndc == 2
    end
end

@testset "mock device: SCF and stiffness" begin
    scf_kw = (beta = 4.0, NC = 64, mix = 0.5, maxiter = 3, tol_delta = 1e-14, tol_n = 1e-14)
    stiff_kw() = (
        beta = 4.0,
        eta = 0.3,
        disp = BDG_DISP,
        NC = 16,
        NR = 2,
        volume = 4.0,
        rng = Xoshiro(3),
    )
    q = [0.0, pi]
    ref_dense, op_ref = bdg_dense(), bdg_sparse()
    res_ref, stiff_ref = with_device(KPM.CPUDevice()) do
        KPM.bdg_solve!(op_ref; scf_kw...)
        KPM.bdg_solve!(ref_dense; scf_kw...),
        KPM.superfluid_stiffness(bdg_sparse(), BDG_POS, q; stiff_kw()...)
    end
    with_device(MockDevice()) do
        # a dense-h operator cannot be placed: the SCF keeps it on the host
        op = bdg_dense()
        res = KPM.bdg_solve!(op; scf_kw...)
        @test res.iterations == res_ref.iterations
        @test op.Δ == ref_dense.Δ && op.n == ref_dense.n
        # an assemblable operator runs on the placed (assembled) matrix
        op_s = bdg_sparse()
        res_s, nscf = uploads(() -> KPM.bdg_solve!(op_s; scf_kw...))
        @test op_s.Δ ≈ op_ref.Δ atol = 1e-10
        @test nscf == res_s.iterations   # one assembled upload per iteration
        # a supplied Hs is placed before the stability probe can run on it
        bad_Hs = KPM.ScaledOperator(ExplodingOperator(8), 4.0, 0.0)
        err = caught(
            () -> KPM.diamagnetic_term(
                bdg_sparse(),
                BDG_POS;
                disp = BDG_DISP,
                beta = 4.0,
                NC = 16,
                NR = 2,
                volume = 4.0,
                a = 4.0,
                Hs = bad_Hs,
            ),
        )
        @test err isa ArgumentError
        @test startswith(err.msg, "diamagnetic_term: Hs: ")
        @test occursin("ExplodingOperator", err.msg)
        dia_kw = (disp = BDG_DISP, beta = 4.0, NC = 16, NR = 2, volume = 4.0, a = 4.0)
        dia_ref = KPM.diamagnetic_term(bdg_sparse(), BDG_POS; dia_kw..., rng = Xoshiro(5))
        good_Hs = KPM.to_device(KPM.ScaledOperator(bdg_sparse(), 4.0, 0.0))
        @test KPM.diamagnetic_term(
            bdg_sparse(),
            BDG_POS;
            dia_kw...,
            rng = Xoshiro(5),
            Hs = good_Hs,
        ) ≈ dia_ref rtol = 1e-12
        stiff = KPM.superfluid_stiffness(bdg_sparse(), BDG_POS, q; stiff_kw()...)
        @test stiff.Pi_SC ≈ stiff_ref.Pi_SC rtol = 1e-10
        @test stiff.Pi_N ≈ stiff_ref.Pi_N rtol = 1e-10
    end
end

end # module
