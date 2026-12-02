using Test
using LinearAlgebra
using Random
using SparseArrays
using KPM

function _blocking_model(rng, L)
    N = L^2
    H = zeros(ComplexF64, N, N)
    for y = 1:L, x = 1:L
        i = x + L * (y - 1)
        x < L && (H[i, i+1] = H[i+1, i] = -1)
        y < L && (H[i, i+L] = H[i+L, i] = -1)
    end
    A = randn(rng, ComplexF64, N, N)
    H .+= 0.03 .* Matrix(Hermitian(A))
    H ./= 1.2 * opnorm(H)
    B = randn(rng, ComplexF64, N, N)
    C = randn(rng, ComplexF64, N, N)
    Jα = Matrix(Hermitian(B))
    Jβ = Matrix(Hermitian(C))
    return H, Jα, Jβ
end

function _chebyshev_matrices(H, NC)
    N = size(H, 1)
    T = Vector{Matrix{ComplexF64}}(undef, NC)
    T[1] = Matrix{ComplexF64}(I, N, N)
    NC == 1 && return T
    T[2] = Matrix{ComplexF64}(H)
    for n = 3:NC
        T[n] = 2 .* H * T[n-1] .- T[n-2]
    end
    return T
end

function _kpm2d_dense_reference(H, Jα, Jβ, ψl, ψr, NC)
    NR = size(ψl, 2)
    T = _chebyshev_matrices(H, NC)
    μ = zeros(ComplexF64, NC, NC)
    for m = 1:NC, n = 1:NC, i = 1:NR
        μ[n, m] += dot(T[m] * ψl[:, i], Jβ * T[n] * Jα * ψr[:, i]) / NR
    end
    return μ
end

function _kpm3d_dense_reference(H, Jα, Jβ, Jγ, ψl, ψr, NC)
    NR = size(ψl, 2)
    T = _chebyshev_matrices(H, NC)
    μ = zeros(ComplexF64, NC, NC, NC)
    for n1 = 1:NC, n3 = 1:NC, n2 = 1:NC, i = 1:NR
        μ[n2, n3, n1] += dot(
            T[n3] * ψl[:, i],
            Jβ * T[n2] * Jγ * T[n1] * Jα * ψr[:, i],
        ) / NR
    end
    return μ
end

@testset "blocked GEMM vs independent dense reference" begin
    rng = Xoshiro(801)
    NH, NR = 36, 3
    H, Jα, Jβ = _blocking_model(rng, 6)
    ψl = KPM.random_phase_vectors(rng, NH, NR)
    ψr = KPM.random_phase_vectors(rng, NH, NR)
    for NC in (17, 24)
        ref = _kpm2d_dense_reference(H, Jα, Jβ, ψl, ψr, NC)
        got = KPM.kpm_2d(
            sparse(H),
            sparse(Jα),
            sparse(Jβ),
            NC,
            NR,
            NH;
            psi_in_l = ψl,
            psi_in_r = ψr,
            arr_size = 5,
            right_block = 3,
        )
        @test got ≈ ref rtol = 1e-12 atol = 1e-12
    end
end

@testset "blocking invariance" begin
    rng = Xoshiro(802)
    NH, NR, NC = 36, 3, 17
    H, Jα, Jβ = _blocking_model(rng, 6)
    ψ = KPM.random_phase_vectors(rng, NH, NR)
    baseline = KPM.kpm_2d(H, Jα, Jβ, NC, NR, NH; psi_in = ψ, arr_size = 3, right_block = 3)
    for K_left in (2, 3, 5, NC, NC + 7), K_right in (1, 3, 16, NC, NC + 7)
        got = KPM.kpm_2d(
            H,
            Jα,
            Jβ,
            NC,
            NR,
            NH;
            psi_in = ψ,
            arr_size = K_left,
            right_block = K_right,
        )
        @test got ≈ baseline rtol = 1e-12 atol = 1e-12
    end
end

@testset "blocking choices" begin
    NH, NR, NC = 40, 3, 50
    one_block = NH * NR * sizeof(ComplexF64)
    choice = KPM.kpm_2d_blocking(
        NH,
        NR,
        NC;
        workspace_bytes = 30 * one_block,
        right_block = 4,
    )
    # footprint = (K_right + 3) blocks + K_left * (block + K_right * 16 B):
    # base = 7 blocks = 13440 B, per_left = 1920 + 64 = 1984 B,
    # fld(57600 - 13440, 1984) = 22
    @test choice.arr_size == 22
    @test choice.right_block == 4
    @test choice.bytes == 7 * one_block + 22 * (one_block + 4 * sizeof(ComplexF64))
    @test choice.bytes <= 30 * one_block
    # Minimum at the default right_block = 16: (16 + 3) blocks plus two left
    # slots of one block and 16 result entries each.
    minimum = 21 * one_block + 2 * 16 * sizeof(ComplexF64)
    smallest = KPM.kpm_2d_blocking(NH, NR, NC; workspace_bytes = minimum)
    @test smallest.arr_size == 2
    @test smallest.bytes == minimum
    @test_throws ArgumentError KPM.kpm_2d_blocking(
        NH,
        NR,
        NC;
        workspace_bytes = minimum - 1,
    )
    explicit = KPM.kpm_2d_blocking(
        NH,
        NR,
        NC;
        workspace_bytes = 10 * one_block,
        arr_size = 27,
        right_block = 9,
    )
    @test explicit.arr_size == 27
    @test explicit.right_block == 9

    # The reported footprint is what the workspace allocates and what
    # verbose prints.
    for (K_left, K_right) in ((2, 1), (22, 4), (27, 9), (NC, 16))
        bytes = KPM.kpm_2d_blocking(NH, NR, NC; arr_size = K_left, right_block = K_right).bytes
        ws = KPM._kpm2d_workspace(NH, NR, K_left, K_right)
        @test sum(length, ws) * sizeof(ComplexF64) == bytes
    end
    H = spdiagm(0 => fill(0.5 + 0.0im, NH))
    ψ = KPM.random_phase_vectors(Xoshiro(808), NH, NR)
    log = mktemp() do path, io
        redirect_stdout(io) do
            KPM.kpm_2d(H, H, H, 6, NR, NH; psi_in = ψ, arr_size = 5, right_block = 4, verbose = 1)
        end
        flush(io)
        read(path, String)
    end
    bytes = KPM.kpm_2d_blocking(NH, NR, 6; arr_size = 5, right_block = 4).bytes
    @test occursin("kpm_2d blocking: arr_size=5, right_block=4, workspace=$bytes bytes", log)
end

@testset "kpm_2d! takes no workspace arrays; the internal workspace is reusable" begin
    rng = Xoshiro(809)
    NH, NR, NC = 36, 3, 11
    H, Jα, Jβ = _blocking_model(rng, 6)
    H2 = Matrix(Hermitian(randn(rng, ComplexF64, NH, NH)))
    H2 ./= 1.2 * opnorm(H2)
    ψl = KPM.random_phase_vectors(rng, NH, NR)
    ψr = KPM.random_phase_vectors(rng, NH, NR)
    ψl2 = KPM.random_phase_vectors(rng, NH, NR)
    μ = zeros(ComplexF64, NC, NC)
    # Each former keyword with a buffer the old method would have accepted at
    # this blocking; the call must fail on the keyword itself, not later.
    K_left, K_right = 4, 3
    legacy = (
        ψ0r = zeros(ComplexF64, NH, NR),
        Jψ0r = zeros(ComplexF64, NH, NR),
        JTnHJψr = zeros(ComplexF64, NH, NR, K_right),
        ψall_r = zeros(ComplexF64, NH, NR, 3),
        ψ0l = zeros(ComplexF64, NH, NR),
        ψall_l = zeros(ComplexF64, NH, NR, K_left),
        ψw = zeros(ComplexF64, NH, NR),
        μblock = zeros(ComplexF64, K_right, K_left),
    )
    for name in keys(legacy)
        kw = NamedTuple{(name,)}((legacy[name],))
        err = try
            KPM.kpm_2d!(H, Jα, Jβ, NC, NR, NH, μ, ψl, ψr;
                arr_size = K_left, right_block = K_right, kw...)
            nothing
        catch e
            e
        end
        @test err isa MethodError && err.f === Core.kwcall && haskey(err.args[1], name)
        @test occursin("unsupported keyword argument \"$name\"", sprint(showerror, err))
    end
    # NC = 1 and a wrong probe size throw before the output is touched.
    sentinel = complex(7.0, -7.0)
    fill!(μ, sentinel)
    @test_throws ArgumentError KPM.kpm_2d!(H, Jα, Jβ, 1, NR, NH, μ, ψl, ψr)
    @test_throws AssertionError KPM.kpm_2d!(H, Jα, Jβ, NC, NR, NH, μ, ψl[:, 1:2], ψr)
    @test all(==(sentinel), μ)

    # One workspace across calls that change H, both probes and the vertices:
    # nothing carries over. Left tiles 4+4+3, right tiles 3+3+3+2.
    ws = KPM._kpm2d_workspace(NH, NR, 4, 3)
    foreach(buffer -> fill!(buffer, NaN), ws)
    for (Hc, Ja, Jb, l, r) in
        ((H, Jα, Jβ, ψl, ψr), (H2, Jα, Jβ, ψl, ψr), (H2, Jβ, Jα, ψl2, ψl), (H, Jα, Jβ, ψl, ψr))
        fill!(μ, NaN)
        KPM._kpm_2d_blocked!(Hc, Ja, Jb, NC, NR, NH, μ, l, r, ws, false, :NONE, 0)
        @test μ ≈ _kpm2d_dense_reference(Hc, Ja, Jb, l, r, NC) rtol = 1e-12 atol = 1e-12
    end
end

@testset "parity and mn_sym semantics" begin
    rng = Xoshiro(803)
    NH, NR, NC = 36, 3, 17
    H, Jα, Jβ = _blocking_model(rng, 6)
    ψ = KPM.random_phase_vectors(rng, NH, NR)
    full = KPM.kpm_2d(H, Jα, Jβ, NC, NR, NH; psi_in = ψ, arr_size = 5, right_block = 3)
    odd = KPM.kpm_2d(
        H,
        Jα,
        Jβ,
        NC,
        NR,
        NH;
        psi_in = ψ,
        arr_size = 5,
        right_block = 3,
        moment_parity = :ODD,
    )
    even = KPM.kpm_2d(
        H,
        Jα,
        Jβ,
        NC,
        NR,
        NH;
        psi_in = ψ,
        arr_size = 5,
        right_block = 3,
        moment_parity = :EVEN,
    )
    odd_mask = [isodd(n + m) for n = 1:NC, m = 1:NC]
    @test odd ≈ full .* odd_mask rtol = 1e-12 atol = 1e-12
    @test even ≈ full .* .!odd_mask rtol = 1e-12 atol = 1e-12
    @test odd + even ≈ full rtol = 1e-12 atol = 1e-12

    sym_ref = copy(full)
    for m = 1:NC, n = (m+1):NC
        sym_ref[m, n] = real(sym_ref[m, n])
        sym_ref[n, m] = sym_ref[m, n]
    end
    sym = KPM.kpm_2d(
        H,
        Jα,
        Jβ,
        NC,
        NR,
        NH;
        psi_in = ψ,
        arr_size = 5,
        right_block = 3,
        mn_sym = true,
    )
    @test sym ≈ sym_ref rtol = 1e-12 atol = 1e-12
end

@testset "kpm_3d dense reference" begin
    rng = Xoshiro(804)
    NH, NR, NC = 12, 2, 6
    A = randn(rng, ComplexF64, NH, NH)
    H = Matrix(Hermitian(A))
    H ./= 1.2 * opnorm(H)
    Jα = Matrix(Hermitian(randn(rng, ComplexF64, NH, NH)))
    Jβ = Matrix(Hermitian(randn(rng, ComplexF64, NH, NH)))
    Jγ = Matrix(Hermitian(randn(rng, ComplexF64, NH, NH)))
    ψl = KPM.random_phase_vectors(rng, NH, NR)
    ψr = KPM.random_phase_vectors(rng, NH, NR)
    ref = _kpm3d_dense_reference(H, Jα, Jβ, Jγ, ψl, ψr, NC)
    got = KPM.kpm_3d(
        H,
        Jα,
        Jβ,
        Jγ,
        NC,
        NR,
        NH;
        psi_in_l = ψl,
        psi_in_r = ψr,
        arr_size = 3,
        right_block = 3,
    )
    @test got ≈ ref rtol = 1e-12 atol = 1e-12
end

# Counts column products with H, split by destination: the left chain writes
# the K_left-slot block; the right ring has 2 slots and the outer kpm_3d ring
# 3, so K_left must be neither.
struct _CountingH{M}
    A::M
    K_left::Int
    left::Base.RefValue{Int}
    other::Base.RefValue{Int}
end
_CountingH(A, K_left) = _CountingH(A, K_left, Ref(0), Ref(0))

function _count_product!(op::_CountingH, y)
    P = y isa SubArray ? parent(y) : y
    if ndims(P) == 3 && size(P, 3) == op.K_left
        op.left[] += size(y, 2)
    else
        op.other[] += size(y, 2)
    end
    return nothing
end

function LinearAlgebra.mul!(
    y::AbstractVecOrMat,
    op::_CountingH,
    x::AbstractVecOrMat,
    α::Number,
    β::Number,
)
    _count_product!(op, y)
    return mul!(y, op.A, x, α, β)
end

@testset "kpm_3d blockings vs dense reference, distinct probes" begin
    rng = Xoshiro(807)
    NH, NR, NC = 14, 3, 7
    H = Matrix(Hermitian(randn(rng, ComplexF64, NH, NH)))
    H ./= 1.2 * opnorm(H)
    Jα = randn(rng, ComplexF64, NH, NH)
    Jβ = randn(rng, ComplexF64, NH, NH)
    Jγ = randn(rng, ComplexF64, NH, NH)
    @test min(norm(Jα * Jβ - Jβ * Jα), norm(Jβ * Jγ - Jγ * Jβ), norm(Jα * Jγ - Jγ * Jα)) > 1
    ψl = KPM.random_phase_vectors(rng, NH, NR)
    ψr = KPM.random_phase_vectors(rng, NH, NR)
    # Set from the arr_size = 3 implementation on this fixture: worst 8.1e-15
    # absolute (|μ| ≈ 3.1) and 1.8e-14 relative (|μ| ≈ 0.12); |μ| ≥ 0.054.
    within(got, ref) = all(abs.(got .- ref) .<= 1e-13 .+ 1e-13 .* abs.(ref))
    ref = _kpm3d_dense_reference(H, Jα, Jβ, Jγ, ψl, ψr, NC)

    # Automatic blocking under explicit budgets just at and just below the
    # full left block.
    full = KPM.kpm_2d_blocking(NH, NR, NC; arr_size = NC).bytes
    @test KPM.kpm_2d_blocking(NH, NR, NC; workspace_bytes = full).arr_size == NC
    @test KPM.kpm_2d_blocking(NH, NR, NC; workspace_bytes = full - 1).arr_size == NC - 1
    # Plus left tiles 3+3+1 with right tiles 2+2+2+1, one left slot short of
    # NC, exactly NC, and more than NC.
    for kw in (
        (workspace_bytes = full,),
        (workspace_bytes = full - 1,),
        (arr_size = 3, right_block = 2),
        (arr_size = NC - 1, right_block = 4),
        (arr_size = NC, right_block = 3),
        (arr_size = NC + 3, right_block = 4),
    )
        got = KPM.kpm_3d(H, Jα, Jβ, Jγ, NC, NR, NH; psi_in_l = ψl, psi_in_r = ψr, kw...)
        @test within(got, ref)
    end

    # Explicit block sizes do not read the environment budget.
    withenv("KPM_WORKSPACE_BYTES" => "-1") do
        got = KPM.kpm_3d(
            H,
            Jα,
            Jβ,
            Jγ,
            NC,
            NR,
            NH;
            psi_in_l = ψl,
            psi_in_r = ψr,
            arr_size = 5,
            right_block = 2,
        )
        @test within(got, ref)
        @test_throws ArgumentError KPM.kpm_3d(
            H,
            Jα,
            Jβ,
            Jγ,
            NC,
            NR,
            NH;
            psi_in_l = ψl,
            psi_in_r = ψr,
        )
    end

    # kpm_3d! overwrites its output.
    μ = randn(rng, ComplexF64, NC, NC, NC)
    KPM.kpm_3d!(H, Jα, Jβ, Jγ, NC, NR, NH, μ, ψl, ψr; workspace_bytes = full)
    @test within(μ, ref)

    # An undersized output is rejected before anything is written.
    sentinel = complex(7.0, -7.0)
    for dims in ((NC - 1, NC, NC), (NC, NC, NC - 1))
        short = fill(sentinel, dims)
        @test_throws ArgumentError KPM.kpm_3d!(H, Jα, Jβ, Jγ, NC, NR, NH, short, ψl, ψr)
        @test all(==(sentinel), short)
    end

    # No state survives between calls that share the caller's workspaces:
    # change the left probe, then H.
    ws = (
        ψ0r = zeros(ComplexF64, NH, NR),
        ψall_r = zeros(ComplexF64, NH, NR, 3),
        ψ0l = zeros(ComplexF64, NH, NR),
    )
    ψl2 = KPM.random_phase_vectors(rng, NH, NR)
    H2 = Matrix(Hermitian(randn(rng, ComplexF64, NH, NH)))
    H2 ./= 1.2 * opnorm(H2)
    for (Hc, ψlc) in ((H, ψl), (H, ψl2), (H2, ψl2))
        KPM.kpm_3d!(Hc, Jα, Jβ, Jγ, NC, NR, NH, μ, ψlc, ψr; workspace_bytes = full, ws...)
        @test within(μ, _kpm3d_dense_reference(Hc, Jα, Jβ, Jγ, ψlc, ψr, NC))
    end

    # The left block is built once when it holds all NC states. Regenerated
    # with K_left = NC - 1, each p costs NC left products: the starter, NC - 3
    # recurrence steps in the first tile and 2 wrap steps. CPU only: the
    # counting wrapper has no device method.
    if !KPM.whichcore()
        for (K_left, left_products) in ((NC, NC - 1), (NC + 2, NC - 1), (NC - 1, NC^2))
            op = _CountingH(H, K_left)
            kw = (psi_in_l = ψl, psi_in_r = ψr, arr_size = K_left, right_block = 4)
            got = KPM.kpm_3d(op, Jα, Jβ, Jγ, NC, NR, NH; kw...)
            @test got == KPM.kpm_3d(H, Jα, Jβ, Jγ, NC, NR, NH; kw...)
            @test op.left[] == left_products * NR
        end
    end

    ref2 = _kpm3d_dense_reference(H, Jα, Jβ, Jγ, ψl, ψr, 2)
    got2 = KPM.kpm_3d(
        H,
        Jα,
        Jβ,
        Jγ,
        2,
        NR,
        NH;
        psi_in_l = ψl,
        psi_in_r = ψr,
        workspace_bytes = 1 << 20,
    )
    @test within(got2, ref2)
end

# Matrix-free operators: block products on any AbstractMatrix, column products
# on any AbstractVector. This is the documented requirement.
struct _BlockOp{M}
    A::M
end
LinearAlgebra.mul!(Y::AbstractMatrix, op::_BlockOp, X::AbstractMatrix) = mul!(Y, op.A, X)
LinearAlgebra.mul!(y::AbstractVector, op::_BlockOp, x::AbstractVector, α::Number, β::Number) =
    mul!(y, op.A, x, α, β)

# Operators whose block product needs a plain Matrix input: H accepts any
# output, the vertex only Matrix × Matrix. Both are outside the requirement.
struct _MatrixInputH{M}
    A::M
end
LinearAlgebra.mul!(Y::AbstractMatrix, op::_MatrixInputH, X::Matrix) = mul!(Y, op.A, X)
LinearAlgebra.mul!(
    y::AbstractVector,
    op::_MatrixInputH,
    x::AbstractVector,
    α::Number,
    β::Number,
) = mul!(y, op.A, x, α, β)
struct _MatrixOnlyJ{M}
    A::M
end
LinearAlgebra.mul!(Y::Matrix, op::_MatrixOnlyJ, X::Matrix) = mul!(Y, op.A, X)

@testset "matrix-free operators" begin
    rng = Xoshiro(810)
    NH, NR, NC = 14, 3, 7
    H = Matrix(Hermitian(randn(rng, ComplexF64, NH, NH)))
    H ./= 1.2 * opnorm(H)
    Jα, Jβ, Jγ = (randn(rng, ComplexF64, NH, NH) for _ = 1:3)
    ψl = KPM.random_phase_vectors(rng, NH, NR)
    ψr = KPM.random_phase_vectors(rng, NH, NR)
    kw = (psi_in_l = ψl, psi_in_r = ψr, arr_size = 3, right_block = 2)

    dense2 = KPM.kpm_2d(H, Jα, Jβ, NC, NR, NH; kw...)
    @test KPM.kpm_2d(_BlockOp(H), _BlockOp(Jα), _BlockOp(Jβ), NC, NR, NH; kw...) == dense2
    dense3 = KPM.kpm_3d(H, Jα, Jβ, Jγ, NC, NR, NH; kw...)
    got3 = KPM.kpm_3d(_BlockOp(H), _BlockOp(Jα), _BlockOp(Jβ), _BlockOp(Jγ), NC, NR, NH; kw...)
    @test got3 == dense3

    # The left starter of kpm_2d multiplies H into a workspace view, and the
    # right starter applies Jα (Jγ in kpm_3d) to a workspace view.
    @test_throws MethodError KPM.kpm_2d(_MatrixInputH(H), Jα, Jβ, NC, NR, NH; kw...)
    @test_throws MethodError KPM.kpm_2d(H, _MatrixOnlyJ(Jα), Jβ, NC, NR, NH; kw...)
    @test_throws MethodError KPM.kpm_3d(H, Jα, Jβ, _MatrixOnlyJ(Jγ), NC, NR, NH; kw...)
end

@testset "kpm_1d and current dense references" begin
    rng = Xoshiro(805)
    NH, NR, NC = 20, 3, 24
    A = randn(rng, ComplexF64, NH, NH)
    H = Matrix(Hermitian(A))
    H ./= 1.2 * opnorm(H)
    J = randn(rng, ComplexF64, NH, NH)
    ψ = KPM.random_phase_vectors(rng, NH, NR)
    ψl = KPM.random_phase_vectors(rng, NH, NR)
    ψr = KPM.random_phase_vectors(rng, NH, NR)
    T = _chebyshev_matrices(H, NC)

    ref_equal = [dot(ψ[:, i], T[n] * ψ[:, i]) for i = 1:NR, n = 1:NC]
    got_equal = KPM.kpm_1d(H, NC, NR, NH; psi_in = ψ, avg_output = false)
    @test got_equal ≈ ref_equal rtol = 1e-12 atol = 1e-12

    ref_lr = [dot(ψl[:, i], T[n] * ψr[:, i]) for i = 1:NR, n = 1:NC]
    got_lr = KPM.kpm_1d(
        H,
        NC,
        NR,
        NH;
        psi_in_l = ψl,
        psi_in_r = ψr,
        avg_output = false,
    )
    @test got_lr ≈ ref_lr rtol = 1e-12 atol = 1e-12

    @test norm(J - J') > 1
    ref_current = [dot(ψ[:, i], J * (T[n] * ψ[:, i])) for i = 1:NR, n = 1:NC]
    got_current = KPM.kpm_1d_current(H, J, NC, NR, NH; psi_in = ψ, avg_output = false)
    @test got_current ≈ ref_current rtol = 1e-12 atol = 1e-12
end

_allocated_kpm2d!(H, J, μ, ψ, ws, NC, NR, NH) =
    @allocated KPM._kpm_2d_blocked!(H, J, J, NC, NR, NH, μ, ψ, ψ, ws, false, :NONE, 0)

# CPU-only: on the GPU device @allocated also counts host staging buffers.
KPM.whichcore() || @testset "reused-workspace allocation guard" begin
    # With K_left = 2 and K_right = 1 the number of block pairs is NC²/2, so
    # any per-block (or per-step) allocation shows up as growth in the
    # allocation count between NC = 32 and NC = 64; the per-call overhead
    # (view arrays) is NC-independent up to the μ-view maps.
    NH, NR = 4096, 2
    H = spdiagm(-1 => fill(0.1, NH - 1), 0 => fill(0.2, NH), 1 => fill(0.1, NH - 1))
    J = spdiagm(0 => ones(NH))
    ψ = KPM.random_phase_vectors(Xoshiro(806), NH, NR)
    ws = KPM._kpm2d_workspace(NH, NR, 2, 1)
    alloc = Dict{Int,Int}()
    for NC in (32, 64)
        μ = zeros(ComplexF64, NC, NC)
        _allocated_kpm2d!(H, J, μ, ψ, ws, NC, NR, NH)
        alloc[NC] = _allocated_kpm2d!(H, J, μ, ψ, ws, NC, NR, NH)
    end
    @test alloc[64] < 1_000_000
    # 512 vs 2048 block pairs: a 100-byte per-pair leak would add ~150 KB.
    # SparseArrays on Julia 1.10 allocates ~64 B inside every 5-arg sparse
    # mul! (64 B × 3072 extra recurrence steps = 196608 B here); the
    # per-block guard is only meaningful where the stdlib kernel is
    # allocation-free (Julia ≥ 1.11).
    VERSION >= v"1.11" && @test alloc[64] - alloc[32] < 65_536
end
