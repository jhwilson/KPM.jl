using Test
using LinearAlgebra
using SparseArrays
using Random
using KPM

# The coefficient-accumulating matrix-function action
# out[:, :, k] = Σ_n C[n, k] T_{n-1}(Hn) V. Checks are exact: direct
# three-term recurrence at 1e-12, ED spectral sums at 1e-8. Coefficients are
# used verbatim (no hn, no kernel), so references carry no extra factors.

function _prescaled_hermitian_action(rng, NH; margin = 0.95)
    A = randn(rng, ComplexF64, NH, NH)
    Hd = Matrix((A + A') / 2)
    a = maximum(abs, eigvals(Hermitian(Hd))) / margin
    Hd ./= a
    return Hd, sparse(Hd)
end

# Reference: dense column-by-column three-term recurrence.
function _action_reference(Hd, V, C)
    NH, NR = size(V)
    NC, K = size(C)
    out = zeros(ComplexF64, NH, NR, K)
    for j = 1:NR
        α_prev = ComplexF64.(V[:, j])
        α_curr = Hd * α_prev
        for k = 1:K
            out[:, j, k] .+= C[1, k] .* α_prev
            NC >= 2 && (out[:, j, k] .+= C[2, k] .* α_curr)
        end
        for n = 3:NC
            α_prev, α_curr = α_curr, 2 .* (Hd * α_curr) .- α_prev
            for k = 1:K
                out[:, j, k] .+= C[n, k] .* α_curr
            end
        end
    end
    return out
end

@testset "linear combination vs direct recurrence and ED" begin
    rng = Xoshiro(151)
    NH, NC, NR, K = 48, 16, 2, 3
    Hd, Hs = _prescaled_hermitian_action(rng, NH)
    V = randn(rng, ComplexF64, NH, NR)
    C = randn(rng, ComplexF64, NC, K)

    ref = _action_reference(Hd, V, C)
    dense_action = KPM.chebyshev_action(Hd, V, C)
    @test dense_action ≈ ref atol = 1e-12
    @test KPM.chebyshev_action(Hs, V, C) ≈ ref atol = 1e-12

    # ED: Σ_n C[n,k] T_{n-1}(λ) in the eigenbasis
    λ, U = eigen(Hermitian(Hd))
    θ = acos.(clamp.(λ, -1, 1))
    for k = 1:K
        f = [sum(C[n+1, k] * cos(n * θi) for n = 0:(NC-1)) for θi in θ]
        @test dense_action[:, :, k] ≈ U * (f .* (U' * V)) atol = 1e-8
    end
end

@testset "eltype promotion: real coefficients and real probes" begin
    rng = Xoshiro(157)
    NH, NC, NR = 40, 12, 2
    Hd, Hs = _prescaled_hermitian_action(rng, NH)
    Vc = randn(rng, ComplexF64, NH, NR)
    Vr = randn(rng, NH, NR)
    Cr = randn(rng, NC)
    Cc = randn(rng, ComplexF64, NC)

    # real C × complex V and complex C × real V both give complex output
    @test KPM.chebyshev_action(Hs, Vc, Cr) ≈
          _action_reference(Hd, Vc, reshape(complex.(Cr), :, 1))[:, :, 1] atol = 1e-12
    @test KPM.chebyshev_action(Hs, Vr, Cc) ≈
          _action_reference(Hd, complex.(Vr), reshape(Cc, :, 1))[:, :, 1] atol = 1e-12

    # real-symmetric sparse H with the same contract
    Hr = real.(Hd)
    a = maximum(abs, eigvals(Symmetric(Hr))) / 0.95
    Hr ./= a
    @test KPM.chebyshev_action(sparse(Hr), Vr, Cc) ≈
          _action_reference(complex.(Hr), complex.(Vr), reshape(Cc, :, 1))[:, :, 1] atol =
        1e-12
end

@testset "vector / K=1 / allocating / preallocated-slots equivalence" begin
    rng = Xoshiro(163)
    NH, NC, NR, K = 32, 10, 3, 2
    Hd, Hs = _prescaled_hermitian_action(rng, NH)
    V = randn(rng, ComplexF64, NH, NR)
    C = randn(rng, ComplexF64, NC, K)

    full = KPM.chebyshev_action(Hs, V, C)
    # vector-C method == first coefficient column
    @test KPM.chebyshev_action(Hs, V, C[:, 1]) ≈ full[:, :, 1] atol = 1e-14
    # vector-V methods drop the probe axis
    @test KPM.chebyshev_action(Hs, V[:, 1], C) ≈ full[:, 1, :] atol = 1e-14
    @test KPM.chebyshev_action(Hs, V[:, 1], C[:, 1]) ≈ full[:, 1, 1] atol = 1e-14

    # in-place matrix form and preallocated slots reproduce the allocating call
    out = zeros(ComplexF64, NH, NR, K)
    slots = (zeros(ComplexF64, NH, NR), zeros(ComplexF64, NH, NR))
    KPM.chebyshev_action!(out, Hs, V, C; slots = slots)
    @test out ≈ full atol = 1e-14
    out2 = zeros(ComplexF64, NH, NR)
    KPM.chebyshev_action!(out2, Hs, V, C[:, 2])
    @test out2 ≈ full[:, :, 2] atol = 1e-14

    # SubArray probes are materialized, not mutated
    Vbig = randn(rng, ComplexF64, NH, NR + 2)
    Vview = view(Vbig, :, 2:(NR+1))
    Vcopy = copy(Vview)
    @test KPM.chebyshev_action(Hs, Vview, C) ≈ KPM.chebyshev_action(Hs, Vcopy, C) atol =
        1e-14
    @test Vview == Vcopy
end

@testset "seed dispatch: host blocks widen, wrappers materialize" begin
    rng = Xoshiro(191)
    NH, NR = 16, 3
    slot = fill(1.0 + 1.0im, NH, NR)

    # complex host block: verbatim copy
    Vc = randn(rng, ComplexF64, NH, NR)
    KPM._seed_slot!(slot, nothing, Vc)
    @test slot == Vc
    # real block widens to the complex slot eltype
    Vr = randn(rng, NH, NR)
    KPM._seed_slot!(slot, nothing, Vr)
    @test slot == complex.(Vr)
    # SubArray and wrapper (Adjoint) probes materialize without mutation
    Vbig = randn(rng, ComplexF64, NH, NR + 2)
    Vview = view(Vbig, :, 2:(NR+1))
    Vsnap = copy(Vview)
    KPM._seed_slot!(slot, nothing, Vview)
    @test slot == Vsnap && Vview == Vsnap
    Vadj = randn(rng, ComplexF64, NR, NH)'
    KPM._seed_slot!(slot, nothing, Vadj)
    @test slot == Matrix(Vadj)
end

@testset "zero padding is exact" begin
    rng = Xoshiro(167)
    NH, NC, NR, K = 32, 9, 2, 2
    Hd, Hs = _prescaled_hermitian_action(rng, NH)
    V = randn(rng, ComplexF64, NH, NR)
    C = randn(rng, ComplexF64, NC, K)
    Cpad = vcat(C, zeros(ComplexF64, 8, K))
    @test KPM.chebyshev_action(Hs, V, Cpad) ≈ KPM.chebyshev_action(Hs, V, C) atol = 1e-14
end

@testset "accumulator branch coverage across K" begin
    rng = Xoshiro(173)
    NH, NC, NR = 24, 8, 2
    Hd, Hs = _prescaled_hermitian_action(rng, NH)
    V = randn(rng, ComplexF64, NH, NR)
    # K = 1 and K > Threads.nthreads() exercise the finer_mt_ and mt_ paths
    for K in (1, Threads.nthreads() + 1)
        C = randn(rng, ComplexF64, NC, K)
        @test KPM.chebyshev_action(Hs, V, C) ≈ _action_reference(Hd, V, C) atol = 1e-12
    end
end

@testset "stability guard" begin
    rng = Xoshiro(179)
    NH, NR = 32, 2
    Hd, Hs = _prescaled_hermitian_action(rng, NH)
    V = randn(rng, ComplexF64, NH, NR)
    C = randn(rng, ComplexF64, 64, 1)

    # spectrum outside (-1, 1): the recurrence grows and must be rejected
    err = try
        KPM.chebyshev_action(1.2 .* Hs, V, C)
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("Chebyshev recurrence is unstable", sprint(showerror, err))
    # check_every=0 disables the guard (result is garbage but the call runs)
    @test KPM.chebyshev_action(1.2 .* Hs, V, C; check_every = 0) isa Array

    # the guard is relative to seed norms: large unnormalized probes are fine
    Vbig = 100 .* V
    @test KPM.chebyshev_action(Hs, Vbig, C) ≈ 100 .* KPM.chebyshev_action(Hs, V, C) atol =
        1e-9

    # scale invariance: the same relative growth must be rejected at every
    # seed amplitude (the eps-floored version passed 1e-12 seeds)
    Hn1 = sparse(reshape([1.1], 1, 1))   # T_15(1.1) ≈ 388: unstable
    C15 = zeros(16)
    C15[16] = 1.0
    for amp in (1.0, 1e-8, 1e-12)
        @test_throws ErrorException KPM.chebyshev_action(
            Hn1,
            reshape([amp + 0im], 1, 1),
            reshape(C15, :, 1),
        )
    end
    # an exactly zero seed column stays exactly zero and must pass
    @test KPM.chebyshev_action(Hn1, reshape([0.0 + 0im], 1, 1), reshape(C15, :, 1)) ==
          zeros(ComplexF64, 1, 1, 1)
end

@testset "argument validation" begin
    rng = Xoshiro(181)
    NH, NC, NR, K = 24, 8, 2, 2
    Hd, Hs = _prescaled_hermitian_action(rng, NH)
    V = randn(rng, ComplexF64, NH, NR)
    C = randn(rng, ComplexF64, NC, K)

    # wrong probe row count
    @test_throws ArgumentError KPM.chebyshev_action(
        Hs,
        randn(rng, ComplexF64, NH + 1, NR),
        C,
    )
    # output shape mismatches
    @test_throws ArgumentError KPM.chebyshev_action!(
        zeros(ComplexF64, NH, NR, K + 1),
        Hs,
        V,
        C,
    )
    @test_throws ArgumentError KPM.chebyshev_action!(
        zeros(ComplexF64, NH, NR + 1, K),
        Hs,
        V,
        C,
    )
    # empty coefficient table
    @test_throws ArgumentError KPM.chebyshev_action(Hs, V, zeros(ComplexF64, 0, K))
    # negative guard cadence
    @test_throws ArgumentError KPM.chebyshev_action(Hs, V, C; check_every = -1)
    # empty probe block / empty coefficient columns
    @test_throws ArgumentError KPM.chebyshev_action(Hs, zeros(ComplexF64, NH, 0), C)
    @test_throws ArgumentError KPM.chebyshev_action(Hs, V, zeros(ComplexF64, NC, 0))
    # aliased out/V
    Vc = randn(rng, ComplexF64, NH, NR)
    @test_throws ArgumentError KPM.chebyshev_action!(
        reshape(Vc, NH, NR, 1),
        Hs,
        Vc,
        C[:, 1:1],
    )
    # aliased out/Hn and slots/Hn (a dense Hn can share memory with out)
    Hdense = Matrix(Hd)
    @test_throws ArgumentError KPM.chebyshev_action!(
        reshape(Hdense, NH, NH, 1),
        Hdense,
        randn(rng, ComplexF64, NH, NH),
        C[:, 1:1],
    )
    @test_throws ArgumentError KPM.chebyshev_action!(
        zeros(ComplexF64, NH, NH, 1),
        Hdense,
        V[:, 1] * ones(1, NH),
        C[:, 1:1];
        slots = (Hdense, zeros(ComplexF64, NH, NH)),
    )
    # aliased or malformed slots
    w = zeros(ComplexF64, NH, NR)
    @test_throws ArgumentError KPM.chebyshev_action!(
        zeros(ComplexF64, NH, NR, 1),
        Hs,
        V,
        C[:, 1:1];
        slots = (w, w),
    )
    @test_throws ArgumentError KPM.chebyshev_action!(
        zeros(ComplexF64, NH, NR, 1),
        Hs,
        V,
        C[:, 1:1];
        slots = (w, zeros(ComplexF64, NH + 1, NR)),
    )
end

_action_allocations(out, H, V, C, slots) =
    @allocations KPM.chebyshev_action!(out, H, V, C; slots = slots, check_every = 0)

_recurrence_allocations(H, slots) =
    @allocations KPM.chebyshev_iter_single(H, slots[1], slots[2])

function _empty_threads_allocations()
    loop() = Threads.@threads for i = 1:Threads.nthreads()
    end
    loop()
    return @allocations loop()
end

# CPU-only: on the GPU device @allocations also counts host staging buffers.
KPM.whichcore() || @testset "per-step allocations stay at the threading floor" begin
    # Doubling NC at fixed NH, NR, K with supplied slots isolates per-step
    # allocations. Beyond the recurrence step itself (whose count depends on
    # the thread count and, on Julia 1.10, on SparseArrays allocating inside
    # every 5-arg mul!) the accumulation may cost one @threads call. NH·NR is
    # above the serial cutoff; K ≤ nthreads takes the split accumulation path.
    NH, NR = 4096, 8
    H = spdiagm(-1 => fill(0.4 + 0im, NH - 1), 1 => fill(0.4 + 0im, NH - 1))
    V = KPM.random_phase_vectors(Xoshiro(17), NH, NR)
    slots = (zeros(ComplexF64, NH, NR), zeros(ComplexF64, NH, NR))
    _recurrence_allocations(H, slots)
    bound = _recurrence_allocations(H, slots) + _empty_threads_allocations() + 8
    for K in unique((1, min(2, Threads.nthreads())))
        out = zeros(ComplexF64, NH, NR, K)
        allocs = Dict{Int,Int}()
        for NC in (64, 128)
            C = fill(1 / NC, NC, K)
            _action_allocations(out, H, V, C, slots)
            allocs[NC] = _action_allocations(out, H, V, C, slots)
        end
        @test (allocs[128] - allocs[64]) / 64 <= bound
    end
end

_accumulate_allocations(Y, ys, x, c) =
    @allocations KPM.broadcast_assign!(Y, ys, x, c, length(c))

# Exercised only on multi-threaded runs (CI is single-threaded): with fewer
# probe columns than threads the accumulation splits each slot into linear
# pieces, which must allocate no more than one empty @threads call.
KPM.whichcore() ||
    Threads.nthreads() == 1 ||
    @testset "linear-split accumulation stays at the threading floor" begin
        NH = 4097
        x = randn(Xoshiro(29), ComplexF64, NH, 1)
        Y = zeros(ComplexF64, NH, 1, 2)
        ys = [view(Y, :, :, j) for j = 1:2]
        c = [0.3 + 0.1im, -0.2 + 0.4im]
        _accumulate_allocations(Y, ys, x, c)
        @test _accumulate_allocations(Y, ys, x, c) <= _empty_threads_allocations()
    end
