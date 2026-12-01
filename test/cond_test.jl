using Test
using LinearAlgebra
using SparseArrays
using Random
using KPM

# Consistency checks for the conductivity helpers. `dc_cond0` and
# `dc_cond_single(..., Ef=0)` evaluate the same Eq.-25 sum through independent
# code paths (mod-4 index slicing vs closed-form Tn(0) weights), so they must
# agree for arbitrary, non-symmetric moment matrices — the old dc_cond0
# subtracted `onethree` twice, which only cancels for symmetric μ.

@testset "dc_cond0 == dc_cond_single at Ef = 0" begin
    rng = Xoshiro(5)
    NC = 32
    a = 2.3
    mu = randn(rng, ComplexF64, NC, NC)   # generic: μ_nm ≠ μ_mn
    v0 = KPM.dc_cond0(mu, a; NC = NC)
    v1 = KPM.dc_cond_single(mu, a, 0.0; NC = NC)
    @test v0 ≈ v1 atol = 1e-12
end

@testset "Γnmμnmαβ factorized contraction vs direct sum" begin
    rng = Xoshiro(6)
    NC = 24
    mu = randn(rng, ComplexF64, NC, NC)
    for ε in (-0.83, 0.0, 0.37)
        direct = sum(KPM.Γnm.(0:(NC-1), (0:(NC-1))', ε) .* mu)
        @test KPM.Γnmμnmαβ(mu, ε, NC) ≈ direct rtol = 1e-11
    end
end

@testset "d_dc_cond: zero (not garbage) outside the band" begin
    rng = Xoshiro(8)
    NC = 16
    a = 1.7
    mu = randn(rng, ComplexF64, NC, NC)
    dσ = KPM.d_dc_cond(mu, a, [0.3, 2.5 * a])
    @test isfinite(dσ[1])
    @test dσ[2] == 0.0
end

@testset "d_dc_cond(dE_order=1) vs central finite differences" begin
    # The dE_order = 1 path differentiates the same reconstruction through
    # ForwardDiff, so it must reproduce a finite-difference derivative of the
    # dE_order = 0 curve.
    #
    # Step size: the fourth-order central stencil
    #   f'(E) ≈ [f(E-2h) - 8f(E-h) + 8f(E+h) - f(E+2h)] / (12h)
    # has truncation error h⁴ f⁽⁵⁾/30. Measured relative deviation from the
    # analytic derivative at this μ, NC = 16, a = 1.7:
    #   h/a = 1e-2 → 1.1e-5,  3e-3 → 8.8e-8,  1e-3 → 1.1e-9   (h⁴ scaling).
    # Roundoff is eps·|f|/(h|f'|) ≈ 1e-14 at h = 1e-3·a, so the total error at
    # that step is ~1e-9 — two orders below the 1e-7 tolerance asserted here.
    rng = Xoshiro(8)
    NC = 16
    a = 1.7
    b = 0.35
    mu = randn(rng, ComplexF64, NC, NC)
    f0(E) = KPM.d_dc_cond(mu, a, [E]; b = b, NC = NC)[1]
    h = 1e-3 * a
    for E in (b - 0.5a, b + 0.3a, b + 0.72a)
        d1 = KPM.d_dc_cond(mu, a, [E]; b = b, NC = NC, dE_order = 1)[1]
        fd = (f0(E - 2h) - 8 * f0(E - h) + 8 * f0(E + h) - f0(E + 2h)) / (12h)
        @test d1 ≈ fd rtol = 1e-7
    end

    # scalar-energy method delegates to the array one
    @test KPM.d_dc_cond(mu, a, b + 0.3a; b = b, NC = NC, dE_order = 1) ==
          KPM.d_dc_cond(mu, a, [b + 0.3a]; b = b, NC = NC, dE_order = 1)
end

@testset "d_dc_cond second derivative matches a finite-difference stencil" begin
    rng = Xoshiro(8)
    NC = 16
    a = 1.7
    b = 0.35
    mu = randn(rng, ComplexF64, NC, NC)
    E = b
    f0(E) = KPM.d_dc_cond(mu, a, [E]; b = b, NC = NC)[1]
    # This step balances the stencil's O(h⁴) truncation and roundoff.
    h = 1e-3 * a
    # Use explicit multiplication because Julia parses `16f0` as a Float32 literal.
    stencil = (
        -f0(E + 2h) + 16 * f0(E + h) - 30 * f0(E) + 16 * f0(E - h) -
        f0(E - 2h)
    ) / (12h^2)
    d2 = KPM.d_dc_cond(mu, a, [E]; b = b, NC = NC, dE_order = 2)[1]
    @test d2 ≈ stencil rtol = 1e-7
end

@testset "d_dc_cond NC truncation == pre-sliced moments" begin
    # NC = n must use μ[1:n, 1:n] with the kernel taken at order n.
    rng = Xoshiro(37)
    NC_full = 24
    n = 10
    a = 1.7
    b = 0.35
    mu = randn(rng, ComplexF64, NC_full, NC_full)
    E = b .+ a .* [-0.55, 0.1, 0.7]
    for dE_order in (0, 1)
        dσ_n = KPM.d_dc_cond(mu, a, E; b = b, NC = n, dE_order = dE_order)
        dσ_ref = KPM.d_dc_cond(mu[1:n, 1:n], a, E; b = b, dE_order = dE_order)
        @test dσ_n ≈ dσ_ref rtol = 1e-12
        dσ_full = KPM.d_dc_cond(mu, a, E; b = b, dE_order = dE_order)
        @test !isapprox(dσ_n, dσ_full; rtol = 1e-3)
    end

    m = KPM.ConductivityMoments(mu, a, b, 1, 1)
    m_ref = KPM.ConductivityMoments(mu[1:n, 1:n], a, b, 1, 1)
    @test KPM.d_dc_cond(m, E; NC = n) ≈ KPM.d_dc_cond(m_ref, E) rtol = 1e-12
    @test KPM.d_dc_cond(m, E[2]; NC = n, dE_order = 1) ≈
          KPM.d_dc_cond(m_ref, E[2]; dE_order = 1) rtol = 1e-12

    # integer b, a and energies are accepted and give the Float64 result
    @test KPM.d_dc_cond(mu, 2, [0, 1]; b = 0) ≈
          KPM.d_dc_cond(mu, 2.0, [0.0, 1.0]; b = 0.0) rtol = 1e-12
end

@testset "kubo_bastin_cond warns when NC exceeds the moments" begin
    rng = Xoshiro(41)
    NC = 12
    mu = randn(rng, ComplexF64, NC, NC)
    kw = (; NH = 4, area = 1.0)
    σ = @test_logs (:warn, r"NC=20 exceeds the number of moments") KPM.kubo_bastin_cond(
        mu,
        1.5,
        0.2;
        NC = 20,
        quad_N = 8NC,
        kw...,
    )
    @test σ ≈ KPM.kubo_bastin_cond(mu, 1.5, 0.2; kw...) rtol = 1e-12
end

@testset "kpm_2d moment_parity selects the documented index parity" begin
    # `moment_parity=:ODD` keeps μnm with mod(n+m, 2) == 1 (0-based n, m) and
    # zeroes the rest; `:EVEN` keeps the complement. The kept entries must be
    # bit-identical to the :NONE calculation — the parity option only skips
    # work, it must not change any number.
    rng = Xoshiro(31)
    D = 10
    NC = 8
    A = randn(rng, ComplexF64, D, D)
    Hd = (A + A') / 2
    Hd ./= (2 * maximum(abs, eigvals(Hermitian(Hd))))
    H = sparse(Hd)
    Jα = sparse(randn(rng, ComplexF64, D, D))
    Jβ = sparse(randn(rng, ComplexF64, D, D))
    psi = Matrix{ComplexF64}(I, D, D)          # exact trace

    mu_none = KPM.kpm_2d(H, Jα, Jβ, NC, D, D; psi_in = psi, moment_parity = :NONE)
    mu_odd = KPM.kpm_2d(H, Jα, Jβ, NC, D, D; psi_in = psi, moment_parity = :ODD)
    mu_even = KPM.kpm_2d(H, Jα, Jβ, NC, D, D; psi_in = psi, moment_parity = :EVEN)

    mask_odd = [mod((n - 1) + (m - 1), 2) == 1 for n = 1:NC, m = 1:NC]
    # rtol contract (not bit-exact): device reductions may reorder the sums
    @test mu_odd ≈ mu_none .* mask_odd rtol = 1e-12
    @test mu_even ≈ mu_none .* .!mask_odd rtol = 1e-12
    @test mu_odd .+ mu_even ≈ mu_none rtol = 1e-12
    @test all(iszero, mu_odd[.!mask_odd])
    @test all(iszero, mu_even[mask_odd])
    @test count(!iszero, mu_odd) == NC^2 ÷ 2

    @test_throws ArgumentError KPM.kpm_2d(
        H,
        Jα,
        Jβ,
        NC,
        D,
        D;
        psi_in = psi,
        moment_parity = :SOMETHING,
    )
end

@testset "kernel application: no-mutate variants match" begin
    NC = 15
    mu2 = ones(NC, NC)
    t_mut = KPM.mu2D_apply_kernel_and_h(copy(mu2), NC, KPM.JacksonKernel)
    t_nomut = KPM.mu2D_apply_kernel_and_h_no_mutate(mu2, NC, KPM.JacksonKernel)
    @test t_mut ≈ t_nomut
    @test all(mu2 .== 1)  # input untouched
end

@testset "d_dc_cond input types and rectangular moments" begin
    # one moment: dσ/dE = 2x / (a² (1 - x²)²) with x = (E - b)/a
    exact(a, b, E) = (x = (E - b) / a; 2x / (a^2 * (1 - x^2)^2))
    μ1 = ones(ComplexF64, 1, 1)
    @test KPM.d_dc_cond(μ1, UInt(2), UInt[0]; b = UInt(1)) ≈ [exact(2.0, 1.0, 0.0)]
    @test KPM.d_dc_cond(μ1, Int8(16), Int8[8]) ≈ [exact(16.0, 0.0, 8.0)]

    μ = [ComplexF64(1 / (n + 2m)) for n = 1:6, m = 1:6]
    ref = KPM.d_dc_cond(μ[1:2, 1:2], 2.0, [0.3])
    @test KPM.d_dc_cond(μ, 2.0, [0.3]; NC = big(2)) == ref
    @test KPM.d_dc_cond(μ, 2.0, [0.3]; NC = UInt(2)) == ref
    # the smaller dimension bounds the order for rectangular input
    @test KPM.d_dc_cond(μ[1:4, 1:2], 2.0, [0.3]) == ref
    @test KPM.d_dc_cond(μ[1:2, 1:4], 2.0, [0.3]) == ref
    @test (@test_logs (:warn,) KPM.d_dc_cond(μ[1:4, 1:2], 2.0, [0.3]; NC = 3)) == ref
end

@testset "NC beyond the stored table is clamped with a warning; NC ≤ 0 throws" begin
    N = 10
    mu = randn(Xoshiro(43), ComplexF64, N, N)
    a, b = 1.5, 0.1
    m = KPM.ConductivityMoments(mu, a, b, 4, 1)
    ncwarn(name, req, used) =
        Regex("$name: NC=$req exceeds the number of moments; decreased to $used\\.")
    calls = (
        ("dc_cond0", kw -> KPM.dc_cond0(mu, a; kw...)),
        ("dc_cond0", kw -> KPM.dc_cond0(m; kw...)),
        ("dc_cond_single", kw -> KPM.dc_cond_single(mu, a, 0.3; b, kw...)),
        ("dc_cond_single", kw -> KPM.dc_cond_single(m, 0.3; kw...)),
    )
    for (name, f) in calls
        clamped = @test_logs (:warn, ncwarn(name, N + 3, N)) f((; NC = N + 3))
        @test clamped == f((;))
        @test_logs f((; NC = N - 2))
        @test_throws ArgumentError f((; NC = 0))
        @test_throws ArgumentError f((; NC = -1))
    end

    # rectangular tables: the shorter axis bounds NC, whichever axis it is
    for dims in ((12, 8), (8, 12))
        mu_r = randn(Xoshiro(44), ComplexF64, dims...)
        rect = (
            ("dc_cond0", NC -> KPM.dc_cond0(mu_r, a; NC)),
            ("dc_cond_single", NC -> KPM.dc_cond_single(mu_r, a, 0.3; b, NC)),
            ("kubo_bastin_cond", NC -> KPM.kubo_bastin_cond(mu_r, a, 0.3; b, NH = 4,
                area = 1.0, NC, quad_N = 64)),
            ("kubo_bastin_response", NC -> KPM.kubo_bastin_response(mu_r, a; b, NH = 4,
                NC).g),
        )
        for (name, f) in rect
            clamped = @test_logs (:warn, ncwarn(name, 15, 8)) f(15)
            @test clamped == f(8)
            @test_logs f(6)
        end
    end

    # d_dc_cond keeps its documented NC = 0 "all moments" sentinel
    E = [-0.4, 0.3]
    @test KPM.d_dc_cond(mu, a, E; b, NC = 0) == KPM.d_dc_cond(mu, a, E; b)
    @test_throws ArgumentError KPM.d_dc_cond(mu, a, E; b, NC = -1)
    @test_throws ArgumentError KPM.d_dc_cond(m, E; NC = -1)
end
