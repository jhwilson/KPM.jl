# Generic two-energy response reconstruction checks against dense ED.
using Test
using LinearAlgebra
using SparseArrays
using Random
using QuadGK
using KPM

isdefined(@__MODULE__, :EDReference) || include("ed_reference.jl")
using .EDReference

const STIFFNESS_D = 6
const STIFFNESS_RNG = Xoshiro(42)
const STIFFNESS_A = randn(STIFFNESS_RNG, ComplexF64, STIFFNESS_D, STIFFNESS_D)
const STIFFNESS_H0 = Matrix(Hermitian((STIFFNESS_A + STIFFNESS_A') / 2))
const STIFFNESS_JL = randn(STIFFNESS_RNG, ComplexF64, STIFFNESS_D, STIFFNESS_D)
const STIFFNESS_JR = randn(STIFFNESS_RNG, ComplexF64, STIFFNESS_D, STIFFNESS_D)
const STIFFNESS_JL_H = Matrix(Hermitian((STIFFNESS_JL + STIFFNESS_JL') / 2))
const STIFFNESS_JR_H = Matrix(Hermitian((STIFFNESS_JR + STIFFNESS_JR') / 2))
const STIFFNESS_EV = eigvals(Hermitian(STIFFNESS_H0))
const STIFFNESS_B0 = 0.2
const STIFFNESS_A0 = maximum(abs, STIFFNESS_EV .- STIFFNESS_B0) / 0.9
const STIFFNESS_HN = (STIFFNESS_H0 - STIFFNESS_B0 * I) / STIFFNESS_A0
const STIFFNESS_PSI = Matrix{ComplexF64}(I, STIFFNESS_D, STIFFNESS_D)

stiffness_moments(NC) = KPM.kpm_2d(
    STIFFNESS_HN,
    STIFFNESS_JL,
    STIFFNESS_JR,
    NC,
    STIFFNESS_D,
    STIFFNESS_D;
    psi_in_l = STIFFNESS_PSI,
    psi_in_r = STIFFNESS_PSI,
)

mu2D_64 = stiffness_moments(64)
mu2D_256 = stiffness_moments(256)

@testset "two-point Lehmann oracle (omega≠0, complex vertices)" begin
    Pi_kpm_64 = KPM.two_energy_response(
        mu2D_64,
        STIFFNESS_A0;
        b = STIFFNESS_B0,
        beta = 8.0,
        eta = 0.25,
        omega = 0.3,
        Ef = 0.15,
        NH = STIFFNESS_D,
        volume = 1.0,
    )
    Pi_kpm_256 = KPM.two_energy_response(
        mu2D_256,
        STIFFNESS_A0;
        b = STIFFNESS_B0,
        beta = 8.0,
        eta = 0.25,
        omega = 0.3,
        Ef = 0.15,
        NH = STIFFNESS_D,
        volume = 1.0,
    )
    Pi_ed = ed_two_energy_response(
        STIFFNESS_H0,
        STIFFNESS_JL,
        STIFFNESS_JR;
        beta = 8.0,
        eta = 0.25,
        omega = 0.3,
        Ef = 0.15,
    )
    err64 = abs(Pi_kpm_64 - Pi_ed)
    err256 = abs(Pi_kpm_256 - Pi_ed)
    println(
        "two-point oracle: ED=$(Pi_ed), KPM NC=64=$(Pi_kpm_64), KPM NC=256=$(Pi_kpm_256)",
    )
    println("two-point oracle errors: NC=64 $(err64), NC=256 $(err256)")

    @test err256 < err64
    @test abs(real(Pi_kpm_256 - Pi_ed)) < abs(real(Pi_kpm_64 - Pi_ed))
    @test abs(imag(Pi_kpm_256 - Pi_ed)) < abs(imag(Pi_kpm_64 - Pi_ed))
    TOL_DYNAMIC = 0.015
    @test isapprox(Pi_kpm_256, Pi_ed; rtol = TOL_DYNAMIC)
end

@testset "static eta=0 divided-difference kernel" begin
    # For the deliberately non-Hermitian oracle vertices the divided-
    # difference kernel is real, but its contraction need not be. Preserve
    # that generic comparison, then check the requested reality property on
    # Hermitian versions of the same fixed vertices.
    Pi_kpm_generic = KPM.two_energy_response(
        mu2D_256,
        STIFFNESS_A0;
        b = STIFFNESS_B0,
        beta = 8.0,
        eta = 0.0,
        omega = 0.0,
        Ef = 0.15,
        NH = STIFFNESS_D,
        volume = 1.0,
    )
    Pi_ed_generic = ed_two_energy_response(
        STIFFNESS_H0,
        STIFFNESS_JL,
        STIFFNESS_JR;
        beta = 8.0,
        eta = 0.0,
        omega = 0.0,
        Ef = 0.15,
    )
    println(
        "static divided difference (non-Hermitian): ED=$(Pi_ed_generic), KPM NC=256=$(Pi_kpm_generic), error=$(abs(Pi_kpm_generic - Pi_ed_generic))",
    )
    @test isapprox(Pi_kpm_generic, Pi_ed_generic; rtol = 0.012)

    mu2D_static = KPM.kpm_2d(
        STIFFNESS_HN,
        STIFFNESS_JL_H,
        STIFFNESS_JR_H,
        256,
        STIFFNESS_D,
        STIFFNESS_D;
        psi_in_l = STIFFNESS_PSI,
        psi_in_r = STIFFNESS_PSI,
    )
    Pi_kpm = KPM.two_energy_response(
        mu2D_static,
        STIFFNESS_A0;
        b = STIFFNESS_B0,
        beta = 8.0,
        eta = 0.0,
        omega = 0.0,
        Ef = 0.15,
        NH = STIFFNESS_D,
        volume = 1.0,
    )
    Pi_ed = ed_two_energy_response(
        STIFFNESS_H0,
        STIFFNESS_JL_H,
        STIFFNESS_JR_H;
        beta = 8.0,
        eta = 0.0,
        omega = 0.0,
        Ef = 0.15,
    )
    println(
        "static divided difference (Hermitian): ED=$(Pi_ed), KPM NC=256=$(Pi_kpm), error=$(abs(Pi_kpm - Pi_ed))",
    )
    @test imag(Pi_kpm) ≈ 0 atol=1e-10
    @test imag(Pi_ed) ≈ 0 atol=1e-10
    TOL_STATIC = 0.05
    @test isapprox(Pi_kpm, Pi_ed; rtol = TOL_STATIC)
    @test_throws ArgumentError KPM.two_energy_response(
        mu2D_256,
        STIFFNESS_A0;
        b = STIFFNESS_B0,
        beta = 8.0,
        eta = 0.0,
        omega = 0.3,
        NH = STIFFNESS_D,
        volume = 1.0,
    )
    @test_throws ArgumentError KPM.two_energy_response(
        mu2D_256,
        STIFFNESS_A0;
        b = STIFFNESS_B0,
        beta = Inf,
        eta = 0.0,
        omega = 0.0,
        NH = STIFFNESS_D,
        volume = 1.0,
    )
end

@testset "typed wrapper parity and beta=Inf" begin
    m = KPM.ConductivityMoments(
        mu2D_256,
        STIFFNESS_A0,
        STIFFNESS_B0,
        STIFFNESS_D,
        STIFFNESS_D,
    )
    raw = KPM.two_energy_response(
        mu2D_256,
        STIFFNESS_A0;
        b = STIFFNESS_B0,
        beta = 8.0,
        eta = 0.25,
        omega = 0.3,
        Ef = 0.15,
        NH = STIFFNESS_D,
        volume = 1.0,
    )
    wrapped = KPM.two_energy_response(
        m;
        beta = 8.0,
        eta = 0.25,
        omega = 0.3,
        Ef = 0.15,
        volume = 1.0,
    )
    @test wrapped == raw
    @test_throws ArgumentError KPM.two_energy_response(
        m;
        beta = 8.0,
        eta = 0.25,
        volume = 1.0,
        b = STIFFNESS_B0,
    )
    @test_throws ArgumentError KPM.two_energy_response(
        m;
        beta = 8.0,
        eta = 0.25,
        volume = 1.0,
        NH = STIFFNESS_D,
    )

    Pi_kpm = KPM.two_energy_response(
        m;
        beta = Inf,
        eta = 0.25,
        omega = 0.3,
        Ef = 0.15,
        volume = 1.0,
    )
    Pi_ed = ed_two_energy_response(
        STIFFNESS_H0,
        STIFFNESS_JL,
        STIFFNESS_JR;
        beta = Inf,
        eta = 0.25,
        omega = 0.3,
        Ef = 0.15,
    )
    println(
        "beta=Inf oracle: ED=$(Pi_ed), KPM NC=256=$(Pi_kpm), error=$(abs(Pi_kpm - Pi_ed))",
    )
    @test isfinite(real(Pi_kpm)) && isfinite(imag(Pi_kpm))
    TOL_BETA_INF = 0.02
    @test isapprox(Pi_kpm, Pi_ed; rtol = TOL_BETA_INF)
end

# Transcription of the reconstruction before the node contraction was split
# out: dense Gamma, dense F, sum(Gamma .* F), on the package's own node rule
# (a hand-written cos((2k-1)π/2Np) misses the exact zero node at odd Np).
function old_two_energy_response(
    mu2D,
    a;
    b,
    beta,
    eta,
    omega = 0.0,
    Ef = 0.0,
    NH,
    volume,
    g_J = 1.0,
    kernel = KPM.JacksonKernel,
    NC = size(mu2D, 1),
    Np = 2 * NC,
)
    mu_tilde =
        KPM.maybe_to_host(KPM.mu2D_apply_kernel_and_h(mu2D[1:NC, 1:NC], NC, kernel))
    nodes, _ = KPM.gausschebyshevt(Np)
    C = cos.((0:(NC-1)) .* acos.(nodes'))
    Gamma = transpose(C) * mu_tilde * C
    E = a .* nodes .+ b
    fermi = KPM.fermiFunctions(Float64(Ef), Float64(beta))
    f = fermi.(E)
    if eta == 0
        threshold = 1e-8 * max(a, one(a))
        F = [
            begin
                delta_E = E[P] - E[Q]
                if abs(delta_E) < threshold
                    fm = fermi((E[P] + E[Q]) / 2)
                    -beta * fm * (1 - fm)
                else
                    (f[P] - f[Q]) / delta_E
                end
            end for P in eachindex(E), Q in eachindex(E)
        ]
    else
        F = [
            (f[P] - f[Q]) / (omega + E[P] - E[Q] + im * eta) for
            P in eachindex(E), Q in eachindex(E)
        ]
    end
    return ComplexF64(g_J * NH / volume / Np^2 * sum(Gamma .* F))
end

const TWO_ENERGY_CASES = (
    (name = "dynamic", beta = 8.0, eta = 0.25, omega = 0.3, Ef = 0.15),
    (name = "dynamic Ef=0", beta = 8.0, eta = 0.25, omega = -0.4, Ef = 0.0),
    (name = "dynamic beta=Inf", beta = Inf, eta = 0.25, omega = 0.3, Ef = 0.15),
    (name = "static", beta = 8.0, eta = 0.0, omega = 0.0, Ef = 0.15),
    (name = "static Ef=-0.3", beta = 20.0, eta = 0.0, omega = 0.0, Ef = -0.3),
)

# The static cases left the node sum; they are checked in
# "static two-energy response" below.
@testset "two_energy_nodes matches the dense reconstruction" begin
    for (mu, NC) in ((mu2D_64, 64), (mu2D_256, 256)),
        c in TWO_ENERGY_CASES,
        (volume, g_J) in ((1.0, 1.0), (3.0, 0.5))

        c.eta > 0 || continue
        kw = (beta = c.beta, eta = c.eta, omega = c.omega, Ef = c.Ef)
        nodes =
            KPM.two_energy_nodes(mu, STIFFNESS_A0; b = STIFFNESS_B0, NH = STIFFNESS_D)
        new = KPM.two_energy_response(nodes; kw..., volume = volume, g_J = g_J)
        old = old_two_energy_response(
            mu,
            STIFFNESS_A0;
            b = STIFFNESS_B0,
            kw...,
            NH = STIFFNESS_D,
            volume = volume,
            g_J = g_J,
        )
        rel = abs(new - old) / abs(old)
        println(
            "two_energy_nodes vs dense, NC=$NC, $(c.name), volume=$volume: rel=$rel",
        )
        @test isapprox(new, old; rtol = 1e-12)
    end

    # truncated NC, odd Np ≠ 2NC (a node exactly at x = 0), kernel given per axis
    for c in TWO_ENERGY_CASES
        c.eta > 0 || continue
        kw = (beta = c.beta, eta = c.eta, omega = c.omega, Ef = c.Ef, volume = 1.0)
        grid = (NC = 48, Np = 75, kernel = [KPM.JacksonKernel, KPM.LorentzKernels(3.0)])
        nodes = KPM.two_energy_nodes(
            mu2D_64,
            STIFFNESS_A0;
            b = STIFFNESS_B0,
            NH = STIFFNESS_D,
            grid...,
        )
        @test size(nodes.Gamma) == (75, 75)
        old = old_two_energy_response(
            mu2D_64,
            STIFFNESS_A0;
            b = STIFFNESS_B0,
            NH = STIFFNESS_D,
            kw...,
            grid...,
        )
        @test isapprox(KPM.two_energy_response(nodes; kw...), old; rtol = 1e-12)
    end
end

@testset "two-energy NC above the table is clamped with a warning" begin
    N = 12
    mu2D = randn(Xoshiro(7), ComplexF64, N, N)
    args = (; NH = 40, Np = 30)
    warning = Regex("two_energy_nodes: NC=$(N + 3) exceeds the number of moments; decreased to $N\\.")
    reference = KPM.two_energy_nodes(mu2D, 1.7; b = 0.2, args...)
    nodes = @test_logs (:warn, warning) KPM.two_energy_nodes(
        mu2D, 1.7; b = 0.2, NC = N + 3, args...)
    @test nodes.Gamma == reference.Gamma
    @test nodes.P == reference.P
    for eta in (0.3, 0.0)
        physics = (; b = 0.2, beta = 4.0, eta = eta, Ef = 0.1, volume = 2.0)
        expected = KPM.two_energy_response(mu2D, 1.7; physics..., args...)
        clamped = @test_logs (:warn, warning) KPM.two_energy_response(
            mu2D, 1.7; NC = N + 3, physics..., args...)
        @test clamped == expected
    end
    # the default Np = 2NC follows the requested NC, not the reduced one
    default_grid = @test_logs (:warn, warning) KPM.two_energy_nodes(
        mu2D, 1.7; b = 0.2, NH = 40, NC = N + 3)
    wide = KPM.two_energy_nodes(mu2D, 1.7; b = 0.2, NH = 40, Np = 2 * (N + 3))
    @test size(default_grid.Gamma) == (2 * (N + 3), 2 * (N + 3))
    @test default_grid.Gamma == wide.Gamma
    typed = KPM.ConductivityMoments(mu2D, 1.7, 0.2, 40, 1)
    typed_nodes = @test_logs (:warn, warning) KPM.two_energy_nodes(typed; NC = N + 3, Np = 30)
    @test typed_nodes.Gamma == reference.Gamma
    @test_throws ArgumentError KPM.two_energy_nodes(mu2D, 1.7; NC = 0, args...)
    # a table too small to reconstruct from is rejected without a clamp warning
    @test_logs @test_throws ArgumentError KPM.two_energy_nodes(
        mu2D[1:1, 1:1], 1.7; NC = 4, args...)
end

@testset "TwoEnergyNodes reuse, typed path, allocations, inference" begin
    nodes =
        KPM.two_energy_nodes(mu2D_256, STIFFNESS_A0; b = STIFFNESS_B0, NH = STIFFNESS_D)
    @test size(nodes.Gamma) == (512, 512)
    @test length(nodes.x) == 512
    for c in TWO_ENERGY_CASES
        kw = (beta = c.beta, eta = c.eta, omega = c.omega, Ef = c.Ef, volume = 2.0)
        fresh = KPM.two_energy_response(
            mu2D_256,
            STIFFNESS_A0;
            b = STIFFNESS_B0,
            NH = STIFFNESS_D,
            kw...,
        )
        @test isapprox(KPM.two_energy_response(nodes; kw...), fresh; rtol = 1e-14)
    end

    m = KPM.ConductivityMoments(
        mu2D_256,
        STIFFNESS_A0,
        STIFFNESS_B0,
        STIFFNESS_D,
        STIFFNESS_D,
    )
    typed = KPM.two_energy_nodes(m; Np = 300)
    raw = KPM.two_energy_nodes(
        mu2D_256,
        STIFFNESS_A0;
        b = STIFFNESS_B0,
        NH = STIFFNESS_D,
        Np = 300,
    )
    @test typed.Gamma == raw.Gamma
    @test (typed.x, typed.P, typed.a, typed.b, typed.NH) ==
          (raw.x, raw.P, raw.a, raw.b, raw.NH)
    @test_throws ArgumentError KPM.two_energy_nodes(m; b = STIFFNESS_B0)
    @test_throws ArgumentError KPM.two_energy_nodes(m; NH = STIFFNESS_D)
    @test_throws ArgumentError KPM.two_energy_nodes(
        mu2D_256[:, 1:100],
        STIFFNESS_A0;
        NH = STIFFNESS_D,
    )
    @test_throws ArgumentError KPM.two_energy_response(
        nodes;
        beta = 8.0,
        eta = 0.0,
        omega = 0.3,
        volume = 1.0,
    )
    # an eta that underflows in Float64 is the static case, checked as such
    @test_throws ArgumentError KPM.two_energy_response(
        nodes;
        beta = 8.0,
        eta = big"1e-400",
        omega = 0.3,
        volume = 1.0,
    )
    P3 = zeros(ComplexF64, 3)
    @test_throws ArgumentError KPM.TwoEnergyNodes(zeros(ComplexF64, 2, 2), [0.0], P3, 1.0, 0.0, 1)
    @test_throws ArgumentError KPM.TwoEnergyNodes(zeros(ComplexF64, 1, 1), [0.0], P3, 1.0, 0.0, -1)
    for bad_P in (zeros(ComplexF64, 1), zeros(ComplexF64, 4))
        @test_throws ArgumentError KPM.TwoEnergyNodes(
            zeros(ComplexF64, 1, 1),
            [0.0],
            bad_P,
            1.0,
            0.0,
            1,
        )
    end

    alloc_node_response(nodes, kw) = @allocated KPM.two_energy_response(nodes; kw...)
    Np = length(nodes.x)
    nodes_small = KPM.two_energy_nodes(
        mu2D_256,
        STIFFNESS_A0;
        b = STIFFNESS_B0,
        NH = STIFFNESS_D,
        Np = 75,
    )
    for c in TWO_ENERGY_CASES
        kw = (beta = c.beta, eta = c.eta, omega = c.omega, Ef = c.Ef, volume = 1.0)
        @inferred KPM.two_energy_response(nodes; kw...)
        alloc_node_response(nodes, kw)
        alloc = alloc_node_response(nodes, kw)
        println("two_energy_response(nodes) $(c.name): $alloc bytes at Np=$Np")
        if c.eta > 0
            VERSION >= v"1.11" && @test alloc <= 16 * Np + 256
        else
            # O(quadrature nodes) work arrays, nothing of size Np
            alloc_node_response(nodes_small, kw)
            @test alloc_node_response(nodes_small, kw) == alloc
        end
    end
end

# Static case: Pi = (g_J NH / (volume a)) sum_p S_p P_p, the Np → ∞ limit of
# the node sum with the exact Fermi divided difference. References are the
# old node sum (old_two_energy_response, derivative on the diagonal) at an Np
# that resolves the thermal edge, where it converges geometrically; its
# convergence is asserted alongside. Errors are measured against
# scale = g_J NH sum_p |P_p| / (volume a), the bound in the docstring.
antidiagonal_reference(mu_t) = [
    sum(mu_t[n+1, p-n+1] for n = max(0, p - size(mu_t, 1) + 1):min(size(mu_t, 1) - 1, p)) for
    p = 0:(2size(mu_t, 1)-2)
]
kernel_improved(mu, NC) =
    KPM.maybe_to_host(KPM.mu2D_apply_kernel_and_h(mu[1:NC, 1:NC], NC, KPM.JacksonKernel))

@testset "static two-energy response" begin
    a, b, NH = STIFFNESS_A0, STIFFNESS_B0, STIFFNESS_D
    mu_h64 = KPM.kpm_2d(
        STIFFNESS_HN,
        STIFFNESS_JL_H,
        STIFFNESS_JR_H,
        64,
        STIFFNESS_D,
        STIFFNESS_D;
        psi_in_l = STIFFNESS_PSI,
        psi_in_r = STIFFNESS_PSI,
    )
    P_ref = antidiagonal_reference(kernel_improved(mu_h64, 64))
    nodes = KPM.two_energy_nodes(mu_h64, a; b = b, NH = NH)
    @test length(nodes.P) == 127
    @test isapprox(nodes.P, P_ref; rtol = 1e-14)
    scale = NH / a * sum(abs, P_ref)

    # against the converged node sum; beta a π / Np ≈ 0.13 at Np = 1024
    for Ef in (0.15, a * 0.1234 + b, b + 1.25a, b - 1.2a)
        kw = (beta = 15.0, eta = 0.0, omega = 0.0, Ef = Ef)
        ref = old_two_energy_response(mu_h64, a; b = b, kw..., NH = NH, volume = 1.0, Np = 1024)
        ref_half =
            old_two_energy_response(mu_h64, a; b = b, kw..., NH = NH, volume = 1.0, Np = 512)
        new = KPM.two_energy_response(nodes; kw..., volume = 1.0)
        println(
            "static vs node sum Np=1024, Ef=$Ef: |new-ref|/scale=$(abs(new - ref) / scale), " *
            "reference |Np=1024 - Np=512|/scale=$(abs(ref - ref_half) / scale)",
        )
        @test abs(ref - ref_half) <= 1e-14 * scale
        @test abs(new - ref) <= 1e-13 * scale
    end

    # off-node Ef, edge sharper than the default grid (beta a π / Np = 8.5):
    # the remaining error is KPM truncation, measured 9.4e-5; the node sum at
    # Np = 2NC was off by 8.3e-3
    beta_sharp = 8.5 * 128 / (π * a)
    Ef_off = a * 0.1234 + b
    Pi_new = KPM.two_energy_response(
        mu_h64,
        a;
        b = b,
        beta = beta_sharp,
        eta = 0.0,
        Ef = Ef_off,
        NH = NH,
        volume = 1.0,
    )
    Pi_ed = ed_two_energy_response(
        STIFFNESS_H0,
        STIFFNESS_JL_H,
        STIFFNESS_JR_H;
        beta = beta_sharp,
        eta = 0.0,
        Ef = Ef_off,
    )
    println("static off-node sharp edge: ED=$Pi_ed, KPM=$Pi_new, rel=$(abs(Pi_new - Pi_ed) / abs(Pi_ed))")
    @test isapprox(Pi_new, Pi_ed; rtol = 1e-3)

    # no dependence on the node grid, and the raw method agrees exactly
    kw = (beta = 40.0, eta = 0.0, omega = 0.0, Ef = 0.15, volume = 1.0)
    on_grids = [
        KPM.two_energy_response(KPM.two_energy_nodes(mu_h64, a; b = b, NH = NH, Np = Np); kw...)
        for Np in (7, 75, 128, 300)
    ]
    @test all(==(on_grids[1]), on_grids)
    @test KPM.two_energy_response(mu_h64, a; b = b, NH = NH, Np = 7, kw...) == on_grids[1]

    # a complex table with no symmetry, inside and outside the band
    rng = Xoshiro(7)
    mu_r = randn(rng, ComplexF64, 24, 24)
    a_r, b_r, NH_r, V_r, gJ_r = 1.7, -0.3, 5, 2.1, 1.3
    nodes_r = KPM.two_energy_nodes(mu_r, a_r; b = b_r, NH = NH_r)
    scale_r = gJ_r * NH_r / (V_r * a_r) * sum(abs, antidiagonal_reference(kernel_improved(mu_r, 24)))
    for (xF, βa) in ((0.37, 20.0), (-0.81, 35.0), (1.1, 20.0), (-1.2, 20.0))
        kw = (beta = βa / a_r, eta = 0.0, omega = 0.0, Ef = a_r * xF + b_r)
        new = KPM.two_energy_response(nodes_r; kw..., volume = V_r, g_J = gJ_r)
        ref, ref_half = (
            old_two_energy_response(
                mu_r,
                a_r;
                b = b_r,
                kw...,
                NH = NH_r,
                volume = V_r,
                g_J = gJ_r,
                Np = Np,
            ) for Np in (768, 384)
        )
        println("static random table xF=$xF βa=$βa: |new-ref|/scale=$(abs(new - ref) / scale_r)")
        @test abs(ref - ref_half) <= 1e-14 * scale_r
        @test abs(new - ref) <= 1e-13 * scale_r
    end
    # Ef far below the band: g < e^-40 on the whole window
    far = KPM.two_energy_response(
        nodes_r;
        beta = 20.0 / a_r,
        eta = 0.0,
        Ef = b_r - 3a_r,
        volume = V_r,
        g_J = gJ_r,
    )
    @test abs(far) <= 1e-13 * scale_r

    # 45-digit reference from the derivation review: N = 24, βa = 50,
    # xF = 1.07, S_46 = 1.65806490084764e-10; a fixed 4N-per-π rule was off
    # by 1.5e-11
    S24 = KPM._static_tails(KPM._fermi_edges(1.07, 1.0, 0.0)..., 50.0, 24)
    @test abs(S24[47] - 1.65806490084764e-10) < 1e-14
end

# One moment entry with the identity kernel isolates P_p = 1, so the public
# response is (g_J NH / (volume a)) S_p.
function isolated_static(p, NC; a, b, beta, Ef, NH = 1, volume = 1.0, g_J = 1.0)
    mu = zeros(NC, NC)
    n, m = min(NC - 1, p), p - min(NC - 1, p)
    mu[n+1, m+1] = 1 / (KPM.hn(n) * KPM.hn(m))
    kw = (b = b, beta = beta, eta = 0.0, Ef = Ef, NH = NH, volume = volume, g_J = g_J)
    raw = KPM.two_energy_response(mu, a; kernel = (k, N) -> 1.0, kw...)
    nodes = KPM.two_energy_nodes(mu, a; b = b, NH = NH, kernel = (k, N) -> 1.0)
    @test KPM.two_energy_response(nodes; beta = beta, eta = 0.0, Ef = Ef, volume = volume, g_J = g_J) ==
          raw
    return raw * volume * a / (g_J * NH)
end

@testset "static two-energy response: isolated P_p, edges, resolution guard" begin
    # P_0, symmetric Fermi level: S_0 = -tanh(βa/2)/2, with the full prefactor
    a, b = 2.0, -0.3
    S0 = isolated_static(0, 3; a = a, b = b, beta = 3.5, Ef = b, NH = 3, volume = 2.0, g_J = 0.5)
    @test abs(S0 - (-tanh(3.5a / 2) / 2)) < 1e-15

    # P_1 and P_2 against direct integrals of g U_{p-1}:
    # S_p = (g(1) - (-1)^p g(-1))/2 - (1/π) ∫ g(cos θ) U_{p-1}(cos θ) dθ
    xF, βa = 0.37, 30.0
    g(θ) = 1 / (exp(βa * (cos(θ) - xF)) + 1)
    gp, gm = g(0.0), g(π)
    θF = acos(xF)
    I0 = quadgk(g, 0, θF, π; rtol = 1e-15, atol = 1e-17)[1] / π
    I1 = quadgk(θ -> 2cos(θ) * g(θ), 0, θF, π; rtol = 1e-15, atol = 1e-17)[1] / π
    for (p, ref) in ((1, (gp + gm) / 2 - I0), (2, (gp - gm) / 2 - I1))
        Sp = isolated_static(p, 3; a = a, b = b, beta = βa / a, Ef = a * xF + b)
        println("isolated P_$p: S_p=$Sp reference=$ref")
        @test abs(Sp - ref) < 1e-14
    end

    # cold lower band edge inside the supported range: Ef = b - a exactly,
    # βa = 1e10; S_1 = g(-1)/2 - c_0 with c_0 integrated in t = √βa (π - θ)
    βc = 1e10
    c0 = quadgk(
        t -> 1 / (exp(2βc * sin(t / (2sqrt(βc)))^2) + 1),
        0, 1, 3, 6, 12, 24, 48;
        rtol = 1e-15,
    )[1] / (π * sqrt(βc))
    S1 = isolated_static(1, 2; a = 1.0, b = 0.0, beta = βc, Ef = -1.0)
    println("cold edge S_1=$S1 reference=$(0.25 - c0)")
    @test abs(S1 - (0.25 - c0)) < 1e-13
    # the edge distance is taken from the inputs: with b - a = 0 and Ef = 1e-16,
    # (Ef - b)/a would round the distance to 1.1e-16
    S0e = isolated_static(0, 2; a = 1.0, b = 1.0, beta = 1e10, Ef = 1e-16)
    @test abs(S0e - (-0.5 / (exp(-1e10 * 1e-16) + 1))) < 1e-15

    # panels held at the 16-node minimum must still be refined (reviewer cases,
    # 70-digit references)
    for (Ef, beta, NC, ref) in (
        (-0.9992733714958328, 54691.75995937472, 31, 0.15189520490510135569986),
        (0.9925480735733742, 5298.661500943369, 11, -0.11277245082296183143419),
    )
        Sp = isolated_static(NC, NC; a = 1.0, b = 0.0, beta = beta, Ef = Ef)
        println("minimum-order panels NC=$NC: S_p=$Sp error=$(abs(Sp - ref))")
        @test abs(Sp - ref) < 1e-13
    end
    # the same first case is still moving after one doubling: a cap of one
    # doubling throws
    edges = KPM._fermi_edges(-0.9992733714958328, 1.0, 0.0)
    err = try
        KPM._static_tails(edges..., 54691.75995937472, 31; max_doublings = 1)
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test err !== nothing && occursin("did not converge", err.msg)

    # the static result reads only P, a, b, NH
    mu = KPM.kpm_2d(
        STIFFNESS_HN,
        STIFFNESS_JL,
        STIFFNESS_JR,
        16,
        STIFFNESS_D,
        STIFFNESS_D;
        psi_in_l = STIFFNESS_PSI,
        psi_in_r = STIFFNESS_PSI,
    )
    nodes = KPM.two_energy_nodes(mu, STIFFNESS_A0; b = STIFFNESS_B0, NH = STIFFNESS_D)
    bare = KPM.TwoEnergyNodes(zeros(ComplexF64, 1, 1), [0.0], nodes.P, nodes.a, nodes.b, nodes.NH)
    kw = (beta = 8.0, eta = 0.0, Ef = 0.15, volume = 1.0)
    @test KPM.two_energy_response(bare; kw...) == KPM.two_energy_response(nodes; kw...)

    # resolution guard: beta*a = 1e13 is accepted, anything above throws, in
    # every entry point and before the moments are used
    @test isfinite(isolated_static(1, 2; a = 1.0, b = 0.0, beta = 1e13, Ef = -1.0))
    for (a_g, b_g, Ef_g, beta_g) in (
        (1.0, 0.0, -1.0, 1.0000001e13),
        (1.0, 0.0, -1.0, 1e18),   # cold exact edge
        (1.0, 1.0, 1e-16, 1e15),  # endpoint distance below Float64 resolution
        (1.0, 1.0, 1e-300, 1e300),
        (2.0, 0.0, 0.0, 1e308),   # beta*a overflows
    )
        @test_throws ArgumentError KPM.two_energy_response(
            zeros(2, 2),
            a_g;
            b = b_g,
            beta = beta_g,
            eta = 0.0,
            Ef = Ef_g,
            NH = 1,
            volume = 1.0,
        )
        nodes_g = KPM.two_energy_nodes(zeros(2, 2), a_g; b = b_g, NH = 1)
        @test_throws ArgumentError KPM.two_energy_response(
            nodes_g;
            beta = beta_g,
            eta = 0.0,
            Ef = Ef_g,
            volume = 1.0,
        )
    end
end

(h4, pos4, disp4) = ring_model(4)
(hsq, possq, dispsq) = square_model(3, 3)
qy = [0.0, 2pi / 3]

@testset "vertex adjoint identity" begin
    # q must be commensurate with the periodic 3x3 torus (reciprocal-grid
    # vectors): wrapped-bond midpoints shift by a lattice vector L, so the
    # adjoint identity needs exp(im q . L) = 1. See the nambu_current_q
    # docstring; an incommensurate q like [0.7, 0.3] breaks it by design.
    for q in ([0.0, 0.0], qy, [2pi / 3, 4pi / 3])
        Jq = KPM.nambu_current_q(hsq, possq, q; dir = 1, disp = dispsq)
        Jmq = KPM.nambu_current_q(hsq, possq, -q; dir = 1, disp = dispsq)
        @test Matrix(Jq') ≈ -Matrix(Jmq) atol=1e-13
    end

    J0 = Matrix(KPM.nambu_current_q(hsq, possq, [0.0, 0.0]; dir = 1, disp = dispsq))
    @test J0[1:9, 1:9] ≈ J0[10:18, 10:18] atol=1e-13
    Jx_manual = zeros(ComplexF64, 9, 9)
    I, J, V = findnz(hsq)
    for k in eachindex(V)
        i, j = I[k], J[k]
        Jx_manual[i, j] = V[k] * dispsq(i, j)[1]
    end
    @test J0[1:9, 1:9] ≈ Jx_manual atol=1e-13
end

@testset "finite-difference vertex vs Peierls" begin
    delta = 1e-6
    FD_uniform =
        (
            bdg_peierls_matrix(hsq, possq, dispsq, +delta) -
            bdg_peierls_matrix(hsq, possq, dispsq, -delta)
        ) / (2delta * im)
    J0 = Matrix(KPM.nambu_current_q(hsq, possq, [0.0, 0.0]; dir = 1, disp = dispsq))
    @test FD_uniform ≈ J0 atol=1e-7

    FD_modulated =
        (
            bdg_peierls_matrix(hsq, possq, dispsq, +delta; q = qy) -
            bdg_peierls_matrix(hsq, possq, dispsq, -delta; q = qy)
        ) / (2delta * im)
    Jq = KPM.nambu_current_q(hsq, possq, qy; dir = 1, disp = dispsq)
    Jmq = KPM.nambu_current_q(hsq, possq, -qy; dir = 1, disp = dispsq)
    @test FD_modulated ≈ Matrix((Jq + Jmq) ./ 2) atol=1e-7

    H0 = bdg_peierls_matrix(hsq, possq, dispsq, 0.0)
    @test H0 ≈ bdg_matrix(hsq, 0.0, zeros(9), zeros(9), zeros(ComplexF64, 9)) atol=1e-13
end

@testset "zero-gap cancellation (paired subtraction)" begin
    op0 = KPM.BdGOperator(
        hsq;
        mu = -0.7,
        U = 2.0,
        n = fill(0.4, 9),
        Delta = zeros(ComplexF64, 9),
    )
    psi_id = Matrix{ComplexF64}(I, 18, 18)
    r = KPM.superfluid_stiffness(
        op0,
        possq,
        qy;
        beta = 10.0,
        eta = 0.3,
        NC = 128,
        psi_in = psi_id,
        volume = 9.0,
        disp = dispsq,
    )
    @test abs(r.Ds_over_pi) < 1e-10
    @test r.a_SC == r.a_N

    r_stochastic = KPM.superfluid_stiffness(
        op0,
        possq,
        qy;
        beta = 10.0,
        eta = 0.3,
        NC = 128,
        NR = 4,
        volume = 9.0,
        disp = dispsq,
    )
    @test abs(r_stochastic.Ds_over_pi) < 1e-10
end

@testset "Delta != 0: KPM vs ED at identical (q, beta, eta)" begin
    delta_field = fill(0.45 + 0.2im, 9)
    opd = KPM.BdGOperator(hsq; mu = -0.7, U = 2.0, n = fill(0.4, 9), Delta = delta_field)
    psi_id = Matrix{ComplexF64}(I, 18, 18)
    r = KPM.superfluid_stiffness(
        opd,
        possq,
        qy;
        beta = 10.0,
        eta = 0.3,
        NC = 256,
        psi_in = psi_id,
        volume = 1.0,
        g_J = 1.0,
        disp = dispsq,
    )

    Jq = KPM.nambu_current_q(hsq, possq, qy; dir = 1, disp = dispsq)
    Jmq = KPM.nambu_current_q(hsq, possq, -qy; dir = 1, disp = dispsq)
    Hd = bdg_matrix(hsq, -0.7, fill(2.0, 9), fill(0.4, 9), delta_field)
    Hn = bdg_matrix(hsq, -0.7, fill(2.0, 9), fill(0.4, 9), zeros(ComplexF64, 9))
    Pi_SC_ed = ed_two_energy_response(
        Hd,
        Matrix(Jq),
        Matrix(Jmq);
        beta = 10.0,
        eta = 0.3,
        omega = 0.0,
        Ef = 0.0,
    )
    Pi_N_ed = ed_two_energy_response(
        Hn,
        Matrix(Jq),
        Matrix(Jmq);
        beta = 10.0,
        eta = 0.3,
        omega = 0.0,
        Ef = 0.0,
    )
    Ds_ed = real(Pi_N_ed) - real(Pi_SC_ed)
    println(
        "paired stiffness Pi_SC: ED=$(Pi_SC_ed), KPM=$(r.Pi_SC), relerr=$(abs(r.Pi_SC - Pi_SC_ed) / abs(Pi_SC_ed))",
    )
    println(
        "paired stiffness Pi_N: ED=$(Pi_N_ed), KPM=$(r.Pi_N), relerr=$(abs(r.Pi_N - Pi_N_ed) / abs(Pi_N_ed))",
    )
    println(
        "paired stiffness Ds/pi: ED=$(Ds_ed), KPM=$(r.Ds_over_pi), relerr=$(abs(r.Ds_over_pi - Ds_ed) / abs(Ds_ed))",
    )

    @test isapprox(r.Pi_SC, Pi_SC_ed; rtol = 0.05)
    @test isapprox(r.Pi_N, Pi_N_ed; rtol = 0.05)
    @test isapprox(r.Ds_over_pi, Ds_ed; rtol = 0.05)
    if Ds_ed > 0
        @test r.Ds_over_pi > 0
    end
end

@testset "moment_parity :EVEN opt-in (real h, real Delta)" begin
    opr = KPM.BdGOperator(
        hsq;
        mu = -0.7,
        U = 2.0,
        n = fill(0.4, 9),
        Delta = fill(0.5 + 0.0im, 9),
    )
    psi_id = Matrix{ComplexF64}(I, 18, 18)
    Jq = KPM.nambu_current_q(hsq, possq, qy; dir = 1, disp = dispsq)
    Jmq = KPM.nambu_current_q(hsq, possq, -qy; dir = 1, disp = dispsq)
    rh = KPM.rescale(opr; eps = 0.2)
    mu_none = KPM.kpm_2d(rh.H, Jq, Jmq, 64, 18, 18; psi_in = psi_id)
    odd_max = maximum(
        abs(mu_none[n, m]) for n in axes(mu_none, 1), m in axes(mu_none, 2) if isodd(m - n)
    )
    all_max = maximum(abs, mu_none)
    println(
        "moment parity premise: odd max=$(odd_max), all max=$(all_max), ratio=$(odd_max / all_max)",
    )
    @test odd_max < 1e-12 * all_max

    common =
        (; beta = 10.0, eta = 0.3, NC = 128, psi_in = psi_id, volume = 1.0, disp = dispsq)
    r_none = KPM.superfluid_stiffness(opr, possq, qy; common..., moment_parity = :NONE)
    r_even = KPM.superfluid_stiffness(opr, possq, qy; common..., moment_parity = :EVEN)
    @test isapprox(r_even.Pi_SC, r_none.Pi_SC; rtol = 1e-10)
    @test isapprox(r_even.Pi_N, r_none.Pi_N; rtol = 1e-10)
    @test isapprox(r_even.Ds_over_pi, r_none.Ds_over_pi; rtol = 1e-10)
end

@testset "moment_parity :EVEN guard (unitary chiral symmetry required)" begin
    # Hermitian complex hopping: random bond phases on the 3x3 torus.
    rng = Xoshiro(7)
    I_, J_, V_ = findnz(hsq)
    phases = Dict{Tuple{Int,Int},Float64}()
    hc = sparse(
        I_,
        J_,
        [
            V_[k] * cis(
                (I_[k] < J_[k] ? 1 : -1) * get!(phases, minmax(I_[k], J_[k]), randn(rng)),
            ) for k in eachindex(V_)
        ],
        9,
        9,
    )
    # Real odd-parity bond pairing on x bonds.
    Dodd = spzeros(ComplexF64, 9, 9)
    for k in eachindex(V_)
        dispsq(I_[k], J_[k])[1] == 1 || continue
        Dodd[I_[k], J_[k]] = 0.3
        Dodd[J_[k], I_[k]] = -0.3
    end
    real_delta = 0.45 .+ 0.1 .* randn(rng, 9)
    base = (; mu = -0.7, U = 2.0, n = fill(0.4, 9))
    psi_id = Matrix{ComplexF64}(I, 18, 18)
    common = (;
        beta = 10.0,
        eta = 0.15,
        omega = 0.3,
        NC = 128,
        psi_in = psi_id,
        volume = 1.0,
        disp = dispsq,
    )

    allowed = (
        KPM.BdGOperator(hsq; base..., D = Dodd, hole_convention = :conjugate),
        KPM.BdGOperator(
            hc;
            base...,
            Delta = cis(0.6) .* real_delta,
            hole_convention = :intervalley,
            assume_intervalley = true,
        ),
    )
    for op in allowed
        r_none = KPM.superfluid_stiffness(op, possq, qy; common..., moment_parity = :NONE)
        r_even = KPM.superfluid_stiffness(op, possq, qy; common..., moment_parity = :EVEN)
        @test isapprox(r_even.Pi_SC, r_none.Pi_SC; rtol = 1e-10)
        @test isapprox(r_even.Pi_N, r_none.Pi_N; rtol = 1e-10)
        @test isapprox(r_even.Ds_over_pi, r_none.Ds_over_pi; rtol = 1e-10)
    end

    refused = (
        KPM.BdGOperator(hc; base..., Delta = real_delta, hole_convention = :conjugate),
        KPM.BdGOperator(hsq; base..., Delta = [0.4cis(0.9i) for i = 1:9]),
        # Real mixed parity; the random onsite part breaks translations, which
        # would otherwise add an accidental chiral symmetry on this torus.
        KPM.BdGOperator(
            hsq;
            base...,
            D = Dodd + sparse(Diagonal(ComplexF64.(0.3 .* rand(rng, 9)))),
            hole_convention = :conjugate,
        ),
    )
    for op in refused
        # Premise: the odd moments are nonzero far above roundoff (~1e-16).
        Jq = KPM.nambu_current_q(
            sparse(op.h),
            possq,
            qy;
            disp = dispsq,
            hole_convention = op.hole_convention,
        )
        Jmq = KPM.nambu_current_q(
            sparse(op.h),
            possq,
            -qy;
            disp = dispsq,
            hole_convention = op.hole_convention,
        )
        mu = KPM.kpm_2d(KPM.rescale(op).H, Jq, Jmq, 32, 18, 18; psi_in = psi_id)
        odd_max = maximum(abs(mu[n, m]) for n = 1:32, m = 1:32 if isodd(n + m))
        @test odd_max > 1e-6 * maximum(abs, mu)
        @test_throws ArgumentError KPM.superfluid_stiffness(
            op,
            possq,
            qy;
            common...,
            moment_parity = :EVEN,
        )
    end
    @test_throws ArgumentError KPM.superfluid_stiffness(
        allowed[1],
        possq,
        qy;
        common...,
        moment_parity = :ODD,
    )

    # The accepted parity reaches both moment runs: with a few random probes
    # the dropped odd entries are nonzero noise, so the estimates differ.
    psi_few = KPM.random_phase_vectors(Xoshiro(1), 18, 2)
    r_none = KPM.superfluid_stiffness(
        allowed[1],
        possq,
        qy;
        common...,
        psi_in = psi_few,
        moment_parity = :NONE,
    )
    r_even = KPM.superfluid_stiffness(
        allowed[1],
        possq,
        qy;
        common...,
        psi_in = psi_few,
        moment_parity = :EVEN,
    )
    @test abs(r_even.Pi_SC - r_none.Pi_SC) > 1e-6 * abs(r_none.Pi_SC)
    @test abs(r_even.Pi_N - r_none.Pi_N) > 1e-6 * abs(r_none.Pi_N)

    # Symmetry broken at the 1e-9 level leaves odd moments of that size; the
    # roundoff-level guard must refuse these near misses.
    h3 = sparse([0.2 -1.0 -0.6; -1.0 -0.1 -0.7; -0.6 -0.7 0.45])
    pos3 = [0.0 0.0; 1.0 1.0; 2.0 0.0]
    base3 = (; mu = -0.35, U = 1.2, n = [0.3, 0.2, 0.5])
    near_misses = (
        KPM.BdGOperator(Matrix(h3); base3..., D = [0.5 5e-9 0; 0 0.2 0; 0 0 0.1]),
        KPM.BdGOperator(h3; base3..., Delta = [0.5, 0.3 + 2e-9im, 0.2]),
        KPM.BdGOperator(
            h3 + sparse([0.0 5e-9im 0; -5e-9im 0 0; 0 0 0]);
            base3...,
            hole_convention = :conjugate,
        ),
    )
    for op in near_misses
        @test_throws ArgumentError KPM.superfluid_stiffness(
            op,
            pos3,
            [0.0, 0.7];
            beta = 3.0,
            eta = 0.2,
            NC = 16,
            volume = 3.0,
            psi_in = Matrix{ComplexF64}(I, 6, 6),
            moment_parity = :EVEN,
        )
    end
end

@testset "volume and g_J prefactor routing" begin
    opd = KPM.BdGOperator(
        hsq;
        mu = -0.7,
        U = 2.0,
        n = fill(0.4, 9),
        Delta = fill(0.45 + 0.2im, 9),
    )
    psi_id = Matrix{ComplexF64}(I, 18, 18)
    common = (; beta = 10.0, eta = 0.3, NC = 64, psi_in = psi_id, disp = dispsq)
    r1 = KPM.superfluid_stiffness(opd, possq, qy; common..., volume = 1.0)
    r4 = KPM.superfluid_stiffness(opd, possq, qy; common..., volume = 4.0)
    rg = KPM.superfluid_stiffness(opd, possq, qy; common..., volume = 1.0, g_J = 2.0)
    @test r4.Pi_SC ≈ r1.Pi_SC / 4 atol=1e-14
    @test r4.Pi_N ≈ r1.Pi_N / 4 atol=1e-14
    @test r4.Ds_over_pi ≈ r1.Ds_over_pi / 4 atol=1e-14
    @test rg.Pi_SC ≈ 2 * r1.Pi_SC atol=1e-14
    @test rg.Ds_over_pi ≈ 2 * r1.Ds_over_pi atol=1e-14
end

@testset "superfluid_stiffness validates reconstruction inputs up front" begin
    opd = KPM.BdGOperator(hsq; mu = -0.7, U = 2.0, n = fill(0.4, 9), Delta = fill(0.45, 9))
    common = (; beta = 10.0, eta = 0.3, NC = 32, volume = 1.0, disp = dispsq)
    # The malformed psi_in is rejected before any moment run; seeing the
    # reconstruction message instead proves that validation comes first.
    bad_psi = zeros(ComplexF64, 3, 1)
    for (bad, msg) in (
        ((; eta = -0.1), "eta must be nonnegative"),
        ((; eta = 0.0, omega = 0.2), "eta=0 requires omega=0 and finite beta"),
        ((; volume = 0.0), "volume must be positive"),
        ((; beta = -1.0), "beta must be positive"),
    )
        err = try
            KPM.superfluid_stiffness(opd, possq, qy; common..., psi_in = bad_psi, bad...)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin(msg, err.msg)
    end

    # A supplied psi_in sets the probe count, so a stale NR is ignored.
    psi_id = Matrix{ComplexF64}(I, 18, 18)
    r_id = KPM.superfluid_stiffness(opd, possq, qy; common..., psi_in = psi_id)
    r_nr0 = KPM.superfluid_stiffness(opd, possq, qy; common..., psi_in = psi_id, NR = 0)
    @test r_nr0.Pi_SC == r_id.Pi_SC && r_nr0.NR == 18
    @test_throws ArgumentError KPM.superfluid_stiffness(opd, possq, qy; common..., NR = 0)
    # omega = ±Inf is the infinite-frequency limit; only NaN is rejected.
    r_inf =
        KPM.superfluid_stiffness(opd, possq, qy; common..., psi_in = psi_id, omega = Inf)
    @test r_inf.Pi_SC == 0 && r_inf.Pi_N == 0
    @test_throws ArgumentError KPM.superfluid_stiffness(
        opd,
        possq,
        qy;
        common...,
        omega = NaN,
    )
end

@testset "supplied probes: gross misnormalization rejected, weighted frames accepted" begin
    opd = KPM.BdGOperator(hsq; mu = -0.7, U = 2.0, n = fill(0.4, 9), Delta = fill(0.45, 9))
    gaussian = randn(Xoshiro(5), ComplexF64, 18, 4)   # E|ψ|² = NH, not 1
    common = (; beta = 10.0, eta = 0.3, NC = 32, volume = 1.0, disp = dispsq)
    @test_throws ArgumentError KPM.superfluid_stiffness(
        opd,
        possq,
        qy;
        common...,
        psi_in = gaussian,
    )
    @test_throws ArgumentError KPM.diamagnetic_term(
        opd,
        possq;
        beta = 10.0,
        NC = 32,
        volume = 1.0,
        disp = dispsq,
        psi_in = gaussian,
    )

    # Exact weighted frame: 2N Ψ Ψ' / NR = I with columns of norm² 1.5 and 0.5.
    psi_id = Matrix{ComplexF64}(I, 18, 18)
    frame = hcat(sqrt(1.5) * psi_id, sqrt(0.5) * psi_id)
    kw = (; common..., include_diamagnetic = true)
    r_id = KPM.superfluid_stiffness(opd, possq, qy; kw..., psi_in = psi_id)
    r_frame = KPM.superfluid_stiffness(opd, possq, qy; kw..., psi_in = frame)
    for key in (:Pi_SC, :Pi_N, :Dia_SC, :Dia_N, :Ds_over_pi_complete)
        @test r_frame[key] ≈ r_id[key] rtol=1e-12
    end
    dia(psi) = KPM.diamagnetic_term(
        opd,
        possq;
        beta = 10.0,
        NC = 32,
        volume = 1.0,
        disp = dispsq,
        psi_in = psi,
    )
    @test dia(frame) ≈ dia(psi_id) rtol=1e-12
end

@testset "stiffness blocking resolves through kpm_2d_blocking" begin
    opd = KPM.BdGOperator(
        hsq;
        mu = -0.7,
        U = 2.0,
        n = fill(0.4, 9),
        Delta = fill(0.45 + 0.2im, 9),
    )
    common = (;
        beta = 10.0,
        eta = 0.3,
        NC = 64,
        NR = 3,
        volume = 1.0,
        disp = dispsq,
        include_diamagnetic = true,
    )
    r_auto = KPM.superfluid_stiffness(opd, possq, qy; common...)
    r_small =
        KPM.superfluid_stiffness(opd, possq, qy; common..., arr_size = 2, right_block = 3)
    # Budget for exactly arr_size = 5 at right_block = 4: (5 + 4 + 3) blocks + 4×5 buffer.
    block = 18 * 3 * sizeof(ComplexF64)
    budget = 12block + 20sizeof(ComplexF64)
    r_budget = nothing
    log = mktemp() do path, io
        redirect_stdout(io) do
            r_budget = KPM.superfluid_stiffness(
                opd,
                possq,
                qy;
                common...,
                right_block = 4,
                workspace_bytes = budget,
                verbose = 1,
            )
        end
        flush(io)
        read(path, String)
    end
    # Both moment runs report the blocking they actually allocated.
    @test count(
        "kpm_2d blocking: arr_size=5, right_block=4, workspace=$budget bytes",
        log,
    ) == 2
    for r in (r_small, r_budget), key in (:Pi_SC, :Pi_N, :Ds_over_pi_complete)
        @test r[key] ≈ r_auto[key] rtol=1e-12
    end
    @test_throws ArgumentError KPM.superfluid_stiffness(
        opd,
        possq,
        qy;
        common...,
        workspace_bytes = 0,
    )
end

@testset "kpm_2d! parity zeroes skipped entries (overwrite contract)" begin
    opr = KPM.BdGOperator(
        hsq;
        mu = -0.7,
        U = 2.0,
        n = fill(0.4, 9),
        Delta = fill(0.5 + 0.0im, 9),
    )
    psi_id = Matrix{ComplexF64}(I, 18, 18)
    Jq = KPM.nambu_current_q(hsq, possq, qy; dir = 1, disp = dispsq)
    Jmq = KPM.nambu_current_q(hsq, possq, -qy; dir = 1, disp = dispsq)
    rh = KPM.rescale(opr; eps = 0.2)
    NCp = 8
    mu_pre = fill(one(ComplexF64), NCp, NCp)
    KPM.kpm_2d!(rh.H, Jq, Jmq, NCp, 18, 18, mu_pre, psi_id; moment_parity = :EVEN)
    for n in axes(mu_pre, 1), m in axes(mu_pre, 2)
        if isodd(m - n)
            @test mu_pre[n, m] == 0
        end
    end
end

@testset "convention-aware vertices (complex flux ring)" begin
    N = 4
    hf, posf, dispf = flux_ring_model(N; phi = 0.35)
    q0 = [0.0, 0.0]
    delta = 1e-6

    FD_singlet =
        (
            bdg_peierls_matrix(hf, posf, dispf, +delta; hole_convention = :singlet) -
            bdg_peierls_matrix(hf, posf, dispf, -delta; hole_convention = :singlet)
        ) / (2delta * im)
    J_singlet =
        KPM.nambu_current_q(hf, posf, q0; dir = 1, disp = dispf, hole_convention = :singlet)
    @test FD_singlet ≈ Matrix(J_singlet) atol=1e-7

    FD_intervalley =
        (
            bdg_peierls_matrix(hf, posf, dispf, +delta; hole_convention = :intervalley) -
            bdg_peierls_matrix(hf, posf, dispf, -delta; hole_convention = :intervalley)
        ) / (2delta * im)
    J_intervalley = KPM.nambu_current_q(
        hf,
        posf,
        q0;
        dir = 1,
        disp = dispf,
        hole_convention = :intervalley,
    )
    @test FD_intervalley ≈ Matrix(J_intervalley) atol=1e-7
    cross_convention_mismatch = maximum(abs.(FD_singlet .- Matrix(J_intervalley)))
    println("flux-ring vertex cross-convention mismatch=$(cross_convention_mismatch)")
    @test cross_convention_mismatch > 1e-3

    qx = [2pi / 4, 0.0]
    for convention in (:singlet, :intervalley)
        Jq = KPM.nambu_current_q(
            hf,
            posf,
            qx;
            dir = 1,
            disp = dispf,
            hole_convention = convention,
        )
        Jmq = KPM.nambu_current_q(
            hf,
            posf,
            -qx;
            dir = 1,
            disp = dispf,
            hole_convention = convention,
        )
        @test Matrix(Jq') ≈ -Matrix(Jmq) atol=1e-13
    end

    mu = -0.4
    U = fill(2.0, N)
    n = fill(0.9, N)
    Delta = fill(0.45 + 0.2im, N)
    op_s = KPM.BdGOperator(
        hf;
        mu = mu,
        U = U,
        n = n,
        Delta = Delta,
        hole_convention = :singlet,
    )
    psi_id = Matrix{ComplexF64}(I, 2N, 2N)
    # This longitudinal ring calculation checks only vertex/convention
    # consistency; it is not a physical transverse-stiffness claim.
    response =
        @test_logs (:warn, r"q has a longitudinal component") KPM.superfluid_stiffness(
            op_s,
            posf,
            qx;
            beta = 10.0,
            eta = 0.3,
            dir = 1,
            disp = dispf,
            NC = 256,
            psi_in = psi_id,
            volume = 1.0,
        )
    Jq_s =
        KPM.nambu_current_q(hf, posf, qx; dir = 1, disp = dispf, hole_convention = :singlet)
    Jmq_s = KPM.nambu_current_q(
        hf,
        posf,
        -qx;
        dir = 1,
        disp = dispf,
        hole_convention = :singlet,
    )
    Hd_s = bdg_matrix_singlet(hf, mu, U, n, Delta)
    Pi_SC_ed = ed_two_energy_response(
        Hd_s,
        Matrix(Jq_s),
        Matrix(Jmq_s);
        beta = 10.0,
        eta = 0.3,
        omega = 0.0,
        Ef = 0.0,
    )
    stiffness_relerr = abs(response.Pi_SC - Pi_SC_ed) / abs(Pi_SC_ed)
    println(
        "flux-ring singlet Pi_SC: ED=$(Pi_SC_ed), KPM=$(response.Pi_SC), relerr=$(stiffness_relerr)",
    )
    @test isapprox(response.Pi_SC, Pi_SC_ed; rtol = 0.05)
end

@testset "diamagnetic term vs ED" begin
    delta_field = fill(0.45 + 0.2im, 9)
    opd = KPM.BdGOperator(hsq; mu = -0.7, U = 2.0, n = fill(0.4, 9), Delta = delta_field)
    psi_id = Matrix{ComplexF64}(I, 18, 18)
    Dia_kpm = KPM.diamagnetic_term(
        opd,
        possq;
        disp = dispsq,
        beta = 10.0,
        NC = 256,
        psi_in = psi_id,
        volume = 1.0,
    )
    Dhat = KPM.nambu_diamagnetic(hsq, possq; disp = dispsq)
    Hd = bdg_matrix(hsq, -0.7, fill(2.0, 9), fill(0.4, 9), delta_field)
    Dia_ed = ed_diamagnetic(Hd, Matrix(Dhat); beta = 10.0)
    Dia_relerr = abs(Dia_kpm - Dia_ed) / abs(Dia_ed)
    println("diamagnetic term: ED=$(Dia_ed), KPM=$(Dia_kpm), relerr=$(Dia_relerr)")
    TOL_DIAMAGNETIC = 5e-3
    @test isapprox(Dia_kpm, Dia_ed; rtol = TOL_DIAMAGNETIC)

    @test Matrix(Dhat) ≈ Matrix(Dhat)' atol=1e-13
    Dhat_intervalley =
        KPM.nambu_diamagnetic(hsq, possq; disp = dispsq, hole_convention = :intervalley)
    @test Dhat == Dhat_intervalley

    hf, posf, dispf = flux_ring_model(4; phi = 0.35)
    Dhat_singlet = KPM.nambu_diamagnetic(hf, posf; disp = dispf, hole_convention = :singlet)
    Dhat_intervalley_flux =
        KPM.nambu_diamagnetic(hf, posf; disp = dispf, hole_convention = :intervalley)
    diamagnetic_convention_mismatch =
        maximum(abs, Matrix(Dhat_singlet - Dhat_intervalley_flux))
    println(
        "flux-ring diamagnetic cross-convention mismatch=$(diamagnetic_convention_mismatch)",
    )
    @test diamagnetic_convention_mismatch > 1e-3
end

@testset "normal-state Meissner consistency and complete stiffness vs free-energy curvature" begin
    beta = 10.0
    volume = 9.0
    g_J = 1.0
    delta_field = fill(0.45 + 0.2im, 9)
    zero_delta = zeros(ComplexF64, 9)
    density = fill(0.4, 9)
    interaction = fill(2.0, 9)
    opd = KPM.BdGOperator(hsq; mu = -0.7, U = interaction, n = density, Delta = delta_field)
    op0 = KPM.BdGOperator(hsq; mu = -0.7, U = interaction, n = density, Delta = zero_delta)
    psi_id = Matrix{ComplexF64}(I, 18, 18)
    r = KPM.superfluid_stiffness(
        opd,
        possq,
        qy;
        beta = beta,
        eta = 0.0,
        NC = 256,
        psi_in = psi_id,
        volume = volume,
        g_J = g_J,
        disp = dispsq,
        include_diamagnetic = true,
    )

    free_energy(Delta, A) = ed_bdg_free_energy(
        hsq,
        possq,
        dispsq,
        -0.7,
        interaction,
        density,
        Delta,
        A;
        q = qy,
        dir = 1,
        beta = beta,
    )
    function curvature(Delta, delta)
        return (
            free_energy(Delta, delta) - 2free_energy(Delta, 0.0) +
            free_energy(Delta, -delta)
        ) / delta^2
    end
    Fpp_SC = curvature(delta_field, 1e-3)
    Fpp_N = curvature(zero_delta, 1e-3)
    Fpp_SC_halfstep = curvature(delta_field, 5e-4)
    Fpp_N_halfstep = curvature(zero_delta, 5e-4)
    anchor = (2g_J / volume) * (Fpp_SC - Fpp_N)
    anchor_halfstep = (2g_J / volume) * (Fpp_SC_halfstep - Fpp_N_halfstep)
    stiffness_relerr = abs(r.Ds_over_pi_complete - anchor) / abs(anchor)

    println("free-energy curvatures delta=1e-3: SC=$(Fpp_SC), N=$(Fpp_N), anchor=$(anchor)")
    println(
        "free-energy curvatures delta=5e-4: SC=$(Fpp_SC_halfstep), N=$(Fpp_N_halfstep), anchor=$(anchor_halfstep)",
    )
    println(
        "complete stiffness: curvature anchor=$(anchor), KPM=$(r.Ds_over_pi_complete), relerr=$(stiffness_relerr)",
    )
    println(
        "paramagnetic-only stiffness=$(r.Ds_over_pi), diamagnetic correction=$(r.Dia_SC - r.Dia_N)",
    )
    TOL_CURVATURE = 2e-2
    @test isapprox(r.Ds_over_pi_complete, anchor; rtol = TOL_CURVATURE)
    @test abs(r.Ds_over_pi_complete - r.Ds_over_pi) > 1e-4

    normal_kernel = r.Dia_N - real(r.Pi_N)
    println(
        "normal-state Meissner check: Dia_N=$(r.Dia_N), Re(Pi_N)=$(real(r.Pi_N)), K_N=$(normal_kernel)",
    )

    r0 = KPM.superfluid_stiffness(
        op0,
        possq,
        qy;
        beta = beta,
        eta = 0.0,
        NC = 256,
        psi_in = psi_id,
        volume = volume,
        g_J = g_J,
        disp = dispsq,
        include_diamagnetic = true,
    )
    println(
        "zero-gap complete stiffness=$(r0.Ds_over_pi_complete), paramagnetic=$(r0.Ds_over_pi), diamagnetic correction=$(r0.Dia_SC - r0.Dia_N)",
    )
    @test abs(r0.Ds_over_pi_complete) < 1e-10
end
