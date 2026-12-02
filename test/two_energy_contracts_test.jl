# Guard boundaries and the TwoEnergyNodes cache contract of two_energy_response,
# each value checked against a reference that does not use the reconstruction.
using Test
using LinearAlgebra
using Logging
using Random
using QuadGK
using KPM

isdefined(@__MODULE__, :EDReference) || include("ed_reference.jl")
using .EDReference: ed_two_energy_response

# A moment table that counts its element reads.
struct TECountingTable <: AbstractMatrix{ComplexF64}
    data::Matrix{ComplexF64}
    reads::Base.RefValue{Int}
end
Base.size(m::TECountingTable) = size(m.data)
Base.getindex(m::TECountingTable, i::Int, j::Int) = (m.reads[] += 1; m.data[i, j])

# The message of the ArgumentError thrown by f(), or "" if f() returns.
function te_argument_error(f)
    try
        f()
    catch e
        e isa ArgumentError && return e.msg
        rethrow()
    end
    return ""
end

# mu_tilde[n+1, m+1] = mu[n+1, m+1] g_n g_m h_n h_m on the leading NC × NC block
te_improved(mu, NC, kernel) = [
    mu[n+1, m+1] * kernel(n, NC) * kernel(m, NC) * (n == 0 ? 1 : 2) * (m == 0 ? 1 : 2)
    for n = 0:(NC-1), m = 0:(NC-1)
]

te_scale(mu_t, a; NH, volume, g_J) = g_J * NH / (volume * a) * sum(abs, mu_t)

# Static reference: Gauss–Chebyshev in both energies against the Fermi divided
# difference -(β/4) sinhc(βΔE/2) / (cosh(u_P/2) cosh(u_Q/2)), with ΔE from the
# sine product so that the diagonal is exact. Valid for βa up to a few hundred.
function te_static_reference(mu_t, a, b; beta, Ef, NH, volume, g_J, N, eta = 0.0)
    @assert eta == 0
    sinhc(z) = abs(z) < 1e-4 ? 1 + z^2 / 6 : sinh(z) / z
    NC = size(mu_t, 1)
    θ = (2 .* (1:N) .- 1) .* (π / 2N)
    C = cos.((0:(NC-1)) .* θ')
    Γ = transpose(C) * mu_t * C
    u = beta .* (a .* cos.(θ) .+ b .- Ef)
    acc = zero(ComplexF64)
    for Q = 1:N, P = 1:N
        ΔE = -2a * sin((θ[P] + θ[Q]) / 2) * sin((θ[P] - θ[Q]) / 2)
        acc +=
            Γ[P, Q] *
            (-(beta / 4) * sinhc(beta * ΔE / 2) / (cosh(u[P] / 2) * cosh(u[Q] / 2)))
    end
    return g_J * NH / (volume * N^2) * acc
end

te_fermi(beta, Ef) =
    if isinf(beta)
        (E -> E < Ef ? 1.0 : (E > Ef ? 0.0 : 0.5))
    else
        (E -> 1 / (exp(beta * (E - Ef)) + 1))
    end

# Dynamic reference: the node sum on hand-written cospi nodes (exact zero at odd
# Np) with an explicitly written occupation function.
function te_node_sum(
    mu_t,
    a,
    b;
    beta,
    Ef,
    eta,
    omega = 0.0,
    NH,
    volume,
    g_J,
    Np,
    diagonal = true,
)
    occupation = te_fermi(beta, Ef)
    NC = size(mu_t, 1)
    x = [cospi((2k - 1) / (2Np)) for k = 1:Np]
    C = [cos(n * acos(x[k])) for n = 0:(NC-1), k = 1:Np]
    Γ = transpose(C) * mu_t * C
    E = a .* x .+ b
    f = occupation.(E)
    acc = zero(ComplexF64)
    for Q = 1:Np, P = 1:Np
        P == Q && !diagonal && continue
        acc += Γ[P, Q] * (f[P] - f[Q]) / (omega + E[P] - E[Q] + im * eta)
    end
    return g_J * NH / (volume * Np^2) * acc
end

# S_p alone: a table whose only improved anti-diagonal sum is P_p = 1, unit kernel
function te_isolated(p, NC; a, b, beta, Ef)
    m = zeros(NC, NC)
    n = min(NC - 1, p)
    m[n+1, p-n+1] = 1 / ((n == 0 ? 1 : 2) * (p - n == 0 ? 1 : 2))
    Π = KPM.two_energy_response(
        m,
        a;
        b = b,
        beta = beta,
        eta = 0.0,
        Ef = Ef,
        NH = 1,
        volume = 1.0,
        kernel = (k, K) -> 1.0,
    )
    return real(Π) * a
end

# T = 0 limit of S_p at an interior Fermi angle θF = acos(xF), in closed form
function te_step_tail(p, θF)
    p == 0 && return -0.5
    I = isodd(p) ? (π - θF) / π : 0.0
    for k = (isodd(p) ? 2 : 1):2:(p-1)
        I -= 2 / π * sin(k * θF) / k
    end
    return (isodd(p) ? 0.5 : -0.5) - I
end

# S_p with Ef on the exact lower band edge, integrated in t = √βa (π - θ)
function te_cold_edge(p, βa)
    g(t) =
        sin(p * t / sqrt(βa)) / sin(t / sqrt(βa)) / (exp(2βa * sin(t / (2sqrt(βa)))^2) + 1)
    I = quadgk(g, 0, 1, 3, 6, 12, 24, 48; rtol = 1e-15)[1] / (π * sqrt(βa))
    return -(-1)^p / 4 - (-1)^(p - 1) * I
end

const TE_N = 12
const TE_MU = randn(Xoshiro(20261201), ComplexF64, TE_N, TE_N)
const TE_A, TE_B, TE_NH, TE_V, TE_GJ = 1.7, -0.3, 5, 2.1, 1.3
const TE_SYS = (NH = TE_NH, volume = TE_V, g_J = TE_GJ)

@testset "static beta*a guard: boundary values and rejection order" begin
    # the cap is accepted and accurate: interior Fermi level against the T = 0
    # closed form (finite-β correction ~1e-26 here), exact lower edge against
    # quadrature
    for βa in (prevfloat(1e13), 1e13)
        for xF in (0.37, -0.81, 0.0)
            err = maximum(
                abs(
                    te_isolated(p, 9; a = 1.0, b = 0.0, beta = βa, Ef = xF) -
                    te_step_tail(p, acos(xF)),
                ) for p = 0:16
            )
            @test err < 1e-13
        end
        err = maximum(
            abs(
                te_isolated(p, 3; a = 1.0, b = 0.0, beta = βa, Ef = -1.0) -
                te_cold_edge(p, βa),
            ) for p = 1:4
        )
        @test err < 1e-13
    end

    # the guard is on the product: beta far above 1e13 is fine at small a, and
    # beta far below it is rejected at large a (dyadic a keeps the products exact)
    a_small = 2.0^-10
    err = maximum(
        abs(
            te_isolated(
                p,
                4;
                a = a_small,
                b = 0.25,
                beta = 1e13 / a_small,
                Ef = 0.25 + 0.375 * a_small,
            ) - te_step_tail(p, acos(0.375)),
        ) for p = 0:6
    )
    @test err < 1e-13
    cap_message = "the static case needs beta*a <= 1.0e13"
    @test contains(
        te_argument_error(
            () -> te_isolated(
                3,
                4;
                a = 2.0^10,
                b = 0.3,
                beta = nextfloat(1e13) / 2.0^10,
                Ef = 0.3,
            ),
        ),
        cap_message,
    )

    # the first value above the cap throws in the raw and cached methods
    above = (beta = nextfloat(1e13), eta = 0.0, Ef = 0.1, volume = 1.0)
    @test contains(
        te_argument_error(() -> KPM.two_energy_response(TE_MU, 1.0; above..., NH = TE_NH)),
        cap_message,
    )
    nodes1 = KPM.two_energy_nodes(TE_MU, 1.0; NH = TE_NH)
    @test contains(
        te_argument_error(() -> KPM.two_energy_response(nodes1; above...)),
        cap_message,
    )

    # typed method at the cap: a table whose only moment is mu[1,1] gives
    # Pi = g_J NH / (volume a) S_0 mu[1,1] with S_0 = (g(1) - g(-1)) / 2. An
    # interior Fermi level gives S_0 = -1/2; a Fermi level 2^-40 above the lower
    # edge gives S_0 = -1 / (2 (exp(-beta 2^-40) + 1)), which depends on beta.
    mu00 = 0.7 - 0.4im
    single = zeros(ComplexF64, 3, 3)
    single[1, 1] = mu00
    a_t, b_t = 2.0, 0.25
    typed = KPM.ConductivityMoments(single, a_t, b_t, TE_NH, 1)
    beta_cap = 1e13 / a_t
    prefactor = TE_GJ * TE_NH / (TE_V * a_t)
    typed_kw = (eta = 0.0, volume = TE_V, g_J = TE_GJ, kernel = (k, K) -> 1.0)
    for (Ef, S0) in (
        (b_t + 0.375 * a_t, -0.5),
        (b_t - a_t + 2.0^-40, -0.5 / (exp(-beta_cap * 2.0^-40) + 1)),
    )
        Π = KPM.two_energy_response(typed; typed_kw..., beta = beta_cap, Ef = Ef)
        @test abs(Π - prefactor * S0 * mu00) < 1e-13 * prefactor * abs(mu00)
        @test contains(
            te_argument_error(
                () -> KPM.two_energy_response(
                    typed;
                    typed_kw...,
                    beta = nextfloat(beta_cap),
                    Ef = Ef,
                ),
            ),
            cap_message,
        )
    end

    # the raw method rejects bad reconstruction arguments before it reads the
    # moments
    table = TECountingTable(copy(TE_MU), Ref(0))
    for (bad, message) in (
        ((beta = nextfloat(1e13), eta = 0.0), cap_message),
        ((beta = Inf, eta = 0.0), "eta=0 requires omega=0 and finite beta"),
        ((beta = 2.0, eta = 0.0, omega = 0.1), "eta=0 requires omega=0 and finite beta"),
        ((beta = 2.0, eta = -1.0), "eta must be nonnegative"),
        ((beta = 2.0, eta = 0.1, volume = 0.0), "volume must be positive"),
    )
        @test contains(
            te_argument_error(
                () -> KPM.two_energy_response(table, 1.0; NH = 1, volume = 1.0, bad...),
            ),
            message,
        )
    end
    @test table.reads[] == 0
    KPM.two_energy_response(table, 1.0; NH = 1, volume = 1.0, beta = 1e13, eta = 0.0)
    @test table.reads[] > 0

    # the cap does not apply for eta > 0
    mt = te_improved(TE_MU, TE_N, KPM.JacksonKernel)
    hot = (beta = 1e14, eta = 0.2, omega = 0.1, Ef = TE_A * 0.37 + TE_B)
    nodes = KPM.two_energy_nodes(TE_MU, TE_A; b = TE_B, NH = TE_NH)
    ref = te_node_sum(mt, TE_A, TE_B; hot..., TE_SYS..., Np = 2TE_N)
    @test isapprox(
        KPM.two_energy_response(nodes; hot..., volume = TE_V, g_J = TE_GJ),
        ref;
        rtol = 1e-12,
    )
end

@testset "eta == 0 selects the static case; resolved eta -> 0 approaches it" begin
    mt = te_improved(TE_MU, TE_N, KPM.JacksonKernel)
    nodes = KPM.two_energy_nodes(TE_MU, TE_A; b = TE_B, NH = TE_NH)
    kw = (beta = 9.0 / TE_A, Ef = TE_A * 0.37 + TE_B, volume = TE_V, g_J = TE_GJ)
    scale = te_scale(mt, TE_A; TE_SYS...)
    ref160 = te_static_reference(mt, TE_A, TE_B; kw..., NH = TE_NH, N = 160)
    ref240 = te_static_reference(mt, TE_A, TE_B; kw..., NH = TE_NH, N = 240)
    @test abs(ref160 - ref240) < 1e-14 * scale

    static = KPM.two_energy_response(nodes; kw..., eta = 0.0)
    @test abs(static - ref240) < 1e-13 * scale
    for zero_eta in (0.0, -0.0, 0, big"1e-400")
        @test KPM.two_energy_response(nodes; kw..., eta = zero_eta) == static
        raw = KPM.two_energy_response(
            TE_MU,
            TE_A;
            b = TE_B,
            NH = TE_NH,
            kw...,
            eta = zero_eta,
        )
        @test abs(raw - ref240) < 1e-13 * scale
    end

    # a tiny positive eta is the node sum, whose diagonal terms vanish
    offdiag = te_node_sum(
        mt,
        TE_A,
        TE_B;
        beta = kw.beta,
        Ef = kw.Ef,
        eta = 0.0,
        omega = 0.0,
        TE_SYS...,
        Np = 2TE_N,
        diagonal = false,
    )
    @test isapprox(
        KPM.two_energy_response(nodes; kw..., eta = 1e-20),
        offdiag;
        rtol = 1e-12,
    )

    # with eta resolved by the grid the broadened response approaches the static
    # value. Constant polynomial (Gamma ≡ 1): each value is checked against the
    # node sum on the same grid, and the narrowest one is 0.0084 scale from the
    # static reference
    unit = (k, K) -> 1.0
    mu_const = ComplexF64[1 0; 0 0]
    mt_const = te_improved(mu_const, 2, unit)
    scale_const = te_scale(mt_const, TE_A; TE_SYS...)
    ref_const = te_static_reference(mt_const, TE_A, TE_B; kw..., NH = TE_NH, N = 240)
    Np = 512
    fine =
        KPM.two_energy_nodes(mu_const, TE_A; b = TE_B, NH = TE_NH, kernel = unit, Np = Np)
    for eta_a in (0.16, 0.08, 0.04, 0.02)
        Π = KPM.two_energy_response(fine; kw..., eta = eta_a * TE_A)
        ref = te_node_sum(
            mt_const,
            TE_A,
            TE_B;
            kw...,
            eta = eta_a * TE_A,
            NH = TE_NH,
            Np = Np,
        )
        @test isapprox(Π, ref; rtol = 1e-12)
        eta_a == 0.02 && @test abs(Π - ref_const) < 0.01 * scale_const
    end
end

@testset "beta = Inf is the step with f(Ef) = 1/2 for eta > 0" begin
    # f(Ef) = 1/2 on a hand-built cache whose middle node energy is exactly Ef:
    # with x = (-1/2, 0, 1/2), a = 1, b = Ef = 0, occupations (1, 1/2, 0), the
    # two nonzero Gamma entries give
    # Pi = (g_J NH / (volume 9)) [(1/2 - 1) / (omega + 1/2 + i eta)
    #                             + 2i (1/2 - 0) / (omega - 1/2 + i eta)]
    Gamma = zeros(ComplexF64, 3, 3)
    Gamma[2, 1] = 1
    Gamma[2, 3] = 2im
    hand = KPM.TwoEnergyNodes(Gamma, [-0.5, 0.0, 0.5], zeros(ComplexF64, 3), 1.0, 0.0, 1)
    η, ω = 0.2, 0.3
    expected =
        TE_GJ / (TE_V * 9) *
        ((0.5 - 1) / (ω + 0.5 + im * η) + 2im * 0.5 / (ω - 0.5 + im * η))
    hand_kw = (eta = η, omega = ω, Ef = 0.0, volume = TE_V, g_J = TE_GJ)
    @test isapprox(
        KPM.two_energy_response(hand; hand_kw..., beta = Inf),
        expected;
        rtol = 1e-14,
    )

    # builder grid: Ef between nodes, the step against the explicit node sum and
    # against a finite beta at which every occupation already rounds to 0 or 1
    Np = 25
    mt = te_improved(TE_MU, TE_N, KPM.JacksonKernel)
    nodes = KPM.two_energy_nodes(TE_MU, TE_A; b = TE_B, NH = TE_NH, Np = Np)
    @test abs(nodes.x[13]) < 1e-15
    # nearest nodes: 0.0032 away in energy for xF = 0.37, 0.085 for xF = 0.05
    for Ef in (TE_A * 0.37 + TE_B, TE_A * 0.05 + TE_B)
        kw = (eta = 0.2, omega = 0.3, Ef = Ef, volume = TE_V, g_J = TE_GJ)
        cold = KPM.two_energy_response(nodes; kw..., beta = Inf)
        @test cold == KPM.two_energy_response(nodes; kw..., beta = 1e6)
        ref = te_node_sum(mt, TE_A, TE_B; kw..., beta = Inf, NH = TE_NH, Np = Np)
        @test isapprox(cold, ref; rtol = 1e-12)
    end
    message = "eta=0 requires omega=0 and finite beta"
    @test contains(
        te_argument_error(
            () -> KPM.two_energy_response(nodes; beta = Inf, eta = 0.0, volume = 1.0),
        ),
        message,
    )
    @test contains(
        te_argument_error(
            () -> KPM.two_energy_response(
                TE_MU,
                TE_A;
                NH = TE_NH,
                beta = Inf,
                eta = 0.0,
                volume = 1.0,
            ),
        ),
        message,
    )
end

@testset "NC truncation, clamp, and default Np" begin
    static_kw =
        (beta = 9.0 / TE_A, eta = 0.0, Ef = TE_A * 0.37 + TE_B, volume = TE_V, g_J = TE_GJ)
    dyn_kw = (
        beta = 9.0 / TE_A,
        eta = 0.1,
        omega = 0.05,
        Ef = TE_A * 0.37 + TE_B,
        volume = TE_V,
        g_J = TE_GJ,
    )
    raw(; kw...) = KPM.two_energy_response(TE_MU, TE_A; b = TE_B, NH = TE_NH, kw...)

    # at and below the table size: no warning, kernel at the requested order
    for NC in (2, TE_N - 1, TE_N)
        mt = te_improved(TE_MU, NC, KPM.JacksonKernel)
        ref = te_static_reference(mt, TE_A, TE_B; static_kw..., NH = TE_NH, N = 240)
        static = @test_logs min_level = Logging.Warn raw(; static_kw..., NC = NC)
        @test abs(static - ref) < 1e-13 * te_scale(mt, TE_A; TE_SYS...)
        dyn = @test_logs min_level = Logging.Warn raw(; dyn_kw..., NC = NC)
        @test isapprox(
            dyn,
            te_node_sum(mt, TE_A, TE_B; dyn_kw..., NH = TE_NH, Np = 2NC);
            rtol = 1e-12,
        )
    end
    order_message = "NC must be at least 2"
    @test contains(te_argument_error(() -> raw(; static_kw..., NC = 1)), order_message)
    @test contains(te_argument_error(() -> raw(; dyn_kw..., NC = 1)), order_message)
    @test contains(
        te_argument_error(() -> KPM.two_energy_nodes(TE_MU, TE_A; NH = TE_NH, NC = 1)),
        order_message,
    )

    # above it: one warning, the full table, and the default Np = 2 × requested NC
    warning = (:warn, r"NC=13 exceeds the number of moments; decreased to 12")
    mt = te_improved(TE_MU, TE_N, KPM.JacksonKernel)
    static = @test_logs warning min_level = Logging.Warn raw(; static_kw..., NC = TE_N + 1)
    ref = te_static_reference(mt, TE_A, TE_B; static_kw..., NH = TE_NH, N = 240)
    @test abs(static - ref) < 1e-13 * te_scale(mt, TE_A; TE_SYS...)
    dyn = @test_logs warning min_level = Logging.Warn raw(; dyn_kw..., NC = TE_N + 1)
    nodes = @test_logs warning min_level = Logging.Warn KPM.two_energy_nodes(
        TE_MU,
        TE_A;
        b = TE_B,
        NH = TE_NH,
        NC = TE_N + 1,
    )
    @test length(nodes.x) == 2(TE_N + 1)
    ref = te_node_sum(mt, TE_A, TE_B; dyn_kw..., NH = TE_NH, Np = 2(TE_N + 1))
    @test isapprox(dyn, ref; rtol = 1e-12)
    for Np_other in (2TE_N, 2TE_N + 1)  # the grid 2 × clamped NC would give, and its neighbour
        other = te_node_sum(mt, TE_A, TE_B; dyn_kw..., NH = TE_NH, Np = Np_other)
        @test abs(dyn - other) > 1e-6 * abs(ref)
    end
end

@testset "TwoEnergyNodes cache contract" begin
    configs = (
        (kernel = KPM.JacksonKernel, NC = TE_N, Np = 2TE_N, Ef_step = TE_A * 0.37 + TE_B),
        (kernel = KPM.LorentzKernels(3.0), NC = 9, Np = 31, Ef_step = TE_A * 0.05 + TE_B),
    )
    for c in configs
        build =
            mu -> KPM.two_energy_nodes(
                mu,
                TE_A;
                b = TE_B,
                NH = TE_NH,
                kernel = c.kernel,
                NC = c.NC,
                Np = c.Np,
            )
        raw(; kw...) = KPM.two_energy_response(
            TE_MU,
            TE_A;
            b = TE_B,
            NH = TE_NH,
            kernel = c.kernel,
            NC = c.NC,
            Np = c.Np,
            kw...,
        )
        nodes = build(TE_MU)
        snapshot = deepcopy(nodes)
        mt = te_improved(TE_MU, c.NC, c.kernel)
        scale = te_scale(mt, TE_A; TE_SYS...)
        sys = (volume = TE_V, g_J = TE_GJ)

        static_sweep = [
            (beta = βa / TE_A, eta = 0.0, Ef = TE_A * xF + TE_B) for βa in (6.0, 14.0)
            for xF in (0.37, -0.81, 1.1)
        ]
        dynamic_sweep = [
            (beta = 3.0, eta = 0.2, omega = 0.0, Ef = c.Ef_step),
            (beta = 3.0, eta = 0.05, omega = 0.7, Ef = TE_A * -0.6 + TE_B),
            (beta = Inf, eta = 0.3, omega = -0.4, Ef = c.Ef_step),
            (beta = 30.0, eta = 0.1, omega = 0.2, Ef = TE_A * 0.9 + TE_B),
        ]
        results = ComplexF64[]
        for kw in static_sweep
            cached = KPM.two_energy_response(nodes; kw..., sys...)
            ref = te_static_reference(mt, TE_A, TE_B; kw..., TE_SYS..., N = 240)
            @test abs(cached - ref) < 1e-13 * scale
            @test abs(raw(; kw..., sys...) - ref) < 1e-13 * scale
            push!(results, cached)
        end
        for kw in dynamic_sweep
            cached = KPM.two_energy_response(nodes; kw..., sys...)
            ref = te_node_sum(mt, TE_A, TE_B; kw..., TE_SYS..., Np = c.Np)
            @test isapprox(cached, ref; rtol = 1e-12)
            @test isapprox(raw(; kw..., sys...), ref; rtol = 1e-12)
            push!(results, cached)
        end

        # evaluation leaves the cache untouched and does not depend on order
        @test (nodes.Gamma, nodes.x, nodes.P, nodes.a, nodes.b, nodes.NH) ==
              (snapshot.Gamma, snapshot.x, snapshot.P, snapshot.a, snapshot.b, snapshot.NH)
        sweep = [static_sweep; dynamic_sweep]
        reversed = [KPM.two_energy_response(nodes; kw..., sys...) for kw in reverse(sweep)]
        @test reverse(reversed) == results

        # the cache owns its data: overwriting the moments afterwards changes nothing
        mu_copy = copy(TE_MU)
        nodes_copy = build(mu_copy)
        before = [KPM.two_energy_response(nodes_copy; kw..., sys...) for kw in sweep]
        fill!(mu_copy, NaN)
        @test [KPM.two_energy_response(nodes_copy; kw..., sys...) for kw in sweep] == before

        # field contract: P independent of Np, ascending Gauss–Chebyshev x, and
        # Gamma[P,Q] = sum_{n,m} T_n(x_P) mu_tilde[n+1,m+1] T_m(x_Q) (row node ↔ first index)
        P7 = KPM.two_energy_nodes(
            TE_MU,
            TE_A;
            b = TE_B,
            NH = TE_NH,
            kernel = c.kernel,
            NC = c.NC,
            Np = 7,
        ).P
        @test isapprox(P7, nodes.P; atol = 1e-14 * sum(abs, mt))
        @test issorted(nodes.x)
        @test isapprox(
            nodes.x,
            sort([cospi((2k - 1) / (2c.Np)) for k = 1:c.Np]);
            atol = 1e-15,
        )
        T = [cos(n * acos(x)) for x in nodes.x, n = 0:(c.NC-1)]
        Γ = [
            sum(T[P, n] * mt[n, m] * T[Q, m] for n = 1:c.NC, m = 1:c.NC) for
            P = 1:c.Np, Q = 1:c.Np
        ]
        @test isapprox(nodes.Gamma, Γ; atol = 1e-13 * sum(abs, mt))
        @test (nodes.a, nodes.b, nodes.NH) == (TE_A, TE_B, TE_NH)

        # a reconstruction parameter cannot be passed to the cached method
        for bad in (
            (; NC = 8),
            (; Np = 30),
            (; kernel = KPM.JacksonKernel),
            (; b = 0.1),
            (; NH = 5),
            (; a = 1.0),
        )
            @test_throws MethodError KPM.two_energy_response(
                nodes;
                dynamic_sweep[1]...,
                sys...,
                bad...,
            )
        end

        # the static case reads only P, a, b, NH; the dynamic case checks Gamma
        # against x on every call
        broken = deepcopy(nodes)
        resize!(broken.x, c.Np - 1)
        @test KPM.two_energy_response(broken; static_sweep[1]..., sys...) == results[1]
        @test contains(
            te_argument_error(
                () -> KPM.two_energy_response(broken; dynamic_sweep[1]..., sys...),
            ),
            "does not match $(c.Np - 1) nodes",
        )
    end
end

@testset "node sum equals the Lehmann sum on a node spectrum" begin
    # H_norm with the D Gauss–Chebyshev nodes as spectrum, identity kernel and
    # NC = Np = D: discrete orthogonality makes the node sum exact
    D = 9
    rng = Xoshiro(20261202)
    Q = Matrix(qr(randn(rng, ComplexF64, D, D)).Q)
    a, b = 1.3, 0.4
    Hn = Q * Diagonal([cospi((2k - 1) / (2D)) for k = 1:D]) * Q'
    Hn = (Hn + Hn') / 2
    H = a * Hn + b * I
    Jl = randn(rng, ComplexF64, D, D)
    Jr = randn(rng, ComplexF64, D, D)
    psi = Matrix{ComplexF64}(I, D, D)
    mu = KPM.kpm_2d(Hn, Jl, Jr, D, D, D; psi_in_l = psi, psi_in_r = psi)
    nodes = KPM.two_energy_nodes(mu, a; b = b, NH = D, kernel = (k, K) -> 1.0, Np = D)
    # Ef kept off the eigenvalues for beta = Inf
    for (beta, eta, omega, Ef) in (
        (4.0, 0.3, 0.0, 0.5),
        (4.0, 0.05, 0.7, 0.1),
        (Inf, 0.2, -0.4, 0.45),
        (30.0, 1e-3, 0.2, 1.0),
    )
        Π = KPM.two_energy_response(
            nodes;
            beta = beta,
            eta = eta,
            omega = omega,
            Ef = Ef,
            volume = 1.0,
        )
        ed = ed_two_energy_response(
            H,
            Jl,
            Jr;
            beta = beta,
            eta = eta,
            omega = omega,
            Ef = Ef,
        )
        @test isapprox(Π, ed; rtol = 1e-12)
    end
end
