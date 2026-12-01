using Test
using LinearAlgebra
using SparseArrays
using Random
using QuadGK
using Logging
using KPM

include("ed_reference.jl")
using .EDReference

# Units and normalization of the KPM Kubo–Bastin conductivity, validated
# against exact diagonalization on the Haldane model (Chern insulator):
#  - Hall channel, Fermi level in the gap: exact η-free ED reference (TKNN),
#    KPM must give the quantized σ_xy = C e²/h.
#  - Longitudinal channel, Fermi level in the band: ED with Lorentzian
#    broadening of both δ(ε-H) and G(ε), matched to the KPM Lorentz kernel.
#
# The trace is evaluated deterministically (identity probe matrix), so the
# only KPM errors are kernel broadening and quadrature — no stochastic noise.

t2 = 0.2      # gap 6√3 t2 ≈ 2.1 — large, so modest NC resolves it
H, Jx, Jy, area = haldane_model(6, 6; t = 1.0, t2 = t2, ϕ = π/2, m = 0.0)
D = size(H, 1)

a, b, H_norm = KPM.normalizeH(H; center = true)
NC = 96
psi = Matrix{ComplexF64}(I, D, D)          # full deterministic trace
mu2D_xy = KPM.kpm_2d(H_norm, Jx, Jy, NC, D, D; psi_in = psi)
mu2D_xx = KPM.kpm_2d(H_norm, Jx, Jx, NC, D, D; psi_in = psi)

@testset "quantum Hall: σ_xy quantized and matches ED (units pinned)" begin
    # independent sign anchor: Fukui–Hatsugai–Suzuki Berry flux of the same
    # model's Bloch Hamiltonian — wavefunction overlaps only, no velocity
    # operators, so a simultaneous sign error in the ED and KPM Kubo formulas
    # cannot fool it. TKNN: σ_xy = +C e²/h.
    C_fhs = chern_number_fhs(haldane_bloch(; t = 1.0, t2 = t2, ϕ = π/2, m = 0.0); Nk = 30)
    C = round(C_fhs)
    @test abs(C) == 1
    @test C_fhs ≈ C atol = 1e-10

    # exact ED reference: quantized to the FHS Chern number, including sign
    σxy_ed = ed_hall_conductivity_T0(H, Jx, Jy, area; Ef = 0.0)
    @test abs(σxy_ed - C) < 0.02

    # the two independent ED routines agree in the gap
    @test ed_kubo_bastin(H, Jx, Jy, area; Ef = 0.0, eta = 0.01) ≈ σxy_ed atol = 1e-2
    @test ed_kubo_bastin_broadened(H, Jx, Jy, area; Ef = 0.0, eta = 0.05) ≈ σxy_ed atol =
        1e-2

    # KPM Kubo–Bastin in e²/h units: quantized, correct sign, matches ED
    σxy_kpm = KPM.kubo_bastin_cond(mu2D_xy, a, 0.0; b = b, NH = D, area = area)
    @test σxy_kpm ≈ σxy_ed atol = 0.03
    @test σxy_kpm ≈ C atol = 0.05

    # finite temperature deep in the gap changes nothing (T ≪ gap)
    σxy_T = KPM.kubo_bastin_cond(mu2D_xy, a, 0.0; b = b, NH = D, area = area, beta = 50.0)
    @test σxy_T ≈ σxy_kpm atol = 0.01
end

@testset "shifted spectrum: center shift b flows through the Kubo–Bastin chain" begin
    # same Chern insulator, spectrum rigidly shifted: b ≈ shift, and the
    # Fermi function argument f(a x + b) plus x_F = (Ef - b)/a must all be
    # exercised for the plateau to survive at Ef = shift
    shift = 2.5
    Hs = H + shift * sparse(I, D, D)
    as, bs, Hs_norm = KPM.normalizeH(Hs; center = true)
    @test abs(bs - shift) < 0.05

    mu_s = KPM.kpm_2d(Hs_norm, Jx, Jy, NC, D, D; psi_in = psi)
    σxy_s = KPM.kubo_bastin_cond(mu_s, as, shift; b = bs, NH = D, area = area)
    σxy_ed = ed_hall_conductivity_T0(H, Jx, Jy, area; Ef = 0.0)
    @test σxy_s ≈ σxy_ed atol = 0.03
end

@testset "trivial phase: KPM tracks the exact (non-quantized) ED value" begin
    # m > 3√3 t2 sinϕ puts the model in the C = 0 phase. At this small size
    # the gap is only ≈ 0.56, so σ_xy carries visible finite-size corrections
    # (≈ -0.11 e²/h, not exactly 0) — KPM must reproduce the exact ED value,
    # not the idealized thermodynamic-limit one.
    Ht, Jxt, Jyt, areat = haldane_model(6, 6; t = 1.0, t2 = t2, ϕ = π/2, m = 1.6)
    σxy_ed = ed_hall_conductivity_T0(Ht, Jxt, Jyt, areat; Ef = 0.0)
    @test abs(σxy_ed) < 0.2   # clearly not ±1

    at, bt, Ht_norm = KPM.normalizeH(Ht; center = true)
    mu_t = KPM.kpm_2d(Ht_norm, Jxt, Jyt, NC, D, D; psi_in = psi)
    σxy_kpm = KPM.kubo_bastin_cond(mu_t, at, 0.0; b = bt, NH = D, area = areat)
    @test σxy_kpm ≈ σxy_ed atol = 0.03
end

@testset "currents must come from the unrescaled H: the a² counterfactual" begin
    # Package convention (CLAUDE.md, kubo_bastin_cond docstring): the bond
    # currents are (J_α)_ij = H_ij (r_i - r_j)_α built from the ORIGINAL H.
    # Applying the same rule to H_norm = (H - b I)/a instead scales every
    # off-diagonal entry by 1/a — the b-shift is diagonal and carries no
    # displacement — so both current operators shrink by a, the moments by a²,
    # and, since σ ∝ Re[Γ μ̃]/a² is linear in μ, the reported σ by a².
    #
    # The bond displacements are recovered from the model's own J and H (they
    # are user data, not something inferred from the matrix) and the bond rule
    # is then re-applied to H_norm, so the counterfactual really is "the same
    # construction on the wrong Hamiltonian".
    Hd = Matrix(H)
    Hnd = Matrix(H_norm)
    disp(Jm) = [abs(Hd[i, j]) > 0 ? Jm[i, j] / Hd[i, j] : 0.0 + 0im for i = 1:D, j = 1:D]
    dxm, dym = disp(Matrix(Jx)), disp(Matrix(Jy))
    Jx_wrong = sparse(Hnd .* dxm)
    Jy_wrong = sparse(Hnd .* dym)
    @test Jx_wrong ≈ Jx ./ a rtol = 1e-12          # the claim above, checked
    @test Jy_wrong ≈ Jy ./ a rtol = 1e-12

    mu_wrong = KPM.kpm_2d(H_norm, Jx_wrong, Jy_wrong, NC, D, D; psi_in = psi)
    @test mu_wrong ≈ mu2D_xy ./ a^2 rtol = 1e-10   # moment-level statement

    σ_right = KPM.kubo_bastin_cond(mu2D_xy, a, 0.0; b = b, NH = D, area = area)
    σ_wrong = KPM.kubo_bastin_cond(mu_wrong, a, 0.0; b = b, NH = D, area = area)
    σxy_ed = ed_hall_conductivity_T0(H, Jx, Jy, area; Ef = 0.0)

    @test σ_right ≈ σxy_ed atol = 0.03             # correct convention: matches ED
    @test σ_wrong ≈ σ_right / a^2 rtol = 1e-10     # wrong convention: off by a²
    @test a^2 > 5                                  # ...and a² is not close to 1,
    @test !isapprox(σ_wrong, σxy_ed; atol = 0.3)   # so the error is not subtle
end

@testset "σ_xx: zero in the gap, matches broadened ED in the band" begin
    # insulating: no longitudinal response at Ef in the gap
    σxx_gap = KPM.kubo_bastin_cond(mu2D_xx, a, 0.0; b = b, NH = D, area = area)
    @test abs(σxx_gap) < 1e-4

    # metallic: Lorentz kernel λ ↔ Lorentzian broadening η = a λ √(1-x_F²)/NC
    Ef = -2.0
    xf = (Ef - b) / a
    for λ in (3.0, 4.0)
        η = a * λ * sqrt(1 - xf^2) / NC
        σxx_kpm = KPM.kubo_bastin_cond(
            mu2D_xx,
            a,
            Ef;
            b = b,
            NH = D,
            area = area,
            kernel = KPM.LorentzKernels(λ),
        )
        σxx_ed = ed_kubo_bastin_broadened(H, Jx, Jx, area; Ef = Ef, eta = η)
        @test σxx_kpm ≈ σxx_ed rtol = 0.15
    end
end

# Fermi-edge quadrature. References are scalar x-space integrals by adaptive
# QuadGK with the retained range |x| ≤ u = 1 - edge_cutoff written out,
# evaluating Γnm per point (no θ map, no panel rule, no factorized GEMMs):
#   σ = -2D/(A a²) ∫_{-u}^{u} dx f(x) Re[Σ_nm Γnm(x) μ̃nm] / (1-x²)² .
# `hole = true` integrates ∫ g - ∫ g (1 - f) for nearly full occupation.
function _kb_xref(mu, a, b, Ef, D; beta = Inf, edge_cutoff = 1e-3,
    kernel = KPM.JacksonKernel, hole = false, rtol = 1e-12)
    NC = size(mu, 1)
    μt = KPM.mu2D_apply_kernel_and_h(mu, NC, kernel)
    ns = 0:(NC-1)
    u = 1 - edge_cutoff
    xF = (Ef - b) / a
    function g(x)
        θ, s = acos(x), sqrt(1 - x^2)
        c, e = cos.(ns .* θ), cis.(ns .* θ)
        Γμ = sum(
            μt[n+1, m+1] * ((x - im * m * s) * e[m+1] * c[n+1] +
                            (x + im * n * s) * conj(e[n+1]) * c[m+1]) for n in ns,
            m in ns
        )
        return real(Γμ) / (1 - x^2)^2
    end
    f(x) = 1 / (1 + exp(beta * a * (x - xF)))
    pts(lo, hi) = sort(unique([lo; hi; filter(t -> lo < t < hi,
        [cos.(range(0, π; length = 65)); [xF + m / (beta * a) for m in -40:10:40]])]))
    ∫(h, lo, hi) = lo < hi ? first(quadgk(h, pts(lo, hi)...; rtol = rtol)) : 0.0
    I = if isinf(beta)
        ∫(g, -u, min(xF, u))
    elseif hole
        ∫(g, -u, u) - ∫(x -> g(x) / (1 + exp(-beta * a * (x - xF))), -u, u)
    else
        ∫(x -> f(x) * g(x), -u, u)
    end
    return -2 * D / a^2 * I
end

# Metallic Fermi edge: a T = 0 step sharper than any fixed node spacing.
# Exact moments of a disordered ring (dense eigenbasis, no stochastic trace)
# isolate the quadrature.
function _kb_ring(N; W, rng)
    H = zeros(ComplexF64, N, N)
    J = zeros(ComplexF64, N, N)
    for i = 1:N
        j = mod1(i + 1, N)
        H[i, j] = H[j, i] = -1.0
        J[j, i] = -1.0      # J_ji = H_ji (r_j - r_i), r_j - r_i = +1
        J[i, j] = 1.0
        H[i, i] = W * (rand(rng) - 0.5)
    end
    return H, J
end

# mu2D[n, m] = Tr[J T_m(Ht) J T_n(Ht)] / N in the eigenbasis of Ht
function _kb_exact_mu2D(H, J, a, b, NC)
    F = eigen(Hermitian((H - b * I) / a))
    Jt = F.vectors' * J * F.vectors
    C = [cos((n - 1) * acos(clamp(λ, -1.0, 1.0))) for λ in F.values, n = 1:NC]
    return (transpose(C) * (Jt .* transpose(Jt)) * C) ./ size(H, 1)
end

@testset "σ_xx at a metallic Fermi edge: quadrature places the step exactly" begin
    N, NC = 120, 128
    H, J = _kb_ring(N; W = 0.5, rng = Xoshiro(17))
    ev = eigvals(Hermitian(H))
    a = 1.05 * (ev[end] - ev[1]) / 2
    b = (ev[end] + ev[1]) / 2
    mu = _kb_exact_mu2D(H, J, a, b, NC)
    kb(Ef; kw...) = KPM.kubo_bastin_cond(mu, a, Ef; b = b, NH = N, area = 1.0, kw...)

    # Ef off any fixed grid; the pre-fix Gauss–Chebyshev step placement was
    # off by O(node spacing) here (6e-4 to 5e-3 relative)
    for Ef in b .+ a .* (-0.4129, 0.2371, 0.6633)
        σ = kb(Ef)
        @test σ > 0
        @test σ ≈ _kb_xref(mu, a, b, Ef, N; rtol = 1e-10) rtol = 1e-9
        # T = 0 longitudinal Kubo–Bastin equals Kubo–Greenwood at Ef up to
        # the edge_cutoff exclusion (measured ~2e-8 on this fixture)
        kg = KPM.transport_distribution(mu, a, Ef; b = b, NH = N, volume = 1.0)
        @test σ ≈ kg rtol = 1e-6
        # β → ∞ is continuous: the thermal correction is O((βa)⁻²)
        @test kb(Ef; beta = 1e8 / a) ≈ σ rtol = 1e-10
    end

    # resolved temperatures, against the independent integral
    for βa in (40.0, 160.0), Ef in b .+ a .* (-0.4129, 0.2371)
        ref = _kb_xref(mu, a, b, Ef, N; beta = βa / a, rtol = 1e-10)
        @test kb(Ef; beta = βa / a) ≈ ref rtol = 1e-9
    end
    @test kb(b - 1.2a) == 0.0    # T = 0, Fermi level below the retained range
end

# Scalar fixtures with closed forms (a = 1, b = 0, D = 2, A = 1, bare kernel),
# J = [0 1; -1 0] in the eigenbasis of H:
#  - NC = 1, μ00 = -1: σ = ∫ 8x f /(1-x²)²; T = 0 gives
#    4[(1-x_hi²)⁻¹ - (1-u²)⁻¹] with x_hi = clamp(x_F, -u, u).
#  - NC = 2, H = diag(-0.2, 0.4): σ = ∫ f [5.44x + 1.6(1+x²)]/(1-x²)², so a
#    full band gives 3.2u/(1-u²) ≠ 0.
@testset "Kubo–Bastin quadrature against scalar closed forms" begin
    bare(n, N) = 1.0
    M1 = fill(-1.0 + 0.0im, 1, 1)
    M2 = _kb_exact_mu2D(ComplexF64[-0.2 0; 0 0.4], ComplexF64[0 1; -1 0], 1.0, 0.0, 2)
    kb(M, xF; kw...) =
        KPM.kubo_bastin_cond(M, 1.0, xF; NH = 2, area = 1.0, kernel = bare, kw...)
    xref(M, xF; kw...) = _kb_xref(M, 1.0, 0.0, xF, 2; kernel = bare, kw...)
    u = 1 - 1e-3

    # T = 0, including Fermi levels just inside each retained edge
    for xF in (-0.5, 0.3, 0.9985, -0.9985)
        @test kb(M1, xF) ≈ 4 * (1 / (1 - xF^2) - 1 / (1 - u^2)) rtol = 1e-10
    end
    # thermal window overlapping each retained edge, and two broad windows;
    # the 1/sin³θ growth needs the edge panels (without them the xF = 0.999
    # case comes out with the wrong sign)
    for (xF, βa) in ((0.999, 1e5), (0.9995, 1e4), (0.998, 500.0), (-0.999, 1e5),
        (-0.998, 500.0), (0.23, 0.5), (0.0, 2.5))
        ref = xref(M1, xF; beta = βa, hole = xF > 0.9)
        @test kb(M1, xF; beta = βa) ≈ ref rtol = 1e-9
    end

    # full occupation: nonzero closed form, at T = 0 and with a thermal tail
    for ec in (1e-3, 1e-2), beta in (Inf, 500.0)
        v = 1 - ec
        σ_full = kb(M2, 1.2; beta = beta, edge_cutoff = ec)
        @test σ_full ≈ 3.2v / (1 - v^2) rtol = 1e-10
    end
    # β·a = 0 and a tiny positive β·a: constant occupation 1/2
    @test kb(M2, 0.0; beta = 0.0) ≈ 1.6u / (1 - u^2) rtol = 1e-10
    @test kb(M2, 0.0; beta = 1e-300) ≈ 1.6u / (1 - u^2) rtol = 1e-10
    @test_throws ArgumentError kb(M2, 0.0; beta = -1.0)

    # the thermal tail beyond x_F + 40/(βa) is truncated: f < e⁻⁴⁰ there, so
    # the omitted part is bounded by e⁻⁴⁰ ∫ |integrand| over the retained range
    tail_bound = exp(-40) * (5.44 * (1 / (1 - u^2) - 1) + 3.2u / (1 - u^2))
    @test abs(kb(M2, -1.2; beta = 500.0)) <= tail_bound
    @test abs(kb(M1, -0.9995; beta = 1e5) - xref(M1, -0.9995; beta = 1e5)) <=
          exp(-40) * 8 * (1 / (1 - u^2) - 1)
end

# Node response: the Γ contraction reduced to Fourier coefficients. The
# references below transcribe the contraction that kubo_bastin_cond evaluated
# before the reduction (per-node GEMMs over the prepared table).
function _kb_old_contraction(M, θ)
    ns = 0:(size(M, 1)-1)
    x, s = cos(θ), sin(θ)
    C = cos.(ns .* θ)
    E = cis.(ns .* θ)
    U = transpose(M) * C
    V = M * C
    WM = @. (x - im * ns * s) * E
    WN = @. (x + im * ns * s) * conj(E)
    return real(sum(U .* WM) + sum(V .* WN))
end

function _kb_old_nodes(a, b, Ef, beta, quad_N, edge_cutoff)
    θmin = acos(1 - edge_cutoff)
    edge_breaks = Float64[]
    t = 2θmin
    while 0 < t < 1
        push!(edge_breaks, t, π - t)
        t *= 2
    end
    βa = Float64(beta) * Float64(a)
    return KPM.fermi_theta_quadrature(
        (Ef - b) / a,
        βa,
        θmin,
        π - θmin,
        quad_N;
        extra_breaks = edge_breaks,
    )
end

# kubo_bastin_cond before the node-response reduction (quadrature and contraction
# verbatim; argument checks and the NC warning omitted)
function _kb_old(mu2D, a, Ef; b = 0.0, NH, area, beta = Inf, kernel = KPM.JacksonKernel,
    NC = size(mu2D, 1), quad_N = 8 * NC, edge_cutoff = 1e-3)
    NC = min(NC, size(mu2D, 1), size(mu2D, 2))
    μtilde =
        KPM.maybe_to_host(KPM.mu2D_apply_kernel_and_h(mu2D[1:NC, 1:NC], NC, kernel))
    nodes, weights = _kb_old_nodes(a, b, Ef, beta, quad_N, edge_cutoff)
    isempty(nodes) && return 0.0
    φ = @. weights / sin(nodes)^3
    ns = 0:(NC-1)
    acc = zero(ComplexF64)
    chunk = max(1, min(length(nodes), cld(1_000_000, NC)))
    for lo = 1:chunk:length(nodes)
        hi = min(lo + chunk - 1, length(nodes))
        θ = transpose(view(nodes, lo:hi))
        φs = transpose(view(φ, lo:hi))
        xs = cos.(θ)
        s = sin.(θ)
        C = cos.(ns .* θ)
        E = cis.(ns .* θ)
        WM = @. (xs - im * ns * s) * E
        WN = @. (xs + im * ns * s) * conj(E)
        U = transpose(μtilde) * C
        V = μtilde * C
        acc += sum(φs .* (U .* WM)) + sum(φs .* (V .* WN))
    end
    return -2 * NH / (area * a^2) * real(acc)
end

@testset "node response: coefficients reproduce the Γ contraction exactly" begin
    for NC in (1, 2, 3, 5)
        θs = collect(range(0.01, π - 0.01; length = 8NC + 3))
        for n = 1:NC, m = 1:NC, v in (1.0 + 0im, 1.0im)
            M = zeros(ComplexF64, NC, NC)
            M[n, m] = v
            tol = 1e-13 * NC * sum(abs, M)
            g = KPM._kubo_bastin_coefficients(M)
            @test length(g) == 2NC
            series = [real(sum(g[k+1] * cis(k * θ) for k = 0:(2NC-1))) for θ in θs]
            @test maximum(abs, series - _kb_old_contraction.(Ref(M), θs)) <= tol
            @test maximum(abs, KPM._fourier_series_real(g, θs) - series) <= tol
            q = KPM._transport_coefficients(M)
            @test length(q) == 2NC - 1
            cheb = [sum(q[k+1] * cos(k * θ) for k = 0:(2NC-2)) for θ in θs]
            direct = [
                real(transpose(cos.((0:(NC-1)) .* θ)) * M * cos.((0:(NC-1)) .* θ)) for
                θ in θs
            ]
            @test maximum(abs, cheb - direct) <= tol
            @test maximum(abs, KPM._chebyshev_series(q, cos.(θs)) - cheb) <= tol
        end
    end
end

# |Δσ| ≤ 1e-12 W S: S = NC Σ|μ̃| bounds the per-node error of either contraction
# and W = 2NH/(A a²) Σ_j |w_j|/sin³θ_j carries it through the quadrature.
function _kb_paired(mu, a, b, NH, area, Ef, beta; kernel = KPM.JacksonKernel,
    NC = min(size(mu)...))
    σ_new = KPM.kubo_bastin_cond(mu, a, Ef; b, NH, area, beta, kernel, NC)
    σ_old = _kb_old(mu, a, Ef; b, NH, area, beta, kernel, NC)
    μt = KPM.maybe_to_host(KPM.mu2D_apply_kernel_and_h(mu[1:NC, 1:NC], NC, kernel))
    S = NC * sum(abs, μt)
    nodes, weights = _kb_old_nodes(a, b, Ef, beta, 8NC, 1e-3)
    W = 2NH / (area * a^2) * sum(@. abs(weights) / sin(nodes)^3)
    # cancellation factor of the quadrature sum: Σ_j |w_j r_j / sin³θ_j| / |Σ_j …|
    terms = @. weights / sin(nodes)^3 * _kb_old_contraction((μt,), nodes)
    κ = sum(abs, terms) / abs(sum(terms))
    return σ_new, σ_old, abs(σ_new - σ_old) / (W * S), κ
end

@testset "node response: identical nodes, production NC, vs the GEMM contraction" begin
    worst = 0.0
    # dense non-Hermitian table
    for NC in (256, 1024)
        mu = randn(Xoshiro(NC), ComplexF64, NC, NC)
        cases = NC == 256 ? [(0.3, Inf), (-0.55, Inf), (0.3, 40.0), (-0.55, 40.0)] :
                [(0.3, Inf), (-0.55, 40.0)]
        for (Ef, beta) in cases
            ratio = _kb_paired(mu, 1.7, 0.2, 100, 3.0, Ef, beta)[3]
            @test ratio <= 1e-15
            worst = max(worst, ratio)
        end
    end
    @info "Kubo–Bastin dense random" max_ratio_WS = worst

    # per-axis kernels, and a rectangular table truncated below both sizes
    worst = 0.0
    mu = randn(Xoshiro(11), ComplexF64, 300, 256)
    kv = [KPM.JacksonKernel, KPM.LorentzKernels(3.0)]
    for (kernel, NC) in ((kv, 256), (KPM.JacksonKernel, 200), (kv, 200)),
        (Ef, beta) in ((0.3, Inf), (-0.55, 40.0))

        ratio = _kb_paired(mu, 1.7, 0.2, 100, 3.0, Ef, beta; kernel, NC)[3]
        @test ratio <= 1e-15
        worst = max(worst, ratio)
    end
    @info "Kubo–Bastin per-axis kernels, truncated rectangular table" max_ratio_WS =
        worst

    # exact moments of the disordered ring
    N, NC = 120, 256
    H, J = _kb_ring(N; W = 0.5, rng = Xoshiro(17))
    ev = eigvals(Hermitian(H))
    a = 1.05 * (ev[end] - ev[1]) / 2
    b = (ev[end] + ev[1]) / 2
    mu = _kb_exact_mu2D(H, J, a, b, NC)
    worst = rel = κmax = 0.0
    for Ef in b .+ a .* (-0.4129, 0.2371), beta in (Inf, 40 / a)
        σ_new, σ_old, ratio, κ = _kb_paired(mu, a, b, N, 1.0, Ef, beta)
        @test ratio <= 1e-15
        # relative gate only where σ is not a cancellation: |σ| is at least 1e-3
        # of the absolute sum of its quadrature terms (κ ≤ 1e3; measured ≲ 1e2)
        @test κ <= 1e3
        @test abs(σ_new - σ_old) <= 5e-12 * abs(σ_old)
        worst = max(worst, ratio)
        rel = max(rel, abs(σ_new - σ_old) / abs(σ_old))
        κmax = max(κmax, κ)
    end
    @info "Kubo–Bastin ring moments" max_ratio_WS = worst max_rel = rel max_kappa = κmax

    # ComplexF32 moments: coefficients are formed in ComplexF64
    worst = 0.0
    for NC in (16, 48)
        mu = ComplexF32.(randn(Xoshiro(NC), ComplexF64, NC, NC))
        for (Ef, beta) in ((0.3, Inf), (-0.55, 40.0))
            ratio = _kb_paired(mu, 1.7, 0.2, 100, 3.0, Ef, beta)[3]
            @test ratio <= 1e-15
            worst = max(worst, ratio)
        end
    end
    @info "Kubo–Bastin ComplexF32 moments" max_ratio_WS = worst
end

@testset "node response: reuse, typed construction, edge orders" begin
    NC = 40
    mu = randn(Xoshiro(3), ComplexF64, NC, NC)
    a, b, NH, area = 1.7, 0.2, 50, 2.0
    r = KPM.kubo_bastin_response(mu, a; b, NH)
    @test r isa KPM.KuboBastinResponse
    @test length(r.g) == 2NC && (r.a, r.b, r.NH) == (a, b, NH)
    for Ef in (-0.9, 0.1, 0.6), beta in (Inf, 0.0, 7.0)
        @test KPM.kubo_bastin_cond(r, Ef; area, beta) ==
              KPM.kubo_bastin_cond(mu, a, Ef; b, NH, area, beta)
    end
    lk = KPM.LorentzKernels(4.0)
    rl = KPM.kubo_bastin_response(mu, a; b, NH, kernel = lk, NC = 24)
    @test length(rl.g) == 48
    @test KPM.kubo_bastin_cond(rl, 0.1; area) ==
          KPM.kubo_bastin_cond(mu, a, 0.1; b, NH, area, kernel = lk, NC = 24)
    r_big = @test_logs (:warn, r"NC=60 exceeds") KPM.kubo_bastin_response(
        mu,
        a;
        b,
        NH,
        NC = 60,
    )
    @test r_big.g == r.g
    @test_throws ArgumentError KPM.kubo_bastin_response(mu, -1.0; NH)
    @test_throws ArgumentError KPM.kubo_bastin_response(mu, a; NH = 0)
    @test_throws ArgumentError KPM.kubo_bastin_cond(r, 0.1; area = 0.0)
    @test_throws ArgumentError KPM.kubo_bastin_cond(r, 0.1; area, beta = -1.0)

    m = KPM.ConductivityMoments(mu, a, b, NH, 4)
    rm = KPM.kubo_bastin_response(m)
    @test rm.g == r.g && (rm.a, rm.b, rm.NH) == (r.a, r.b, r.NH)
    @test KPM.kubo_bastin_cond(rm, 0.1; area) == KPM.kubo_bastin_cond(m, 0.1; area)
    @test_throws ArgumentError KPM.kubo_bastin_response(m; b = 0.0)
    @test_throws ArgumentError KPM.kubo_bastin_response(m; NH = 3)

    @test (@inferred KPM.kubo_bastin_cond(r, 0.1; area)) isa Float64
    θs = collect(range(0.1, 3.0; length = 50))
    @test (@inferred KPM._fourier_series_real(r.g, θs)) isa Vector{Float64}
    @test (@inferred KPM._chebyshev_series(randn(7), cos.(θs))) isa Vector{Float64}
    if VERSION >= v"1.11"
        # per-call allocation is O(nodes), never O(nodes · NC)
        for NCa in (64, 512)
            mua = randn(Xoshiro(5), ComplexF64, NCa, NCa)
            ra = KPM.kubo_bastin_response(mua, a; b, NH)
            KPM.kubo_bastin_cond(ra, 0.1; area)
            bytes = @allocated KPM.kubo_bastin_cond(ra, 0.1; area)
            nodes = length(first(_kb_old_nodes(a, b, 0.1, Inf, 8NCa, 1e-3)))
            @test bytes <= 200 * nodes + 50_000
        end
    end

    # NC = 1 (sum and difference frequencies coincide) and NC = 2 (vanishing
    # top coefficient)
    for N1 in (1, 2)
        mu1 = randn(Xoshiro(N1), ComplexF64, N1, N1)
        r1 = KPM.kubo_bastin_response(mu1, a; b, NH)
        @test length(r1.g) == 2N1
        for (Ef, beta) in ((0.1, Inf), (0.1, 5.0))
            σ1 = KPM.kubo_bastin_cond(r1, Ef; area, beta)
            @test isfinite(σ1)
            @test σ1 ≈ _kb_old(mu1, a, Ef; b, NH, area, beta) rtol = 1e-12
        end
    end
end

@testset "node response: argument checks precede the reduction; type invariants" begin
    calls = Ref(0)
    counting(n, N) = (calls[] += 1; 1.0)
    mu = ones(ComplexF64, 3, 3)
    # NC = 5 would be clamped with a warning; an invalid reconstruction argument
    # must throw first, without touching the table
    for bad in ((; area = -1.0), (; area = 1.0, beta = -1.0),
        (; area = 1.0, quad_N = 0), (; area = 1.0, edge_cutoff = 1.0))

        @test_logs min_level = Logging.Warn begin
            @test_throws ArgumentError KPM.kubo_bastin_cond(
                mu,
                1.0,
                0.0;
                NH = 1,
                NC = 5,
                kernel = counting,
                bad...,
            )
        end
    end
    @test calls[] == 0

    g = ComplexF64[1, 0]
    @test KPM.KuboBastinResponse(g, 1.0, 0.0, 1) isa KPM.KuboBastinResponse
    @test_throws ArgumentError KPM.KuboBastinResponse(ComplexF64[0, 0, 1], 1.0, 0.0, 1)
    @test_throws ArgumentError KPM.KuboBastinResponse(ComplexF64[], 1.0, 0.0, 1)
    @test_throws ArgumentError KPM.KuboBastinResponse(g, 0.0, 0.0, 1)
    @test_throws ArgumentError KPM.KuboBastinResponse(g, Inf, 0.0, 1)
    @test_throws ArgumentError KPM.KuboBastinResponse(g, 1.0, NaN, 1)
    @test_throws ArgumentError KPM.KuboBastinResponse(g, 1.0, 0.0, 0)
end
