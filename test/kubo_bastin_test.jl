using Test
using LinearAlgebra
using SparseArrays
using Random
using QuadGK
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

# Metallic Fermi edge: a T = 0 step sharper than any fixed node spacing.
# Exact moments of a disordered ring (dense eigenbasis, no stochastic trace)
# isolate the quadrature; the references are an adaptive QuadGK integral of
# the per-energy Γ contraction and the Kubo–Greenwood transport distribution.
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

# σ = -2D/(A a²) ∫ dθ f(a cos θ + b) Re[Σ Γnm μ̃nm](cos θ) / sin³θ by adaptive
# QuadGK, batched over nodes, with Γnm(cos θ) = (cos θ - i m sin θ) e^{imθ} T_n
# + (cos θ + i n sin θ) e^{-inθ} T_m contracted directly
function _kb_quadgk(mu, a, b, Ef, N; beta = Inf, edge_cutoff = 1e-3)
    NC = size(mu, 1)
    μt = KPM.mu2D_apply_kernel_and_h(mu, NC, KPM.JacksonKernel)
    ns = 0:(NC-1)
    function g!(y, θs)
        t = transpose(θs)
        T = cos.(ns .* t)
        Wm = @. (cos(t) - im * ns * sin(t)) * cis(ns * t)
        Wn = @. (cos(t) + im * ns * sin(t)) * cis(-ns * t)
        Γμ = sum(T .* (μt * Wm) .+ Wn .* (μt * T); dims = 1)
        f = isinf(beta) ? 1.0 : @. 1 / (exp(beta * (a * cos(t) + b - Ef)) + 1)
        y .= vec(@. f * real(Γμ) / sin(t)^3)
    end
    θlo, θhi = acos(1 - edge_cutoff), acos(-(1 - edge_cutoff))
    lo = isinf(beta) ? acos((Ef - b) / a) : θlo
    breaks = range(lo, θhi; length = 65)
    I = first(quadgk(BatchIntegrand{Float64}(g!), breaks...; rtol = 1e-10))
    return -2 * N / a^2 * I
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
        # measured ≲ 1e-14 against both: the panel rule converges spectrally
        # once the degree-2NC integrand is resolved
        @test σ ≈ kb(Ef; quad_N = 32 * 8NC) rtol = 1e-10
        @test σ ≈ _kb_quadgk(mu, a, b, Ef, N) rtol = 1e-9
        # T = 0 longitudinal Kubo–Bastin equals Kubo–Greenwood at Ef up to
        # the edge_cutoff exclusion (measured ~2e-8 on this fixture)
        kg = KPM.transport_distribution(mu, a, Ef; b = b, NH = N, volume = 1.0)
        @test σ ≈ kg rtol = 1e-6
        # β → ∞ is continuous: the thermal correction is O((βa)⁻²);
        # measured 4e-13
        @test kb(Ef; beta = 1e8 / a) ≈ σ rtol = 1e-10
    end

    # resolved temperatures, against the independent adaptive integral;
    # measured ≲ 1.4e-14 (pre-fix default ~1e-9, limited by its edge_cutoff step)
    for βa in (40.0, 160.0), Ef in b .+ a .* (-0.4129, 0.2371)
        ref = _kb_quadgk(mu, a, b, Ef, N; beta = βa / a)
        @test kb(Ef; beta = βa / a) ≈ ref rtol = 1e-9
    end

    # Fermi level outside the retained range: empty or fully occupied
    @test kb(b + 1.2a) ≈ kb(b + 0.9999a) rtol = 1e-12
    @test kb(b - 1.2a) == 0.0
    @test kb(b - 1.2a; beta = 500 / a) == 0.0    # x_F + 40/(βa) below the range
end
