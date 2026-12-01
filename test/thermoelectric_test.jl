using Test
using LinearAlgebra
using SparseArrays
using Random
using Logging
using KPM

isdefined(@__MODULE__, :EDReference) || include("ed_reference.jl")
using .EDReference

# Thermoelectric reconstruction pins: Kubo–Greenwood normalization, CTKG
# quadrature, particle-hole/sign conventions, insulating-window guards, and
# the tensor left-solve policy.

# Exact deterministic moments mu2D[n,m] = Tr[J T_m(Ht) J T_n(Ht)]/D in the
# eigenbasis of Ht: with C[i,n] = T_{n-1}(lam_i) and W_ij = Jt_ij*Jt_ji,
# mu2D = transpose(C) * W * C.
function exact_mu2D(H::Matrix{ComplexF64}, J::Matrix{ComplexF64}, a, b, NC)
    N = size(H, 1)
    F = eigen(Hermitian((H - b * I) / a))
    lam, V = F.values, F.vectors
    Jt = V' * J * V
    W = Jt .* transpose(Jt)
    theta = acos.(clamp.(lam, -1.0, 1.0))
    C = [cos((n - 1) * theta[i]) for i = 1:N, n = 1:NC]
    return (transpose(C) * W * C) ./ N
end

rng = Xoshiro(7)
N = 10
A0 = randn(rng, ComplexF64, N, N)
H = Matrix(Hermitian(A0 + A0'))
r = randn(rng, N)
J = ComplexF64[H[i, j] * (r[i] - r[j]) for i = 1:N, j = 1:N]
ev = eigvals(Hermitian(H))
margin = 0.05 * (ev[end] - ev[1])
a = (ev[end] - ev[1] + 2margin) / 2
b = (ev[end] + ev[1]) / 2
NC = 64
mu2D = exact_mu2D(H, J, a, b, NC)
vol = 3.7
gJ = 2.0
E_test = b .+ a .* [-0.8, -0.35, 0.0, 0.22, 0.6, 0.93]

@testset "transport_distribution: operator-level normalization vs direct contraction" begin
    @test norm(J + J') < 1e-12

    Ht = (H - b * I) / a
    F = eigen(Hermitian(Ht))
    lam, V = F.values, F.vectors
    Tn = [V * Diagonal(cos.(n .* acos.(lam))) * V' for n = 0:(NC-1)]
    g = [KPM.JacksonKernel(n, NC) for n = 0:(NC-1)]
    h = [n == 0 ? 1.0 : 2.0 for n = 0:(NC-1)]
    function deltaK(E)
        x = (E - b) / a
        return sum(h[n+1] * g[n+1] * cos(n * acos(x)) * Tn[n+1] for n = 0:(NC-1)) /
               (a * pi * sqrt(1 - x^2))
    end
    sig_direct =
        [-(2 * pi^2 * gJ / vol) * real(tr(J * deltaK(E) * J * deltaK(E))) for E in E_test]
    sig_kpm = KPM.transport_distribution(
        mu2D,
        a,
        E_test;
        b = b,
        NH = N,
        volume = vol,
        g_J = gJ,
        NC = NC,
    )

    # exact-moment vs direct-contraction agreement is ~5e-11 elementwise
    # (dominated by the 1/(1-x^2)^2 amplification near the band edge); any
    # normalization or sign error would be O(1), so 1e-9 pins every factor
    # while staying robust to BLAS-dependent roundoff
    @test sig_kpm ≈ sig_direct rtol=1e-9
    @test all(sig_kpm .>= 0)
    # Scalar and batched BLAS contractions accumulate the NC^2 terms in
    # different orders; the Julia 1.10 CI runner measured 1.3e-13 relative.
    @test KPM.transport_distribution(
        mu2D,
        a,
        E_test[2];
        b = b,
        NH = N,
        volume = vol,
        g_J = gJ,
        NC = NC,
    ) ≈ sig_kpm[2] rtol=1e-11
    @test KPM.transport_distribution(
        mu2D,
        a,
        E_test;
        b = b,
        NH = N,
        volume = 2vol,
        g_J = gJ,
        NC = NC,
    ) ≈ sig_kpm ./ 2
    @test KPM.transport_distribution(
        mu2D,
        a,
        b + 1.5a;
        b = b,
        NH = N,
        volume = vol,
        g_J = gJ,
        NC = NC,
    ) == 0.0
end

@testset "transport_integrals: quadrature accuracy, rigid shift, argument checks" begin
    beta = 4.0
    mu_chem = b + 0.1a
    kwargs = (; b = b, NH = N, volume = vol, g_J = gJ, NC = NC)
    res = Logging.with_logger(Logging.NullLogger()) do
        KPM.transport_integrals(mu2D, a, mu_chem; beta = beta, kwargs...)
    end

    Eg = range(b - a * (1 - 1e-3), b + a * (1 - 1e-3); length = 200_001)
    Eg_vec = collect(Eg)
    sg = KPM.transport_distribution(mu2D, a, Eg_vec; kwargs...)
    w = KPM.fermi_window(mu_chem, beta).(Eg_vec)
    dE = step(Eg)
    L0b = sum(w .* sg) * dE
    L1b = sum((Eg_vec .- mu_chem) .* w .* sg) * dE
    L2b = sum((Eg_vec .- mu_chem) .^ 2 .* w .* sg) * dE
    @test res.L0 ≈ L0b rtol=1e-5
    @test res.L1 ≈ L1b rtol=1e-5
    @test res.L2 ≈ L2b rtol=1e-5

    res_fine = Logging.with_logger(Logging.NullLogger()) do
        KPM.transport_integrals(mu2D, a, mu_chem; beta = beta, quad_N = 4 * 8 * NC, kwargs...)
    end
    @test res.L0 ≈ res_fine.L0 rtol=1e-10
    @test res.L1 ≈ res_fine.L1 rtol=1e-10
    @test res.L2 ≈ res_fine.L2 rtol=1e-10

    c = 1.3
    res_shift = Logging.with_logger(Logging.NullLogger()) do
        KPM.transport_integrals(
            mu2D,
            a,
            mu_chem + c;
            beta = beta,
            b = b + c,
            NH = N,
            volume = vol,
            g_J = gJ,
            NC = NC,
        )
    end
    @test res_shift.L0 ≈ res.L0 rtol=1e-10
    @test res_shift.L1 ≈ res.L1 rtol=1e-10
    @test res_shift.L2 ≈ res.L2 rtol=1e-10

    empty = Logging.with_logger(Logging.NullLogger()) do
        KPM.transport_integrals(mu2D, a, b + 3a; beta = 1000.0, kwargs...)
    end
    @test empty.L0 == 0.0
    @test empty.L1 == 0.0
    @test empty.L2 == 0.0
    @test empty.neg_weight == 0.0
    @test_throws ArgumentError KPM.transport_integrals(
        mu2D,
        a,
        mu_chem;
        beta = Inf,
        kwargs...,
    )
    @test_throws ArgumentError KPM.transport_integrals(
        mu2D,
        a,
        mu_chem;
        beta = 0.0,
        kwargs...,
    )
    @test_throws ArgumentError KPM.transport_integrals(
        mu2D,
        a,
        mu_chem;
        beta = -1.0,
        kwargs...,
    )
    @test_throws ArgumentError KPM.thermoelectric(mu2D, a, mu_chem; beta = Inf, kwargs...)
    @test_throws ArgumentError KPM.transport_integrals(mu2D, a, NaN; beta = beta, kwargs...)
    @test_throws ArgumentError KPM.thermoelectric(mu2D, a, NaN; beta = beta, kwargs...)
    @test_throws ArgumentError KPM.transport_distribution(mu2D, Inf, E_test; kwargs...)
    @test_throws ArgumentError KPM.transport_distribution(
        mu2D,
        a,
        E_test;
        b = NaN,
        NH = N,
        volume = vol,
    )
    @test_throws ArgumentError KPM.transport_distribution(mu2D, a, [0.0, NaN]; kwargs...)

    @test_logs (:warn, r"Jackson-kernel KPM energy-resolution estimate") begin
        KPM.transport_integrals(mu2D, a, b; beta = 100.0, kwargs...)
    end
    band_upper = b + a * (1 - 1e-3)
    @test_logs (:warn, r"thermal window extends past the usable band") match_mode=:any begin
        KPM.transport_integrals(mu2D, a, band_upper - 0.5; beta = 1.0, kwargs...)
    end
end

@testset "particle-hole symmetry and Seebeck sign on a ring" begin
    Nr = 64
    Hr = spzeros(ComplexF64, Nr, Nr)
    Jr = spzeros(ComplexF64, Nr, Nr)
    for i = 1:Nr
        j = mod1(i + 1, Nr)
        Hr[i, j] = -1.0
        Hr[j, i] = -1.0
        Jr[i, j] = Hr[i, j] * (-1.0)
        Jr[j, i] = Hr[j, i] * (1.0)
    end
    ar, br, Hn = KPM.normalizeH(Hr; center = true)
    psi = Matrix{ComplexF64}(I, Nr, Nr)
    mur = KPM.kpm_2d(Hn, Jr, Jr, 64, Nr, Nr; psi_in = psi)

    r0 = KPM.thermoelectric(mur, ar, 0.0; beta = 5.0, NH = Nr, volume = Float64(Nr), b = br)
    @test r0.L0 > 0 && isfinite(r0.L0)
    # Exact particle-hole symmetry leaves only deterministic recurrence roundoff.
    @test abs(r0.L1) < 1e-7
    @test abs(r0.S_over_kB_over_e) < 1e-8

    rp = KPM.thermoelectric(mur, ar, 1.0; beta = 5.0, NH = Nr, volume = Float64(Nr), b = br)
    rm =
        KPM.thermoelectric(mur, ar, -1.0; beta = 5.0, NH = Nr, volume = Float64(Nr), b = br)
    @test rp.S_over_kB_over_e ≈ -rm.S_over_kB_over_e rtol=1e-7
    @test rp.L0 ≈ rm.L0 rtol=1e-7
    @test rm.S_over_kB_over_e < 0
    @test KPM.seebeck_uVK(rm) == 86.17333262 * rm.S_over_kB_over_e
end

@testset "insulating thermal window yields NaN, not a huge unqualified S" begin
    Nd = 64
    Hd = spzeros(ComplexF64, Nd, Nd)
    Jd = spzeros(ComplexF64, Nd, Nd)
    for i = 1:(Nd-1)
        t = isodd(i) ? -1.0 : -0.1
        Hd[i, i+1] = t
        Hd[i+1, i] = t
        Jd[i, i+1] = t * (-1.0)
        Jd[i+1, i] = t * (1.0)
    end
    ad, bd, Hdn = KPM.normalizeH(Hd; center = true)
    mud = KPM.kpm_2d(Hdn, Jd, Jd, 64, Nd, Nd; psi_in = Matrix{ComplexF64}(I, Nd, Nd))
    dkwargs = (; beta = 20.0, NH = Nd, volume = Float64(Nd), b = bd)

    # This off-center point remains thermally insulating at NC=64 while giving L1 != 0.
    rg = @test_logs (:warn, r"below-conductivity-floor") match_mode=:any begin
        KPM.thermoelectric(mud, ad, 0.1; dkwargs...)
    end
    @test isnan(rg.S_over_kB_over_e)
    # This bound separates the intended insulating window from a merely small metal.
    @test 0 <= rg.L0 < 1e-4

    res = Logging.with_logger(Logging.NullLogger()) do
        KPM.thermoelectric(mud, ad, 0.1; sigma_min = 0.0, dkwargs...)
    end
    @test isfinite(res.S_over_kB_over_e)
    rmet = Logging.with_logger(Logging.NullLogger()) do
        KPM.thermoelectric(mud, ad, -1.0; dkwargs...)
    end
    @test isfinite(rmet.S_over_kB_over_e)
    # The in-band comparison point must remain safely above the insulating scale.
    @test rmet.L0 > 1e-2
end

@testset "seebeck_solve: left-solve pinning and guard policy" begin
    beta = 4.0
    L0m = [2.0 0.3; -0.1 1.5]
    L1m = [0.4 -0.2; 0.7 0.1]
    S = KPM.seebeck_solve(L0m, L1m, beta)
    @test S ≈ -beta .* (L0m \ L1m) rtol=1e-12
    @test norm(S - (-beta .* (L1m / L0m))) > 1e-3
    @test norm(S - (-beta .* L1m ./ L0m)) > 1e-3

    @test KPM.seebeck_solve(2.0, 0.5, beta) == -beta * 0.5 / 2.0
    @test_throws ArgumentError KPM.seebeck_solve(2.0, 0.5, beta; sigma_min = NaN)
    @test_logs (:warn, r"L1 is non-finite") begin
        @test isnan(KPM.seebeck_solve(2.0, NaN, beta))
    end
    @test_logs (:warn, r"below-conductivity-floor") begin
        @test isnan(KPM.seebeck_solve(0.0, 0.5, beta))
    end
    @test isnan(Logging.with_logger(Logging.NullLogger()) do
        KPM.seebeck_solve(-1e-3, 0.5, beta)
    end)
    @test isnan(Logging.with_logger(Logging.NullLogger()) do
        KPM.seebeck_solve(NaN, 0.5, beta)
    end)
    @test isnan(Logging.with_logger(Logging.NullLogger()) do
        KPM.seebeck_solve(1e-300, 0.5, beta; sigma_min = 1e-10)
    end)

    @test all(isnan, Logging.with_logger(Logging.NullLogger()) do
        KPM.seebeck_solve([-2.0 0.0; 0.0 -1.5], L1m, beta)
    end)
    @test all(
        isnan,
        Logging.with_logger(Logging.NullLogger()) do
            KPM.seebeck_solve(diagm([1e-15, 2e-15]), L1m, beta; sigma_min = 1e-10)
        end,
    )
    @test all(isnan, Logging.with_logger(Logging.NullLogger()) do
        KPM.seebeck_solve([1.0 1.0; 1.0 1.0], L1m, beta)
    end)
    @test_logs (:warn, r"L1 is non-finite") begin
        @test all(
            isnan,
            KPM.seebeck_solve(Matrix{Float64}(I, 2, 2), [NaN 0.0; 0.0 1.0], beta),
        )
    end
    @test_throws DimensionMismatch KPM.seebeck_solve(zeros(2, 3), zeros(2, 3), beta)
    @test_throws DimensionMismatch KPM.seebeck_solve(zeros(2, 2), zeros(3, 3), beta)
end

@testset "KG transport distribution consistent with the ED-pinned Kubo–Bastin" begin
    rng = Xoshiro(11)
    N = 8
    A0 = randn(rng, ComplexF64, N, N)
    H = Matrix(Hermitian(A0 + A0'))
    r = randn(rng, N)
    J = ComplexF64[H[i, j] * (r[i] - r[j]) for i = 1:N, j = 1:N]
    ev = eigvals(Hermitian(H))
    a = (ev[end] - ev[1]) / 2 * 1.1
    b = (ev[end] + ev[1]) / 2
    Ef = ev[4]
    for NC in (256, 2048)
        mu2D = exact_mu2D(H, J, a, b, NC)
        kg = KPM.transport_distribution(mu2D, a, Ef; b = b, NH = N, volume = 1.0)
        kb = KPM.kubo_bastin_cond(mu2D, a, Ef; b = b, NH = N, area = 1.0)
        # T = 0 longitudinal KB equals KG at Ef up to the band-edge region the
        # shared edge_cutoff excludes: measured 5e-5 (NC = 256) and 2e-4
        # (NC = 2048), unchanged by refining quad_N but moving with edge_cutoff.
        @test kb / kg ≈ 1 atol=1e-3
        @test kg > 0
    end
end

@testset "identity-probe kpm_2d vs recurrence-built kernel delta operators" begin
    rng_local = Xoshiro(101)
    N_local = 16
    A_local = randn(rng_local, ComplexF64, N_local, N_local)
    H_local = sparse(Matrix(Hermitian(A_local + A_local')))
    positions = randn(rng_local, N_local)
    J_local = sparse(
        ComplexF64[
            H_local[i, j] * (positions[i] - positions[j]) for i = 1:N_local, j = 1:N_local
        ],
    )
    a_local, b_local, H_norm = KPM.normalizeH(H_local; center = true)
    NC_local = 32
    psi_local = Matrix{ComplexF64}(I, N_local, N_local)
    mu_local =
        KPM.kpm_2d(H_norm, J_local, J_local, NC_local, N_local, N_local; psi_in = psi_local)

    Ht = Matrix((H_local - b_local * I) / a_local)
    Tm = Vector{Matrix{ComplexF64}}(undef, NC_local)
    Tm[1] = Matrix{ComplexF64}(I, N_local, N_local)
    Tm[2] = Ht
    for n = 3:NC_local
        Tm[n] = 2 * Ht * Tm[n-1] - Tm[n-2]
    end
    kernel_weights = [KPM.JacksonKernel(n, NC_local) for n = 0:(NC_local-1)]
    function recurrence_delta(E)
        x = (E - b_local) / a_local
        tx = Vector{Float64}(undef, NC_local)
        tx[1] = 1.0
        tx[2] = x
        for n = 3:NC_local
            tx[n] = 2x * tx[n-1] - tx[n-2]
        end
        delta = zeros(ComplexF64, N_local, N_local)
        for n = 1:NC_local
            hn = n == 1 ? 1.0 : 2.0
            delta .+= hn * kernel_weights[n] * tx[n] .* Tm[n]
        end
        return delta / (a_local * π * sqrt(1 - x^2))
    end

    volume_local = 2.9
    gJ_local = 2.0
    energies = b_local .+ a_local .* [-0.65, -0.35, 0.0, 0.3, 0.65]
    sigma_direct = [
        -(2π^2 * gJ_local / volume_local) *
        real(tr(J_local * recurrence_delta(E) * J_local * recurrence_delta(E))) for
        E in energies
    ]
    sigma_kpm = KPM.transport_distribution(
        mu_local,
        a_local,
        energies;
        b = b_local,
        NH = N_local,
        volume = volume_local,
        g_J = gJ_local,
        NC = NC_local,
    )

    # The recurrence and KPM routes contract the identical finite Jackson
    # expansion; the observed maximum elementwise relative error is 4.3e-13.
    @test all(isapprox.(sigma_kpm, sigma_direct; rtol = 1e-12))
end

@testset "disordered cubic thermoelectric integrals vs matched-broadening ED" begin
    H3, Jx3, Jy3, Jz3, volume3 = cubic_model(4; t = 1.0, W = 2.0, rng = Xoshiro(1))
    N3 = size(H3, 1)
    a3, b3, H3_norm = KPM.normalizeH(H3; center = true)
    NC3 = 128
    psi3 = Matrix{ComplexF64}(I, N3, N3)
    mu3 = KPM.kpm_2d(H3_norm, Jx3, Jx3, NC3, N3, N3; psi_in = psi3)
    lambda = 4.0
    lorentz = KPM.LorentzKernels(lambda)

    energies = b3 .+ a3 .* [-0.55, -0.25, 0.05, 0.3]
    sigma_kpm = KPM.transport_distribution(
        mu3,
        a3,
        energies;
        b = b3,
        NH = N3,
        volume = volume3,
        kernel = lorentz,
        NC = NC3,
    )
    sigma_ed = [
        ed_transport_distribution(
            H3,
            Jx3,
            Jx3,
            volume3;
            E = E,
            eta = a3 * lambda * sqrt(1 - ((E - b3) / a3)^2) / NC3,
        ) for E in energies
    ]
    # The maximum observed pointwise relative error is below 5%; 15% is a
    # threefold broadening-match margin, not a stochastic tolerance.
    @test all(isapprox.(sigma_kpm, sigma_ed; rtol = 0.15))

    mu_chem3 = b3 - 0.25a3
    beta3 = 10.0
    xmu = (mu_chem3 - b3) / a3
    eta = a3 * lambda * sqrt(1 - xmu^2) / NC3
    kpm_integrals = Logging.with_logger(Logging.NullLogger()) do
        KPM.transport_integrals(
            mu3,
            a3,
            mu_chem3;
            beta = beta3,
            b = b3,
            NH = N3,
            volume = volume3,
            kernel = lorentz,
            NC = NC3,
        )
    end
    ed_integrals = ed_transport_integrals(
        H3,
        Jx3,
        Jx3,
        volume3;
        mu_chem = mu_chem3,
        beta = beta3,
        eta = eta,
    )
    # Freezing eta at x_mu is valid here because the narrow ~1/beta window is
    # interior and sqrt(1-x^2) varies little across it; wide or edge windows
    # require a local eta(E) reference.
    S_kpm = -beta3 * kpm_integrals.L1 / kpm_integrals.L0
    S_ed = -beta3 * ed_integrals.L1 / ed_integrals.L0
    # Relative errors are 0.42%, 0.42%, and 0.84% for L0, L1, and S;
    # 3% leaves more than a threefold deterministic broadening-match margin.
    @test kpm_integrals.L0 ≈ ed_integrals.L0 rtol=0.03
    @test kpm_integrals.L1 ≈ ed_integrals.L1 rtol=0.03
    @test S_kpm ≈ S_ed rtol=0.03
end

@testset "thermoelectric energy-scale covariance" begin
    scale = 2.7
    beta_local = 4.0
    mu_chem = b + 0.1a
    base_integrals, scaled_integrals, base_result, scaled_result =
        Logging.with_logger(Logging.NullLogger()) do
            base_i = KPM.transport_integrals(
                mu2D,
                a,
                mu_chem;
                beta = beta_local,
                b = b,
                NH = N,
                volume = vol,
                g_J = gJ,
                NC = NC,
            )
            scaled_i = KPM.transport_integrals(
                mu2D .* scale^2,
                scale * a,
                scale * mu_chem;
                beta = beta_local / scale,
                b = scale * b,
                NH = N,
                volume = vol,
                g_J = gJ,
                NC = NC,
            )
            base_r = KPM.thermoelectric(
                mu2D,
                a,
                mu_chem;
                beta = beta_local,
                b = b,
                NH = N,
                volume = vol,
                g_J = gJ,
                NC = NC,
            )
            scaled_r = KPM.thermoelectric(
                mu2D .* scale^2,
                scale * a,
                scale * mu_chem;
                beta = beta_local / scale,
                b = scale * b,
                NH = N,
                volume = vol,
                g_J = gJ,
                NC = NC,
            )
            base_i, scaled_i, base_r, scaled_r
        end
    @test scaled_integrals.L0 ≈ base_integrals.L0 rtol=1e-12
    @test scaled_integrals.L1 ≈ scale * base_integrals.L1 rtol=1e-12
    @test scaled_integrals.L2 ≈ scale^2 * base_integrals.L2 rtol=1e-12
    @test scaled_result.S_over_kB_over_e ≈ base_result.S_over_kB_over_e rtol=1e-12
end

@testset "low-temperature Mott relation" begin
    Nr = 64
    Hr = spzeros(ComplexF64, Nr, Nr)
    Jr = spzeros(ComplexF64, Nr, Nr)
    for i = 1:Nr
        j = mod1(i + 1, Nr)
        Hr[i, j] = -1.0
        Hr[j, i] = -1.0
        Jr[i, j] = Hr[i, j] * (-1.0)
        Jr[j, i] = Hr[j, i] * (1.0)
    end
    ar, br, Hrn = KPM.normalizeH(Hr; center = true)
    NCr = 128
    mur = KPM.kpm_2d(Hrn, Jr, Jr, NCr, Nr, Nr; psi_in = Matrix{ComplexF64}(I, Nr, Nr))
    # Strong Lorentz damping makes the finite-ring transport distribution
    # smooth on both thermal scales, which is the hypothesis of the Mott
    # expansion rather than an NC-resolution convergence claim.
    mu_chem = -1.35
    smooth_kernel = KPM.LorentzKernels(20.0)
    dE = 1e-4 * ar
    sigma_minus = KPM.transport_distribution(
        mur,
        ar,
        mu_chem - dE;
        b = br,
        NH = Nr,
        volume = Float64(Nr),
        NC = NCr,
        kernel = smooth_kernel,
    )
    sigma_plus = KPM.transport_distribution(
        mur,
        ar,
        mu_chem + dE;
        b = br,
        NH = Nr,
        volume = Float64(Nr),
        NC = NCr,
        kernel = smooth_kernel,
    )
    dlnsigma = (log(sigma_plus) - log(sigma_minus)) / (2dE)

    deviations = Float64[]
    for beta_local in (40.0, 80.0)
        result = Logging.with_logger(Logging.NullLogger()) do
            KPM.thermoelectric(
                mur,
                ar,
                mu_chem;
                beta = beta_local,
                b = br,
                NH = Nr,
                volume = Float64(Nr),
                NC = NCr,
                kernel = smooth_kernel,
                sigma_min = 0.0,
            )
        end
        mott = -(π^2 / (3beta_local)) * dlnsigma
        push!(deviations, abs(result.S_over_kB_over_e - mott))
        # Relative deviations are about 0.63% and 0.32% at beta=40 and 80.
        @test result.S_over_kB_over_e ≈ mott rtol=0.02
    end
    # The leading Sommerfeld correction decreases as beta doubles.
    @test deviations[2] < deviations[1]
end

@testset "thermoelectric volume routing" begin
    beta_local = 4.0
    mu_chem = b + 0.1a
    result_v, result_2v = Logging.with_logger(Logging.NullLogger()) do
        rv = KPM.thermoelectric(
            mu2D,
            a,
            mu_chem;
            beta = beta_local,
            b = b,
            NH = N,
            volume = vol,
            g_J = gJ,
            NC = NC,
        )
        r2v = KPM.thermoelectric(
            mu2D,
            a,
            mu_chem;
            beta = beta_local,
            b = b,
            NH = N,
            volume = 2vol,
            g_J = gJ,
            NC = NC,
        )
        rv, r2v
    end
    @test result_2v.L0 ≈ result_v.L0 / 2 rtol=1e-12
    @test result_2v.L1 ≈ result_v.L1 / 2 rtol=1e-12
    @test result_2v.L2 ≈ result_v.L2 / 2 rtol=1e-12
    @test result_2v.S_over_kB_over_e ≈ result_v.S_over_kB_over_e rtol=1e-12
end

@testset "quadrature, expansion-order, and kernel convergence" begin
    Nr = 64
    Hr = spzeros(ComplexF64, Nr, Nr)
    Jr = spzeros(ComplexF64, Nr, Nr)
    for i = 1:Nr
        j = mod1(i + 1, Nr)
        Hr[i, j] = -1.0
        Hr[j, i] = -1.0
        Jr[i, j] = Hr[i, j] * (-1.0)
        Jr[j, i] = Hr[j, i] * (1.0)
    end
    ar, br, Hrn = KPM.normalizeH(Hr; center = true)
    NCmax = 256
    mur = KPM.kpm_2d(Hrn, Jr, Jr, NCmax, Nr, Nr; psi_in = Matrix{ComplexF64}(I, Nr, Nr))
    mu_chem = -1.0
    beta_local = 8.0
    lorentz = KPM.LorentzKernels(4.0)

    quad_default, quad_fine = Logging.with_logger(Logging.NullLogger()) do
        q1 = KPM.transport_integrals(
            mur,
            ar,
            mu_chem;
            beta = beta_local,
            b = br,
            NH = Nr,
            volume = Float64(Nr),
            kernel = lorentz,
            NC = 128,
            quad_N = 8 * 128,
        )
        q2 = KPM.transport_integrals(
            mur,
            ar,
            mu_chem;
            beta = beta_local,
            b = br,
            NH = Nr,
            volume = Float64(Nr),
            kernel = lorentz,
            NC = 128,
            quad_N = 16 * 128,
        )
        q1, q2
    end
    @test quad_default.L0 ≈ quad_fine.L0 rtol=1e-10
    @test quad_default.L1 ≈ quad_fine.L1 rtol=1e-10
    @test quad_default.L2 ≈ quad_fine.L2 rtol=1e-10

    jackson128, jackson256, lorentz256 = Logging.with_logger(Logging.NullLogger()) do
        r128 = KPM.thermoelectric(
            mur,
            ar,
            mu_chem;
            beta = beta_local,
            b = br,
            NH = Nr,
            volume = Float64(Nr),
            NC = 128,
            sigma_min = 0.0,
        )
        r256 = KPM.thermoelectric(
            mur,
            ar,
            mu_chem;
            beta = beta_local,
            b = br,
            NH = Nr,
            volume = Float64(Nr),
            NC = 256,
            sigma_min = 0.0,
        )
        rl = KPM.thermoelectric(
            mur,
            ar,
            mu_chem;
            beta = beta_local,
            b = br,
            NH = Nr,
            volume = Float64(Nr),
            kernel = lorentz,
            NC = 256,
            sigma_min = 0.0,
        )
        r128, r256, rl
    end
    # Observed S values (Jackson-128, Jackson-256, Lorentz-256) are
    # (-0.025771, -0.025898, -0.025718), differing by 0.49% and 0.70%.
    @test jackson128.S_over_kB_over_e ≈ jackson256.S_over_kB_over_e rtol=0.05
    @test lorentz256.S_over_kB_over_e ≈ jackson256.S_over_kB_over_e rtol=0.1
end

@testset "Haldane equal-energy KG excludes antisymmetric Hall response" begin
    Hh, Jxh, Jyh, area_h = haldane_model(6, 6; t = 1.0, t2 = 0.2, ϕ = π / 2, m = 0.0)
    Dh = size(Hh, 1)
    ah, bh, Hh_norm = KPM.normalizeH(Hh; center = true)
    NCh = 96
    psih = Matrix{ComplexF64}(I, Dh, Dh)
    muh_xy = KPM.kpm_2d(Hh_norm, Jxh, Jyh, NCh, Dh, Dh; psi_in = psih)

    sigma_xy = KPM.kubo_bastin_cond(muh_xy, ah, 0.0; b = bh, NH = Dh, area = area_h)
    # Finite-size/NC error in the Chern plateau is comfortably below this pin.
    @test abs(sigma_xy) ≈ 1.0 atol=0.05

    ti = Logging.with_logger(Logging.NullLogger()) do
        KPM.transport_integrals(
            muh_xy,
            ah,
            0.0;
            beta = 20.0,
            b = bh,
            NH = Dh,
            volume = area_h,
            NC = NCh,
        )
    end
    sigma_kg = KPM.transport_distribution(
        muh_xy,
        ah,
        0.0;
        b = bh,
        NH = Dh,
        volume = area_h,
        NC = NCh,
    )
    # The Fermi-sea Bastin antisymmetric response is invisible to the
    # equal-energy KG contraction by design: KG reconstructs only the
    # symmetric part and therefore vanishes in the insulating gap.
    # The 0.1 bounds distinguish this scope boundary without claiming convergence.
    @test abs(ti.L0) < 0.1
    @test abs(sigma_kg) < 0.1
end

@testset "review diagnostics and ED helper guards" begin
    @test_throws ArgumentError cubic_model(2)
    Htiny = Diagonal(ComplexF64[-1, 1])
    Jtiny = ComplexF64[0 1; -1 0]
    empty_ed = ed_transport_integrals(
        Htiny,
        Jtiny,
        Jtiny,
        1.0;
        mu_chem = 100.0,
        beta = 100.0,
        eta = 0.01,
    )
    @test empty_ed == (L0 = 0.0, L1 = 0.0, L2 = 0.0)

    # A deliberately under-resolved synthetic NC=8 moment set isolates the
    # negative-weight diagnostic from model- and platform-dependent ringing.
    NC_bad = 8
    mu_bad = zeros(ComplexF64, NC_bad, NC_bad)
    mu_bad[1, 1] = 1.0
    @test_logs (:warn, r"significant negative weight") match_mode=:any begin
        KPM.thermoelectric(
            mu_bad,
            a,
            b + 0.2a;
            beta = 4.0,
            b = b,
            NH = N,
            volume = vol,
            g_J = gJ,
            NC = NC_bad,
            sigma_min = 0.0,
        )
    end
end

# transport_distribution before the node-response reduction: per-node GEMM
# contraction of the prepared table (verbatim), same masking and prefactor.
function _kg_old_distribution(mu, a, E; b, NH, volume, g_J = 1.0, edge_cutoff = 1e-3,
    kernel = KPM.JacksonKernel, NC = min(size(mu)...))
    mu_tilde =
        KPM.maybe_to_host(KPM.mu2D_apply_kernel_and_h(mu[1:NC, 1:NC], NC, kernel))
    x = Float64.((E .- b) ./ a)
    sigma = zeros(Float64, length(x))
    inside = findall(abs.(x) .< 1 - edge_cutoff)
    xi = x[inside]
    contractions = zeros(Float64, length(xi))
    ns = 0:(NC-1)
    chunk = max(1, min(length(xi), cld(1_000_000, NC)))
    for lo = 1:chunk:length(xi)
        hi = min(lo + chunk - 1, length(xi))
        xs = transpose(view(xi, lo:hi))
        theta = acos.(xs)
        C = cos.(ns .* theta)
        U = mu_tilde * C
        contractions[lo:hi] .= vec(real.(sum(C .* U; dims = 1)))
    end
    sigma[inside] .= @. -(2 * g_J * NH) * contractions / (volume * a^2 * (1 - xi^2))
    return sigma, mu_tilde
end

@testset "node response: Kubo–Greenwood series vs the GEMM contraction" begin
    # per-energy tolerance 1e-15 S on the contraction, S = NC Σ|μ̃|
    function paired(mu, a, b, NH, E; kernel = KPM.JacksonKernel, NC = min(size(mu)...))
        kw = (; b = b, NH = NH, volume = vol, g_J = gJ, kernel = kernel, NC = NC)
        new = KPM.transport_distribution(mu, a, E; kw...)
        old, μt = _kg_old_distribution(mu, a, E; kw...)
        S = NC * sum(abs, μt)
        x = (E .- b) ./ a
        pref = @. 2 * gJ * NH / (vol * a^2 * (1 - x^2))
        return maximum(abs.(new - old) ./ (S .* pref))
    end
    E = b .+ a .* range(-0.995, 0.995; length = 301)
    worst = 0.0
    for NC_p in (256, 1024)
        ratio = paired(randn(Xoshiro(NC_p), ComplexF64, NC_p, NC_p), a, b, N, E)
        @test ratio <= 1e-15
        worst = max(worst, ratio)
    end
    @info "Kubo–Greenwood dense random" max_ratio_S = worst
    worst = 0.0
    mu_rect = randn(Xoshiro(11), ComplexF64, 300, 256)
    kv = [KPM.JacksonKernel, KPM.LorentzKernels(3.0)]
    for (kernel, NC_p) in ((kv, 256), (KPM.JacksonKernel, 200), (kv, 200))
        ratio = paired(mu_rect, a, b, N, E; kernel = kernel, NC = NC_p)
        @test ratio <= 1e-15
        worst = max(worst, ratio)
    end
    @info "Kubo–Greenwood per-axis kernels, truncated rectangular table" max_ratio_S =
        worst
    ratio = paired(exact_mu2D(H, J, a, b, 256), a, b, N, E)
    @test ratio <= 1e-15
    @info "Kubo–Greenwood exact moments NC=256" max_ratio_S = ratio
    ratio = paired(ComplexF32.(randn(Xoshiro(2), ComplexF64, 48, 48)), a, b, N, E)
    @test ratio <= 1e-15
    @info "Kubo–Greenwood ComplexF32 moments" max_ratio_S = ratio
end

@testset "node response: Kubo–Greenwood value vs a BigFloat double sum" begin
    # exact moments at NC = 256; reference: Re Σ_nm μ̃[n,m] T_n(x) T_m(x) on the
    # same Float64 table in 256-bit arithmetic, at interior energies where Σ is
    # not small (|Σ| > 1e-2 max over the grid)
    NC_b = 256
    mu_b = exact_mu2D(H, J, a, b, NC_b)
    μt = Complex{BigFloat}.(KPM.maybe_to_host(KPM.mu2D_apply_kernel_and_h(mu_b, NC_b,
        KPM.JacksonKernel)))
    Eg = collect(b .+ a .* range(-0.8, 0.8; length = 161))
    ref = setprecision(BigFloat, 256) do
        map(Eg) do E
            x = (big(E) - b) / a
            C = cos.((0:(NC_b-1)) .* acos(x))
            t = real(transpose(C) * μt * C)
            Float64(-(2 * gJ * N) * t / (vol * a^2 * (1 - x^2)))
        end
    end
    sel = abs.(ref) .> 1e-2 * maximum(abs, ref)
    @test count(sel) >= 5
    new = KPM.transport_distribution(mu_b, a, Eg[sel]; b = b, NH = N, volume = vol,
        g_J = gJ)
    @test all(isapprox.(new, ref[sel]; rtol = 1e-9))
    @info "Kubo–Greenwood vs BigFloat" n_energies = count(sel) max_rel =
        maximum(abs.(new - ref[sel]) ./ abs.(ref[sel]))
end

@testset "node response: TransportResponse reuse and typed construction" begin
    kw = (; b = b, NH = N, volume = vol, g_J = gJ)
    resp = KPM.transport_response(mu2D, a; b = b, NH = N)
    @test resp isa KPM.TransportResponse
    @test length(resp.q) == 2NC - 1 && (resp.a, resp.b, resp.NH) == (a, b, N)
    @test KPM.transport_distribution(resp, E_test; volume = vol, g_J = gJ) ==
          KPM.transport_distribution(mu2D, a, E_test; kw...)
    @test KPM.transport_distribution(resp, E_test[2]; volume = vol, g_J = gJ) ==
          KPM.transport_distribution(mu2D, a, E_test[2]; kw...)
    Logging.with_logger(Logging.NullLogger()) do
        for mu_chem in (b - 0.3a, b + 0.1a), beta in (4.0, 12.0)
            ti_new =
                KPM.transport_integrals(resp, mu_chem; beta, volume = vol, g_J = gJ)
            @test ti_new == KPM.transport_integrals(mu2D, a, mu_chem; beta, kw...)
            t_new = KPM.thermoelectric(resp, mu_chem; beta, volume = vol, g_J = gJ)
            t_old = KPM.thermoelectric(mu2D, a, mu_chem; beta, kw...)
            @test all(
                getfield(t_new, f) === getfield(t_old, f) for
                f in fieldnames(KPM.ThermoelectricResult)
            )
        end
    end
    @test length(KPM.transport_response(mu2D, a; b = b, NH = N, NC = 20).q) == 39
    @test (@test_logs (:warn,
        r"NC=100 exceeds the number of moments; decreased to 64\.") KPM.transport_response(
        mu2D, a; b = b, NH = N, NC = 100)).q == resp.q

    m = KPM.ConductivityMoments(mu2D, a, b, N, 1)
    rm = KPM.transport_response(m)
    @test rm.q == resp.q && (rm.a, rm.b, rm.NH) == (resp.a, resp.b, resp.NH)
    @test KPM.transport_distribution(rm, E_test; volume = vol) ==
          KPM.transport_distribution(m, E_test; volume = vol)
    @test_throws ArgumentError KPM.transport_response(m; b = 0.0)
    @test_throws ArgumentError KPM.transport_response(m; NH = 3)
    @test_throws ArgumentError KPM.transport_response(mu2D, -a; NH = N)
    @test_throws ArgumentError KPM.transport_response(mu2D, a; NH = N, NC = 0)
    @test_throws ArgumentError KPM.transport_distribution(resp, [Inf]; volume = vol)
    @test_throws ArgumentError KPM.transport_integrals(
        resp,
        b;
        beta = Inf,
        volume = vol,
    )

    for N1 in (1, 2)
        mu1 = randn(Xoshiro(N1), ComplexF64, N1, N1)
        r1 = KPM.transport_response(mu1, a; b = b, NH = N)
        @test length(r1.q) == 2N1 - 1
        s1 = KPM.transport_distribution(r1, E_test; volume = vol)
        s1_old, _ = _kg_old_distribution(mu1, a, E_test; b = b, NH = N, volume = vol)
        @test s1 ≈ s1_old rtol = 1e-12
    end
end

@testset "node response: argument checks precede the reduction; type invariants" begin
    calls = Ref(0)
    counting(n, N) = (calls[] += 1; 1.0)
    mu = ones(ComplexF64, 3, 3)
    base = (; NH = 1, NC = 5, kernel = counting)
    for bad in ((; volume = -1.0), (; volume = 1.0, g_J = 0.0),
        (; volume = 1.0, edge_cutoff = 1.0))
        @test_throws ArgumentError KPM.transport_distribution(mu, 1.0, [0.1]; base...,
            bad...)
    end
    @test_throws ArgumentError KPM.transport_distribution(mu, 1.0, [Inf]; base...,
        volume = 1.0)
    for bad in ((; beta = 1.0, volume = -1.0), (; beta = 0.0, volume = 1.0),
        (; beta = 1.0, volume = 1.0, quad_N = 0))
        @test_throws ArgumentError KPM.transport_integrals(mu, 1.0, 0.1; base...,
            bad...)
        @test_throws ArgumentError KPM.thermoelectric(mu, 1.0, 0.1; base..., bad...)
    end
    @test_throws ArgumentError KPM.thermoelectric(mu, 1.0, NaN; base..., beta = 1.0,
        volume = 1.0)
    m = KPM.ConductivityMoments(mu, 1.0, 0.0, 1, 1)
    M = [m m; m m]
    @test_throws ArgumentError KPM.thermoelectric(M, 0.1; beta = 1.0, volume = -1.0,
        kernel = counting)
    @test calls[] == 0

    @test KPM.TransportResponse([1.0], 1.0, 0.0, 1) isa KPM.TransportResponse
    @test_throws ArgumentError KPM.TransportResponse(Float64[], 1.0, 0.0, 1)
    @test_throws ArgumentError KPM.TransportResponse([1.0, 1.0], 1.0, 0.0, 1)
    @test_throws ArgumentError KPM.TransportResponse([1.0], 0.0, 0.0, 1)
    @test_throws ArgumentError KPM.TransportResponse([1.0], Inf, 0.0, 1)
    @test_throws ArgumentError KPM.TransportResponse([1.0], 1.0, Inf, 1)
    @test_throws ArgumentError KPM.TransportResponse([1.0], 1.0, 0.0, -1)
end

@testset "NC beyond the stored table is clamped with a warning; NC ≤ 0 throws" begin
    fields(x) = Tuple(getfield(x, f) for f in fieldnames(typeof(x)))
    m = KPM.ConductivityMoments(mu2D, a, b, N, 1)
    z = KPM.ConductivityMoments(zero(mu2D), a, b, N, 1)
    # 1/beta above the Jackson resolution pi*a/NC and a thermal window well
    # inside the band: the NC warning is the only log
    mu_chem, beta = b, 2.5
    # explicit quad_N: its default follows the requested, not the clamped, NC
    q = (; quad_N = 8NC)
    calls = (
        ("transport_response", kw -> fields(KPM.transport_response(mu2D, a; b, NH = N,
            kw...))),
        ("transport_response", kw -> fields(KPM.transport_response(m; kw...))),
        ("transport_distribution", kw -> KPM.transport_distribution(mu2D, a, E_test;
            b, NH = N, volume = vol, kw...)),
        ("transport_distribution", kw -> KPM.transport_distribution(m, E_test;
            volume = vol, kw...)),
        ("transport_integrals", kw -> KPM.transport_integrals(mu2D, a, mu_chem; beta,
            b, NH = N, volume = vol, q..., kw...)),
        ("transport_integrals", kw -> KPM.transport_integrals(m, mu_chem; beta,
            volume = vol, q..., kw...)),
        ("thermoelectric", kw -> fields(KPM.thermoelectric(mu2D, a, mu_chem; beta, b,
            NH = N, volume = vol, q..., kw...))),
        ("thermoelectric", kw -> fields(KPM.thermoelectric(m, mu_chem; beta,
            volume = vol, q..., kw...))),
        ("thermoelectric", kw -> fields(KPM.thermoelectric([m z; z m], mu_chem; beta,
            volume = vol, q..., kw...))),
    )
    ncwarn(name, req, used) =
        Regex("$name: NC=$req exceeds the number of moments; decreased to $used\\.")
    for (name, f) in calls
        clamped = @test_logs (:warn, ncwarn(name, NC + 5, NC)) f((; NC = NC + 5))
        @test isequal(clamped, f((;)))
        @test_logs f((; NC = NC - 4))
        @test_throws ArgumentError f((; NC = 0))
        @test_throws ArgumentError f((; NC = -1))
    end

    # rectangular tables: the shorter axis bounds NC, whichever axis it is
    for mu_r in (mu2D[:, 1:40], mu2D[1:40, :])
        rect = (
            ("transport_response", NC -> fields(KPM.transport_response(mu_r, a; b,
                NH = N, NC))),
            ("transport_distribution", NC -> KPM.transport_distribution(mu_r, a, E_test;
                b, NH = N, volume = vol, NC)),
        )
        for (name, f) in rect
            clamped = @test_logs (:warn, ncwarn(name, 70, 40)) f(70)
            @test isequal(clamped, f(40))
            @test_logs f(30)
        end
    end
end
