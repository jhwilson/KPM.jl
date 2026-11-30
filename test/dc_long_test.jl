using Test
using LinearAlgebra
using SparseArrays
using Random
using KPM

# dc_long against the bare Fermi-surface sum dc_cond_single on 2D moments of
# the same (Jα, Jα). With identity probes the trace is exact, so the moments
# come from an independent eigendecomposition; with random probes dc_long and
# kpm_2d evaluate the same per-probe estimator, so they agree to roundoff too.

# Exact mu2D[n, m] = Tr[Ja T_m(H̃) Jb T_n(H̃)] / N, H̃ = (H - b)/a.
function dc_long_exact_mu2D(H, Ja, Jb, a, b, NC)
    N = size(H, 1)
    F = eigen(Hermitian(Matrix((H - b * I) / a)))
    A = F.vectors' * Matrix(Ja) * F.vectors
    B = F.vectors' * Matrix(Jb) * F.vectors
    θ = acos.(F.values)
    C = [cos((n - 1) * θ[i]) for i = 1:N, n = 1:NC]
    return (transpose(C) * (A .* transpose(B)) * C) ./ N
end

# Open chain with NN hopping t, NNN hopping t2 (breaks particle-hole symmetry)
# and onsite disorder W; bond current (Jx)_ij = H_ij (x_i - x_j).
function dc_long_chain(N; t = 1.0, t2 = 0.0, W = 0.0, rng = Xoshiro(1))
    H = spdiagm(
        0 => ComplexF64.(W .* (rand(rng, N) .- 0.5)),
        1 => fill(-t + 0im, N - 1),
        -1 => fill(-t + 0im, N - 1),
        2 => fill(-t2 + 0im, N - 2),
        -2 => fill(-t2 + 0im, N - 2),
    )
    I_, J_, V_ = findnz(H)
    Jx = sparse(I_, J_, V_ .* (I_ .- J_), N, N)
    return H, Jx
end

@testset "dc_long == dc_cond_single (exact trace)" begin
    N = 40
    H, Jx = dc_long_chain(N; W = 1.0, rng = Xoshiro(3))
    a = 1.05 * opnorm(Matrix(H))
    Hn = H / a
    NC_all = [32, 48, 24]            # unsorted on purpose
    mu = dc_long_exact_mu2D(H, Jx, Jx, a, 0.0, maximum(NC_all))
    psi = Matrix{ComplexF64}(I, N, N)
    for Ef in (0.0, 0.37, -0.81)
        cl = KPM.dc_long(Hn, Jx, a, NC_all, N, N; psi_in = copy(psi), Ef = Ef)
        ref = [KPM.dc_cond_single(mu, a, Ef; NC = NC) for NC in NC_all]
        @test cl ≈ ref rtol = 1e-10
    end
end

@testset "dc_long: centred rescaling at a physical Ef" begin
    N = 40
    H, Jx = dc_long_chain(N; t2 = 0.35, W = 0.8, rng = Xoshiro(4))
    ev = eigvals(Hermitian(Matrix(H)))
    a = (ev[end] - ev[1]) / 1.9
    b = (ev[end] + ev[1]) / 2
    @test abs(b) > 0.1 * a
    Hn = (H - b * I) / a
    NC_all = [40, 20]
    mu = dc_long_exact_mu2D(H, Jx, Jx, a, b, maximum(NC_all))
    psi = Matrix{ComplexF64}(I, N, N)
    for Ef in (b + 0.4a, b - 0.55a)
        cl = KPM.dc_long(Hn, Jx, a, NC_all, N, N; psi_in = copy(psi), Ef = Ef, b = b)
        ref = [KPM.dc_cond_single(mu, a, Ef; b = b, NC = NC) for NC in NC_all]
        @test cl ≈ ref rtol = 1e-10
    end
    @test_throws ArgumentError KPM.dc_long(Hn, Jx, a, NC_all, N, N; Ef = b + a, b = b)
end

@testset "dc_long: random probes, kernels, per-probe output" begin
    N = 64
    NR = 5
    H, Jx = dc_long_chain(N; W = 1.5, rng = Xoshiro(5))
    a = 1.05 * opnorm(Matrix(H))
    Hn = H / a
    NC_all = [16, 32]
    Ef = 0.29
    psi = exp.(2im * pi * rand(Xoshiro(6), N, NR))
    KPM.normalize_by_col(psi, NR)
    mu = KPM.kpm_2d(Hn, Jx, Jx, maximum(NC_all), NR, N; psi_in = copy(psi))

    dcl(Hm; kw...) = KPM.dc_long(Hm, Jx, a, NC_all, NR, N; psi_in = copy(psi), kw...)
    for kernel in (KPM.JacksonKernel, KPM.LorentzKernels(4.0))
        ref = [KPM.dc_cond_single(mu, a, Ef; kernel = kernel, NC = NC) for NC in NC_all]
        @test dcl(Hn; Ef = Ef, kernel = kernel) ≈ ref rtol = 1e-10
    end

    c_avg = dcl(Hn; Ef = Ef)
    c_each = dcl(Hn; Ef = Ef, avg_NR = false)
    @test size(c_each) == (length(NC_all), NR)
    @test vec(sum(c_each; dims = 2)) ./ NR ≈ c_avg rtol = 1e-12

    # a Hermitian wrapper means the full matrix, not its stored triangle
    Hu = Hermitian(sparse(triu(Hn)), :U)
    @test dcl(Hu; Ef = Ef) ≈ c_avg rtol = 1e-12

    Hbad = copy(Hn)
    Hbad[1, 2] += 0.1
    @test_throws ArgumentError dcl(Hbad)
    @test_throws ArgumentError dcl(Hn; kernel = [KPM.JacksonKernel, KPM.JacksonKernel])
end
