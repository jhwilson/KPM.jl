using Test
using KPM
using LinearAlgebra
using SparseArrays

function bdg_dense(h, mu, U, n, D; hole_convention)
    N = size(h, 1)
    ξ = Matrix{ComplexF64}(h) - mu * I - Diagonal(U .* n ./ 2)
    hole = hole_convention === :conjugate ? -conj(ξ) : -ξ
    return Matrix{ComplexF64}(
        [
            ξ Matrix{ComplexF64}(D);
            adjoint(Matrix{ComplexF64}(D)) hole
        ],
    )
end

function kitaev_ring(N; t = 1.0, Delta_p = 0.3)
    h = zeros(ComplexF64, N, N)
    D = zeros(ComplexF64, N, N)
    for i = 1:N
        j = mod1(i + 1, N)
        h[i, j] = -t
        h[j, i] = -t
        D[i, j] = Delta_p
        D[j, i] = -Delta_p
    end
    return sparse(h), sparse(D)
end

@testset "Kitaev pairing operator action" begin
    N = 6
    h, D = kitaev_ring(N; t = 1.0, Delta_p = 0.3)
    mu = 0.4
    U = zeros(N)
    n = zeros(N)
    op = KPM.BdGOperator(h; mu = mu, U = U, n = n, D = D, hole_convention = :conjugate)
    Hd = bdg_dense(h, mu, U, n, D; hole_convention = :conjugate)

    x = ComplexF64[sin(i) + im * cos(2i) for i = 1:2N]
    y = ComplexF64[cos(i / 2) - im * sin(3i) for i = 1:2N]
    α = 1.3 - 0.2im
    β = 0.7 + 0.1im
    @test mul!(copy(y), op, x, α, β) ≈ α * Hd * x + β * y atol=1e-12
    @test mul!(copy(y), op, x) ≈ Hd * x atol=1e-12

    A = sparse(
        ComplexF64[
            0 0.2 + 0.4im 0 0 0 0;
            0 0 0.3 - 0.2im 0 0 0;
            0 0 0 0 0.1 + 0.5im 0;
            0 0 0 0 0 0.6 - 0.1im;
            0.2im 0 0 0 0 0;
            0 0 0.4 - 0.3im 0 0 0
        ],
    )
    h_complex = sparse((A + A') / 2)
    D_complex = sparse(
        ComplexF64[
            0 0.1 + 0.2im 0 0 0 0.3im;
            -0.4im 0 0.5 0 0 0;
            0 0.2im 0 0.1 0 0;
            0 0 0.3im 0 0.4 - 0.2im 0;
            0.2 0 0 0 0 0.1im;
            0 0.3 0 0.2im 0 0
        ],
    )
    U_complex = [0.2, 0.4, 0.1, 0.3, 0.6, 0.5]
    n_complex = [0.7, 0.2, 0.9, 0.4, 0.1, 0.6]
    op_complex = KPM.BdGOperator(
        h_complex;
        mu = 0.17,
        U = U_complex,
        n = n_complex,
        D = D_complex,
        hole_convention = :conjugate,
    )
    Hd_complex = bdg_dense(
        h_complex,
        0.17,
        U_complex,
        n_complex,
        D_complex;
        hole_convention = :conjugate,
    )
    @test mul!(copy(y), op_complex, x, α, β) ≈ α * Hd_complex * x + β * y atol=1e-12
    @test mul!(copy(y), op_complex, x) ≈ Hd_complex * x atol=1e-12
end

@testset "Kitaev parity-resolved particle-hole symmetry" begin
    N = 6
    h, D_odd = kitaev_ring(N; t = 1.0, Delta_p = 0.3)
    U = zeros(N)
    n = zeros(N)
    Hd = bdg_dense(h, 0.4, U, n, D_odd; hole_convention = :conjugate)
    τx = [zeros(N, N) I; I zeros(N, N)]
    τy = [zeros(N, N) -im * I; im * I zeros(N, N)]
    @test τx * conj(Hd) * τx ≈ -Hd atol=1e-12
    ev_odd = sort(eigvals(Hermitian(Hd)))
    @test ev_odd ≈ -reverse(ev_odd) atol=1e-10

    D_even = Matrix{ComplexF64}(D_odd)
    D_even .= abs.(D_even)
    Hd_even = bdg_dense(h, 0.4, U, n, D_even; hole_convention = :conjugate)
    @test τy * conj(Hd_even) * τy ≈ -Hd_even atol=1e-12

    # A uniform real onsite component has an accidental momentum-block ±E
    # pairing on this translation-invariant ring. Break that special case so
    # this gate exercises generic mixed parity without either PH symmetry.
    D_mixed = Diagonal(ComplexF64[0.25, 0.0, 0.5, 0.1, 0.4, 0.05]) + D_odd
    Hd_mixed = bdg_dense(h, 0.4, U, n, D_mixed; hole_convention = :conjugate)
    ev_mixed = sort(eigvals(Hermitian(Hd_mixed)))
    @test maximum(abs.(ev_mixed .+ reverse(ev_mixed))) > 1e-3

    op_mixed = KPM.BdGOperator(
        h;
        mu = 0.4,
        U = U,
        n = n,
        D = D_mixed,
        hole_convention = :conjugate,
    )
    rad = KPM.spectral_radius(op_mixed)[1]
    @test rad > 0
    Hs = KPM.ScaledOperator(op_mixed, 2 * rad / (2 - 0.2), 0.0)
    @test KPM.chebyshev_stability_probe(Hs, 2N, 256) <= 1.5
end

@testset "Kitaev ring dispersion" begin
    N = 64
    t = 1.0
    mu = 0.5
    Delta_p = 0.3
    h, D = kitaev_ring(N; t = t, Delta_p = Delta_p)
    Hd = bdg_dense(h, mu, zeros(N), zeros(N), D; hole_convention = :conjugate)
    k = 2π .* (0:(N-1)) ./ N
    E = sqrt.((2t .* cos.(k) .+ mu) .^ 2 .+ 4Delta_p^2 .* sin.(k) .^ 2)
    @test eigvals(Hermitian(Hd)) ≈ sort(vcat(E, -E)) atol=1e-10
end

@testset "BdG pairing operator API contract" begin
    N = 4
    h, D = kitaev_ring(N; Delta_p = 0.2)
    Delta = ComplexF64[0.1, 0.2im, -0.3, 0.4-0.1im]
    op_onsite = KPM.BdGOperator(h; mu = 0.0, U = 0.0, Delta = Delta)
    @test op_onsite.D isa Diagonal
    @test op_onsite.Δ == Delta
    @test_throws ArgumentError KPM.BdGOperator(h; mu = 0.0, U = 0.0, Delta = Delta, D = D)
    h_bound = sparse(1.0I, 2, 2)
    h_hole_bound = sparse(100.0I, 2, 2)
    @test_throws ArgumentError KPM.BdGOperator(
        h_bound;
        mu = 0.0,
        U = 0.0,
        h_hole = h_hole_bound,
        hole_convention = :conjugate,
    )

    op_bond = KPM.BdGOperator(h; mu = 0.0, U = 0.0, D = D, hole_convention = :conjugate)
    @test_throws ArgumentError op_bond.Δ
    @test_throws ArgumentError KPM.bdg_solve!(op_bond; beta = 1.0)
    op_alias =
        KPM.BdGOperator(h; mu = 0.0, U = 0.0, Delta = Delta, hole_convention = :singlet)
    @test op_alias.hole_convention === :conjugate

    pos = reshape(collect(0.0:3.0), :, 1)
    q = [0.0]
    @test KPM.nambu_current_q(h, pos, q; hole_convention = :conjugate) ==
          KPM.nambu_current_q(h, pos, q; hole_convention = :singlet)
end

@testset "Kitaev ring stiffness: full Nambu layout needs g_J = 1/2" begin
    # Independent reference: the many-body free energy of the spinless ring in
    # its 2^N Fock space, H(A) = Σ_ij h_ij e^{iA d_ij} c†_i c_j - μ Σ n_i
    # + Σ_i (Δ c†_i c†_{i+1} + h.c.), so Ds/π = (F''_SC - F''_N) / N at q = 0.
    N = 4
    mu = -0.3
    beta = 6.0
    Delta_p = 0.35
    h, D = kitaev_ring(N; t = 1.0, Delta_p = Delta_p)
    pos = reshape(collect(0.0:(N-1)), N, 1)
    disp(i, j) = [mod(pos[i, 1] - pos[j, 1] + N / 2, N) - N / 2]

    # Jordan–Wigner creation operators; mode m is bit m-1.
    cdag = map(1:N) do m
        C = zeros(2^N, 2^N)
        for s = 0:(2^N-1)
            iszero((s >> (m - 1)) & 1) || continue
            C[(s|(1<<(m-1)))+1, s+1] = (-1)^count_ones(s & ((1 << (m - 1)) - 1))
        end
        C
    end
    function fock_hamiltonian(A, Δ)
        H = zeros(ComplexF64, 2^N, 2^N)
        for i = 1:N
            j = mod1(i + 1, N)
            for (a, b) in ((i, j), (j, i))
                H .+= h[a, b] * cis(A * disp(a, b)[1]) .* (cdag[a] * cdag[b]')
            end
            H .-= mu .* (cdag[i] * cdag[i]')
            P = Δ .* (cdag[i] * cdag[j])
            H .+= P .+ P'
        end
        return H
    end
    function fock_free_energy(A, Δ)
        E = eigvals(Hermitian(fock_hamiltonian(A, Δ)))
        return minimum(E) - log(sum(exp.(-beta .* (E .- minimum(E))))) / beta
    end
    # Diamagnetic reference: thermal <∂²H/∂A²>/N at A = 0, with
    # ∂²H/∂A² = -Σ d_ab² h_ab c†_a c_b exactly (pairing is rigid).
    d2H = zeros(ComplexF64, 2^N, 2^N)
    for i = 1:N, (a, b) in ((i, mod1(i + 1, N)), (mod1(i + 1, N), i))
        d2H .-= disp(a, b)[1]^2 * h[a, b] .* (cdag[a] * cdag[b]')
    end
    function fock_diamagnetic(Δ)
        E, V = eigen(Hermitian(fock_hamiltonian(0.0, Δ)))
        w = exp.(-beta .* (E .- minimum(E)))
        return real(sum(w .* diag(V' * d2H * V))) / sum(w) / N
    end
    δ = 1e-3
    curvature(Δ) =
        (fock_free_energy(δ, Δ) - 2fock_free_energy(0.0, Δ) + fock_free_energy(-δ, Δ)) / δ^2
    reference = (curvature(Delta_p) - curvature(0.0)) / N

    op = KPM.BdGOperator(h; mu = mu, U = 0.0, D = D, hole_convention = :conjugate)
    r = KPM.superfluid_stiffness(
        op,
        pos,
        [0.0];
        disp = disp,
        beta = beta,
        eta = 0.0,
        NC = 512,
        psi_in = Matrix{ComplexF64}(I, 2N, 2N),
        volume = N,
        g_J = 1 / 2,
        include_diamagnetic = true,
    )
    println(
        "Kitaev ring stiffness: Fock-space curvature=$(reference), KPM(g_J=1/2)=$(r.Ds_over_pi_complete), relerr=$(abs(r.Ds_over_pi_complete - reference) / reference)",
    )
    # The residual is the NC = 512 Jackson broadening (it falls ~4x per NC
    # doubling); the finite-difference error is ~1e-6.
    @test r.Ds_over_pi_complete ≈ reference rtol=1e-3
    # Each diamagnetic term separately, so a wrong g_J there alone fails too.
    @test r.Dia_SC ≈ fock_diamagnetic(Delta_p) rtol=1e-6
    @test r.Dia_N ≈ fock_diamagnetic(0.0) rtol=1e-6
end
