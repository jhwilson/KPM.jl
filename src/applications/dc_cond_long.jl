using Logging
using LinearAlgebra
using SparseArrays

"""
    dc_long(H_norm, Jα, a, NC_all, NR, NH; Ef=0.0, b=0.0, kernel=JacksonKernel,
            psi_in=nothing, avg_NR=true, verbose=0, ψr, ψ0, ψall_r)

Bare Chebyshev Fermi-surface sum for the longitudinal DC conductivity along
`Jα`, at several truncation orders `NC_all` from one Chebyshev recurrence.
Without forming the 2D moment matrix it evaluates

    c(NC) = (1/(NR a)) Σ_r ⟨r| A_NC Jα A_NC Jα |r⟩,
    A_NC = Σ_{n<NC} g_n h_n T_n(x_F) T_n(H_norm),   x_F = (Ef - b)/a,

with `g_n = kernel(n, NC)` and `h_0 = 1`, `h_{n>0} = 2`. With unit-norm
probes this estimates
`π² (1 - x_F²)/(D a) · Tr[Jα δ(x_F - H_norm) Jα δ(x_F - H_norm)]` with the
kernel-broadened δ. For the same probes it is exactly the per-probe
estimator of

    dc_cond_single(kpm_2d(H_norm, Jα, Jα, NC, NR, NH; psi_in), a, Ef;
                   b, kernel, NC)

so the two agree to roundoff (`test/dc_long_test.jl`). Like `dc_cond_single`
it is **not** in physical units; at T = 0 the Kubo–Greenwood conductivity in
e²/h (d = 2, area `A`, degeneracy `g_J`) is
`-2 g_J D/(A a (1 - x_F²)) · real(c)`, which is what `transport_distribution`
returns from the 2D moments with `edge_cutoff = 0`.

Arguments: `H_norm = (H - b I)/a` is the rescaled Hamiltonian (see
`normalizeH`) and must be Hermitian; a `Hermitian`/`Symmetric` wrapper is
read with its full meaning. `Jα` is used exactly as passed: with the
package's bond current `(Jα)_ij = H_ij (r_i - r_j)_α` built from the
**unrescaled** H (anti-Hermitian, Jα = iħv_α), `c` is
`-π²(1 - x_F²)/(D a) · Tr[v δ v δ]`, non-positive for a positive kernel
(Jackson, Lorentz) up to stochastic error — the same sign as
`dc_cond_single`. `a`, `b`, `Ef` are physical energies; `|x_F| < 1` is
required. `NC_all` may be in any order (each
`NC ≥ 2`); `NR` is the number of probe columns and `NH` the dimension of H.
`kernel` is a single damping-kernel function `kernel(n, NC)`.

Probes: `psi_in` (`NH × NR`, unit-norm columns for a `Tr/D` estimate)
defaults to random-phase vectors.

Returns a `ComplexF64` vector ordered as `NC_all`, or, with `avg_NR=false`,
an `length(NC_all) × NR` matrix of per-probe values whose row means are the
averaged result. `verbose ≥ 1` shows a progress bar.

Workspaces (overwritten): `ψr` (`NH × 2NR × length(NC_all)`) holds the
accumulated `A_NC [ψ, Jα ψ]`, `ψ0` (`NH × 2NR`) the start block and `ψall_r`
(`NH × 2NR × 2`) the recurrence ring buffer; all `dt_cplx`, allocated on the
active device by default. The three must be independent storage: workspaces
that share memory throw an `ArgumentError` before any of them is written.

Device: `H_norm` and `Jα` are materialized as plain sparse matrices on the
host and then moved to the active device (a `Hermitian`-wrapped CuSparse
`mul!` multiplies only the stored triangle). The recurrence, accumulation and
final contractions run on the device; the result is returned on the host.
"""
function dc_long(
    H,
    Jα,
    H_rescale_factor,
    NC_all::Vector{Int64},
    NR::Int64,
    NH::Int64;
    verbose = 0,
    psi_in = nothing,
    kernel = KPM.JacksonKernel,
    Ef::Real = 0.0,
    b::Real = 0.0,
    # workspace kwargs
    ψr = maybe_on_device_zeros(dt_cplx, NH, NR * 2, length(NC_all)),
    ψ0 = maybe_on_device_zeros(dt_cplx, NH, NR * 2),
    ψall_r = maybe_on_device_zeros(dt_cplx, NH, NR * 2, 2),
    avg_NR = true,
)
    kernel isa AbstractArray &&
        throw(ArgumentError("dc_long: kernel must be a single function, not a vector."))
    # the accumulation runs all output slots concurrently with the recurrence
    # slot as source, so shared storage would make the result schedule-dependent
    (
        Base.mightalias(ψr, ψ0) ||
        Base.mightalias(ψr, ψall_r) ||
        Base.mightalias(ψ0, ψall_r)
    ) && throw(
        ArgumentError("dc_long: workspaces ψr, ψ0 and ψall_r must not share memory."),
    )
    check_hermitian(H, "dc_long")
    H_rescale_factor = KPM.dt_real(H_rescale_factor)
    # centre before narrowing: Float64(Ef) - b can lose a small offset from a large b
    Ef_tilde = KPM.dt_real((Ef - b) / H_rescale_factor)
    abs(Ef_tilde) < 1 || throw(
        ArgumentError("dc_long: (Ef - b)/a = $Ef_tilde must lie inside (-1, 1)."),
    )
    all(>=(2), NC_all) ||
        throw(ArgumentError("dc_long: every entry of NC_all must be at least 2."))
    NC_sort_i = sortperm(NC_all, rev = true)
    NC_all = NC_all[NC_sort_i]
    NC_max = maximum(NC_all)

    # row k, column n: weight of T_{n-1} for NC_all[k]; columns n > NC_all[k]
    # are never read (the per-n cutoff NC_idx_max skips them)
    ns = (0:(NC_max-1))'
    hn_Tn = hn.(ns) .* chebyshevT_accurate.(ns, Ef_tilde)
    kernel_Tn = maybe_to_device(kernel.(ns, NC_all) .* hn_Tn)

    if isnothing(psi_in)
        psi_in = exp.(maybe_on_device_rand(dt_real, size(H, 1), NR) * 2im * pi);
        normalize_by_col(psi_in, NR)
    end
    psi_in = maybe_to_device(psi_in)

    # plain matrices only on the device: mul! through a Hermitian-wrapped
    # CuSparseMatrixCSR multiplies by the stored triangle only
    H = maybe_to_device(sparse(H), dt_cplx)
    Jα = maybe_to_device(sparse(Jα), dt_cplx)

    fill!(ψr, 0)

    # generate all views
    ψall_r_views = map(x -> view(ψall_r, :, :, x), 1:2)
    ψr_views = map(x -> view(ψr, :, :, x), 1:length(NC_all))
    kernel_Tn_views = map(x -> view(kernel_Tn, :, x), 1:NC_max)

    # right start
    view(ψ0, :, 1:NR) .= psi_in
    @debug "$(size(psi_in)), $(size(Jα)), $(size(ψ0))"
    mul!(view(ψ0, :, (NR+1):(2*NR)), Jα, psi_in)

    # loop over r
    n = 1 # THIS IS g0, T0, etc.
    ψall_r_views[r2_i(n)] .= ψ0
    NC_idx_max = findlast(i -> i >= n, NC_all)
    broadcast_assign!(ψr, ψr_views, ψall_r_views[r2_i(n)], kernel_Tn_views[n], NC_idx_max)

    n = 2
    mul!(ψall_r_views[r2_i(n)], H, ψall_r_views[r2_ip(n)])
    NC_idx_max = findlast(i -> i >= n, NC_all)
    broadcast_assign!(ψr, ψr_views, ψall_r_views[r2_i(n)], kernel_Tn_views[n], NC_idx_max)

    n_enum = 3:NC_max
    if verbose >= 1
        println("loop over n=3:$(NC_max)")
        n_enum = ProgressBar(n_enum)
    end
    for n in n_enum
        chebyshev_iter_single(H, ψall_r_views[r2_i(n)], ψall_r_views[r2_ip(n)])
        # output is stored at r2_i(n) === r2_ipp(n)

        NC_idx_max = findlast(i -> i >= n, NC_all)
        broadcast_assign!(ψr, ψr_views, ψall_r_views[r2_i(n)], kernel_Tn_views[n], NC_idx_max)
    end

    ψr_views_1 = map(x -> view(ψr, :, 1:NR, x), 1:length(NC_all))
    ψr_views_2 = map(x -> view(ψr, :, (NR+1):(2*NR), x), 1:length(NC_all))

    if avg_NR
        cond = on_host_zeros(dt_cplx, length(NC_all))
        for (NCi, NC_orig_i) in enumerate(NC_sort_i)
            # mul-then-dot (the generic 3-arg dot scalar-indexes on the GPU)
            cond[NC_orig_i] = dot(ψr_views_1[NCi], Jα * ψr_views_2[NCi])
        end
        cond ./= NR
    else
        cond = on_host_zeros(dt_cplx, length(NC_all), NR)
        for (NCi, NC_orig_i) in enumerate(NC_sort_i)
            for NRi = 1:NR
                cond[NC_orig_i, NRi] =
                    dot(view(ψr_views_1[NCi], :, NRi), Jα * view(ψr_views_2[NCi], :, NRi))
            end
        end
    end

    return cond / H_rescale_factor
end

# broadcast_assign! and its helpers moved to src/utils/chebyshev_action.jl
