using DocStringExtensions
using ProgressBars
using ForwardDiff
using Logging
include("dc_cond_util.jl")
include("dc_cond_long.jl")

"""
$(METHODLIST)

Kubo–Bastin conductivity integrand at the energies `E` (physical units):
dσ(E) = Re[Σ_nm Γnm(x) μ̃nm] / ((1-x²)² a²) with x = (E - b)/a. Pass `b` when
the rescaling was centered. `dE_order ≥ 1` returns energy derivatives of any
order via nested ForwardDiff derivatives.

Units: the physical conductivity is the Fermi-weighted integral of this
quantity,

    σ_αβ(Ef) = -(2 e²/h) · (D/(A a)) · ∫ dE f(E) dσ(E),

with D the Hilbert-space dimension and A the sample area — this is what
[`kubo_bastin_cond`](@ref) evaluates (with a Fermi-level-adapted quadrature
rather than a uniform E grid); prefer it for absolute values.

  - `H_rescale_factor` is the normalization of H.

  - `NC` : truncate to the first NC×NC moments (default `0`: all); the kernel
    is evaluated at order NC, so this equals passing `μ[1:NC, 1:NC]`. `NC`
    above the smaller table dimension is reduced to it with a warning;
    negative `NC` throws an `ArgumentError`.
"""
function d_dc_cond end

"""
$(METHODLIST)

Bare Chebyshev Fermi-surface sum at the band center (Garcia et al. Supp.
Eq. 25 structure): Σ_{nm} μ̃nm Tn(0) Tm(0) / a. Proportional to the
longitudinal Kubo–Greenwood conductivity at Ef = b, but **not** in physical
units — the D/A, (1-x_F²) and e²/h factors are not included. For an
absolutely normalized, ED-validated conductivity use [`kubo_bastin_cond`](@ref).

`NC` (default `size(mu, 1)`) truncates to the first NC×NC moments. A value
above the smaller table dimension is reduced to it with a warning, so a table
with a shorter second axis warns at the default; `NC ≤ 0` throws an
`ArgumentError`.
"""
function dc_cond0 end

"""
$(METHODLIST)

Bare Chebyshev Fermi-surface sum at Fermi energy `Ef` (physical units):
Σ_{nm} μ̃nm Tn(x_F) Tm(x_F) / a with x_F = (Ef - b)/a. Proportional to the
longitudinal Kubo–Greenwood conductivity, but **not** in physical units —
the D/A, (1-x_F²) and e²/h factors are not included. For an absolutely
normalized, ED-validated conductivity use [`kubo_bastin_cond`](@ref).

`NC` (default `size(mu, 1)`) truncates to the first NC×NC moments. A value
above the smaller table dimension is reduced to it with a warning, so a table
with a shorter second axis warns at the default; `NC ≤ 0` throws an
`ArgumentError`.
"""
function dc_cond_single end

# Sums of the prepared table M (row n, column m, zero-based) along its
# diagonals and anti-diagonals, in one column-major pass and in ComplexF64
# whatever eltype(M). Offset layout:
#   D[d + N]  = Σ_{m-n=d} M[n,m],    d ∈ -(N-1):(N-1)
#   P[p + 1]  = Σ_{n+m=p} M[n,m],    p ∈ 0:(2N-2)
#   Pm[p + 1] = Σ_{n+m=p} m·M[n,m]
function _diagonal_sums(M::AbstractMatrix)
    N = size(M, 1)
    D = zeros(ComplexF64, 2N - 1)
    P = zeros(ComplexF64, 2N - 1)
    Pm = zeros(ComplexF64, 2N - 1)
    @inbounds for m = 0:(N-1)
        for n = 0:(N-1)
            v = ComplexF64(M[n+1, m+1])
            D[m-n+N] += v
            P[n+m+1] += v
            Pm[n+m+1] += m * v
        end
    end
    return D, P, Pm
end

# g[k+1] (k = 0:2N-1) with Re Σ_nm M[n,m] Γnm(θ) = Re Σ_k g[k+1] e^{ikθ}, for
# Γnm = (x - i m s) e^{imθ} T_n(x) + (x + i n s) e^{-inθ} T_m(x): row index n
# pairs with T_n, column m carries the phase. The two-sided coefficients c_k
# (|k| ≤ 2N-1) are folded onto k ≥ 0 by g_k = c_k + conj(c_{-k}).
function _kubo_bastin_coefficients(M::AbstractMatrix)
    N = size(M, 1)
    D, P, Pm = _diagonal_sums(M)
    d(i) = abs(i) <= N - 1 ? D[i+N] : zero(ComplexF64)
    p(i) = 0 <= i <= 2N - 2 ? P[i+1] : zero(ComplexF64)
    pm(i) = 0 <= i <= 2N - 2 ? Pm[i+1] : zero(ComplexF64)
    pn(i) = i * p(i) - pm(i)
    c(k) =
        (
            (3 - k) * d(k - 1) +
            (3 + k) * d(k + 1) +
            p(k - 1) - pm(k - 1) +
            p(k + 1) +
            pm(k + 1) +
            p(1 - k) +
            pn(1 - k) +
            p(-k - 1) - pn(-k - 1)
        ) / 4
    g = Vector{ComplexF64}(undef, 2N)
    g[1] = c(0)
    for k = 1:(2N-1)
        g[k+1] = c(k) + conj(c(-k))
    end
    return g
end

const NODE_BLOCK = 128

# Re Σ_k g[k+1] e^{ikθ_j} at every node, by Horner in z = e^{iθ} (|z| = 1).
# Coefficient loop outside, nodes inside on split real/imaginary vectors so the
# inner loop vectorizes; node blocks keep the four work vectors in cache.
function _fourier_series_real(g::Vector{ComplexF64}, θ::Vector{Float64})
    n = length(θ)
    zr = cos.(θ)
    zi = sin.(θ)
    ar = zeros(n)
    ai = zeros(n)
    for lo = 1:NODE_BLOCK:n
        hi = min(lo + NODE_BLOCK - 1, n)
        for k = lastindex(g):-1:1
            gr, gi = reim(g[k])
            @inbounds @simd for j = lo:hi
                r = muladd(ar[j], zr[j], muladd(-ai[j], zi[j], gr))
                ai[j] = muladd(ar[j], zi[j], muladd(ai[j], zr[j], gi))
                ar[j] = r
            end
        end
    end
    return ar
end

"""
    KuboBastinResponse

Kubo–Bastin node response of one conductivity moment table, reduced once so
that [`kubo_bastin_cond`](@ref) can be evaluated at any number of Fermi
energies and temperatures at O(nodes · NC) each. Build it with
[`kubo_bastin_response`](@ref).

Fields: `g`, the 2NC complex Fourier coefficients with
`Re Σ_nm Γnm(x) μ̃nm = Re Σ_k g[k+1] e^{ikθ}` (x = cos θ, k = 0, …, 2NC-1, μ̃
the kernel- and hn-improved moments); `a`, `b`, the rescaling of H (stored as
Float64); `NH`, the Hilbert-space dimension D. Treat `g` as read-only. The
coefficients are tied to one `NC` and one kernel; store the moments, not the
response. The default `quad_N` of `kubo_bastin_cond(r, Ef; …)` is 8 times the
response's own NC, i.e. after any clamping to the table size; to reproduce a
raw call whose `NC` was clamped, pass that call's `quad_N`.
"""
struct KuboBastinResponse
    g::Vector{ComplexF64}
    a::Float64
    b::Float64
    NH::Int
    function KuboBastinResponse(g, a, b, NH)
        iseven(length(g)) && length(g) >= 2 || throw(
            ArgumentError(
                "KuboBastinResponse: g must have even length ≥ 2 (got $(length(g))).",
            ),
        )
        isfinite(a) && a > 0 ||
            throw(ArgumentError("KuboBastinResponse: a must be finite and positive."))
        isfinite(b) || throw(ArgumentError("KuboBastinResponse: b must be finite."))
        NH > 0 || throw(ArgumentError("KuboBastinResponse: NH must be positive."))
        return new(g, a, b, NH)
    end
end

nc(r::KuboBastinResponse) = length(r.g) ÷ 2

Base.show(io::IO, r::KuboBastinResponse) =
    print(io, "KuboBastinResponse(NC=$(nc(r)), NH=$(r.NH), a=$(r.a), b=$(r.b))")

function _kubo_bastin_response(
    mu2D,
    a::Real,
    b::Real,
    NH::Integer,
    kernel,
    NC::Integer,
    caller,
)
    a > 0 || throw(ArgumentError("$caller: a must be positive."))
    NH > 0 || throw(ArgumentError("$caller: NH must be positive."))
    NC = _table_nc(NC, min(size(mu2D, 1), size(mu2D, 2)), caller)
    μtilde = maybe_to_host(mu2D_apply_kernel_and_h(mu2D[1:NC, 1:NC], NC, kernel))
    return KuboBastinResponse(_kubo_bastin_coefficients(μtilde), a, b, NH)
end

function _check_kubo_bastin_eval(area, quad_N, beta, edge_cutoff)
    area > 0 || throw(ArgumentError("kubo_bastin_cond: area must be positive."))
    quad_N > 0 || throw(ArgumentError("kubo_bastin_cond: quad_N must be positive."))
    beta >= 0 || throw(ArgumentError("kubo_bastin_cond: beta must be nonnegative."))
    0 <= edge_cutoff < 1 ||
        throw(ArgumentError("kubo_bastin_cond: edge_cutoff must be in [0, 1)."))
    return nothing
end

"""
    kubo_bastin_response(mu2D, a; b=0.0, NH, kernel=JacksonKernel, NC=size(mu2D, 1))

Reduce the 2D moments `mu2D` (as for [`kubo_bastin_cond`](@ref)) to a
[`KuboBastinResponse`](@ref): one O(NC²) pass over the kernel- and
hn-improved table, after which `kubo_bastin_cond(r, Ef; area, beta)` costs
O(nodes · NC) per call. Build it once for a sweep over `Ef` or `beta`. `NC`
above the smaller table dimension is reduced to it with a warning, and
`NC ≤ 0` throws an `ArgumentError`; the response's default `quad_N` is 8
times that reduced NC. `a` and `b` are stored
as Float64. GPU moment matrices are transferred to the host.
"""
kubo_bastin_response(
    mu2D,
    a::Real;
    b::Real = 0.0,
    NH::Integer,
    kernel = JacksonKernel,
    NC::Int64 = size(mu2D, 1),
) = _kubo_bastin_response(mu2D, a, b, NH, kernel, NC, "kubo_bastin_response")

"""
    kubo_bastin_cond(mu2D, a, Ef; b=0.0, NH, area, beta=Inf, kernel=JacksonKernel,
                     NC=size(mu2D, 1), quad_N=8*NC, edge_cutoff=1e-3)
    kubo_bastin_cond(r::KuboBastinResponse, Ef; area, beta=Inf, quad_N=8*NC,
                     edge_cutoff=1e-3)

DC conductivity σ_αβ(Ef) from the Kubo–Bastin formula, **in units of e²/h**
(for a two-dimensional sample; see the dimension note below).

`mu2D` are the 2D moments from `kpm_2d(H_norm, Jα, Jβ, NC, NR, NH)`, where
`H_norm = (H - b I)/a` (see `normalizeH`) and the current operators are built
from the **original, unrescaled** Hamiltonian with the bond convention
`(J_α)_ij = H_ij (r_i - r_j)_α`, i.e. J_α = iħ v_α (as in
`examples/GrapheneModel.jl`; building J from `H_norm` instead would divide
the result by a²). With unit-norm probe vectors the moments estimate
`mu2D[n, m] ≈ Tr[Jα T_m(H̃) Jβ T_n(H̃)] / D`, `D = NH`.

Starting from the Kubo–Bastin formula [Bastin et al. 1971; García, Covaci &
Rappoport, PRL 114, 116602 (2015)]

    σ_αβ(μ, T) = (i e² ħ / A) ∫ dε f(ε) Tr[ v_α δ(ε-H) v_β ∂_ε G⁺(ε)
                                           - v_α ∂_ε G⁻(ε) v_β δ(ε-H) ]

and inserting the Chebyshev expansions of δ(x - H̃) and G±(x) on the rescaled
Hamiltonian (x = (ε-b)/a), the trace collapses to the Γnm contraction of
`Γnmμnmαβ`, and the physical conductivity becomes

    σ_αβ(Ef) = -(2 e²/h) · (D / (A a²)) · ∫_{-1}^{1} dx f(a x + b)
               Re[Σ_nm Γnm(x) μ̃nm] / (1-x²)² ,

with μ̃ the kernel- and hn-improved moments. The integral is evaluated in
θ = arccos x, where the measure is dx/(1-x²)² = dθ/sin³θ, by composite
Gauss–Legendre quadrature with panels tied to the Fermi level x_F = (Ef-b)/a,
so a Fermi edge sharper than any fixed node spacing is still placed exactly:
at `beta = Inf` the step is the integration limit θ_F = arccos x_F, and at
finite `beta > 0` panel breakpoints sit at x_F + m/(βa) for
m ∈ {0, ±3, ±10, -40}. The thermal tail x > x_F + 40/(βa) is truncated: its
occupation is below e⁻⁴⁰ ≈ 4e-18, so the omitted part is at most e⁻⁴⁰ times
the integral of |Re[Σ_nm Γnm μ̃nm]|/(1-x²)² over that range. `beta = 0` (or
β·a underflowing to zero) is the constant occupation 1/2; negative `beta`
throws an `ArgumentError`. Further breakpoints at θ = θ_c·2^k from each
retained band edge (θ_c = arccos(1 - `edge_cutoff`), k = 1, 2, … while
θ_c·2^k < 1) resolve the 1/sin³θ growth near the cutoff. Each panel gets
`quad_N` nodes per π of θ, and at least 16; the Γ contraction is a
trigonometric polynomial of degree ≤ 2NC - 1 in θ, which the default
`quad_N = 8NC` resolves with a wide margin (for small `NC` the 16-node floor
sets the count). The range |x| ≥ 1 - `edge_cutoff` near the band edges is
excluded; with `edge_cutoff = 0` the integrand is in general not integrable
at x = ±1 and the result is not meaningful.

The Γ contraction is reduced once, in O(NC²), to the 2NC Fourier coefficients
of that trigonometric polynomial (sums along the diagonals and anti-diagonals
of μ̃), and each call evaluates the series at the nodes at O(nodes · NC). The
series reproduces the direct node contraction to rounding, about 1e-12
relative on the returned conductivity in the cases tested (rounding of the
coefficients acts coherently across nodes). The raw-moment method repeats
that reduction on every call; for a sweep over `Ef` or `beta`, build
[`kubo_bastin_response`](@ref) once and call the second method, which takes
`a`, `b`, `NH` and the kernel from the response; its default `quad_N` is 8
times the response's NC after clamping. In the raw-moment method `NC` above
the smaller table dimension is reduced to it with a warning and `NC ≤ 0`
throws an `ArgumentError`, while its default `quad_N = 8NC` is computed from
the requested NC. GPU moment matrices are transferred to the host for this
reconstruction.

Arguments: `a`, `b` — rescaling of H; `Ef` — Fermi energy (physical units);
`NH` — Hilbert-space dimension D; `area` — sample area A, in the same length
units as the bond displacements in J; `beta` — inverse temperature, ≥ 0
(Inf for T=0).

Dimension note: J²/a² carries length² and D/A carries length^(-d), so the
returned number is the dimensionless σ/(e²/h) only in d = 2. In d = 3 pass
the volume and read the result as e²/h per unit length; in d = 1 as
e²·length/h.

Index convention: α (the `Jα` passed to `kpm_2d`) is the response direction,
β the field direction; σ_xy = +1 e²/h corresponds to Chern number C = +1,
where C is anchored independently through a Fukui–Hatsugai–Suzuki Berry-flux
calculation in `test/kubo_bastin_test.jl`.
"""
function kubo_bastin_cond(
    mu2D,
    a::Real,
    Ef::Real;
    b::Real = 0.0,
    NH::Integer,
    area::Real,
    beta::Real = Inf,
    kernel = JacksonKernel,
    NC::Int64 = size(mu2D, 1),
    quad_N::Int64 = 8*NC,
    edge_cutoff::Real = 1e-3,
)
    _check_kubo_bastin_eval(area, quad_N, beta, edge_cutoff)
    r = _kubo_bastin_response(mu2D, a, b, NH, kernel, NC, "kubo_bastin_cond")
    return kubo_bastin_cond(
        r,
        Ef;
        area = area,
        beta = beta,
        quad_N = quad_N,
        edge_cutoff = edge_cutoff,
    )
end

function kubo_bastin_cond(
    r::KuboBastinResponse,
    Ef::Real;
    area::Real,
    beta::Real = Inf,
    quad_N::Int64 = 8 * nc(r),
    edge_cutoff::Real = 1e-3,
)
    _check_kubo_bastin_eval(area, quad_N, beta, edge_cutoff)
    a = r.a

    # in θ = acos x the measure dx/(1-x²)² is dθ/sin³θ; the weights carry f.
    # 1/sin³θ is not a trigonometric polynomial: geometric panels at
    # distances θmin·2^k from each retained edge resolve it near the cutoff.
    θmin = acos(1 - edge_cutoff)
    edge_breaks = Float64[]
    t = 2θmin
    while 0 < t < 1
        push!(edge_breaks, t, π - t)
        t *= 2
    end
    βa = Float64(beta) * Float64(a)
    nodes, weights = fermi_theta_quadrature(
        (Ef - r.b) / a,
        βa,
        θmin,
        π - θmin,
        quad_N;
        extra_breaks = edge_breaks,
    )
    isempty(nodes) && return 0.0
    φ = @. weights / sin(nodes)^3
    acc = sum(φ .* _fourier_series_real(r.g, nodes))
    return -2 * r.NH / (area * a^2) * acc
end

d_dc_cond(μ, a::Real, E::Real; kwargs...) = d_dc_cond(μ, a, [E]; kwargs...)

function d_dc_cond(
    μ,
    a::Real,
    E::AbstractVector{<:Real};
    b::Real = 0.0,
    NC::Integer = 0,
    kernel = JacksonKernel,
    dE_order = 0,
)
    # integer scales and energies would wrap or truncate in (E - b)/a and a^2
    a = Float64(a)
    b = Float64(b)
    E = convert(AbstractVector{Float64}, E)

    NC >= 0 || throw(
        ArgumentError("d_dc_cond: NC must be nonnegative (0 = use all moments); got $NC."),
    )
    NC_max = min(size(μ, 1), size(μ, 2))
    if NC == 0
        NC = NC_max
    elseif NC > NC_max
        @warn "NC=$(NC) exceeds the maximum size of μ; decreased to $(NC_max)."
    end
    NC = Int(min(NC, NC_max))

    dσE = zeros(Float64, size(E))

    # Host-side reconstruction: the Γ contraction runs on dual numbers for
    # dE_order ≥ 1, which the device kernels do not support.
    μNC = size(μ) == (NC, NC) ? μ : μ[1:NC, 1:NC]
    μtilde = maybe_to_host(mu2D_apply_kernel_and_h(μNC, NC, kernel))

    g(x) = _d_dc_cond_single(μtilde, a, b, x, NC)
    for _ = 1:dE_order
        g = let h = g
            x -> ForwardDiff.derivative(h, x)
        end
    end

    idx = abs.(E .- b) .< abs(a)
    dσE[idx] .= real(g.(E[idx]))
    return dσE
end

function _d_dc_cond_single(μtilde, H_rescale_factor::Real, b, E, NC::Integer)
    a = H_rescale_factor

    ϵ = (E - b) / a
    dσE = real(Γnmμnmαβ(μtilde, ϵ, NC) / ((1-ϵ^2)^2) / (a^2))

    return dσE
end

function dc_cond0(
    mu,
    H_rescale_factor::Number;
    kernel = JacksonKernel,
    NC::Int64 = size(mu, 1),
)
    NC = _table_nc(NC, min(size(mu, 1), size(mu, 2)), "dc_cond0")
    mu_tilde = mu2D_apply_kernel_and_h(mu[1:NC, 1:NC], NC, kernel)
    # Σ_{nm even} μ̃nm Tn(0) Tm(0): Tn(0) = +1 for n ≡ 0 (mod 4), -1 for n ≡ 2 (mod 4)
    oneone = sum(mu_tilde[1:4:NC, 1:4:NC]);
    onethree = sum(mu_tilde[1:4:NC, 3:4:NC]);
    threeone = sum(mu_tilde[3:4:NC, 1:4:NC]);
    threethree = sum(mu_tilde[3:4:NC, 3:4:NC]);
    # 1/a is one factor of the full physical normalization; see the docstring
    # and kubo_bastin_cond for absolute units
    return (oneone + threethree - onethree - threeone) / H_rescale_factor
end

function dc_cond_single(
    mu,
    H_rescale_factor::Number,
    Ef::Number;
    b::Number = 0.0,
    kernel = JacksonKernel,
    NC::Int64 = size(mu, 1),
)
    NC = _table_nc(NC, min(size(mu, 1), size(mu, 2)), "dc_cond_single")
    Ef_tilde = (Ef - b) / H_rescale_factor
    mu_tilde = maybe_to_host(mu2D_apply_kernel_and_h(mu[1:NC, 1:NC], NC, kernel))

    chebyT_poly_all = chebyshevT_accurate.((1:NC) .- 1, Ef_tilde)
    @debug "$(size(chebyT_poly_all)), $(size(mu_tilde))"

    mu_tilde .*= chebyT_poly_all
    mu_tilde .*= chebyT_poly_all'

    # 1/a is one factor of the full physical normalization; see the docstring
    # and kubo_bastin_cond for absolute units
    return sum(mu_tilde) / H_rescale_factor
end
