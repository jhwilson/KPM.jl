# Generic two-point response layer; stiffness vertices arrive in a later stage.

"""
    TwoEnergyNodes

Kernel-improved 2D moments evaluated on a Gauss--Chebyshev node grid, ready
for [`two_energy_response`](@ref) at any `beta`, `eta`, `omega`, and `Ef`.
Build it with [`two_energy_nodes`](@ref). Fields:

- `Gamma[P,Q] = sum_{n,m} T_{n-1}(x_P) mu_tilde[n,m] T_{m-1}(x_Q)`, where
  `mu_tilde` is the moment matrix after the damping kernel and `h_n` factors.
  The row node `P` pairs with the first moment index `n` and the column node
  `Q` with `m`; with the `kpm_2d` convention
  `mu2D[n,m] = Tr[Jalpha T_{m-1}(H_norm) Jbeta T_{n-1}(H_norm)] / D`, the row
  node carries eigenstate `p` and the column node eigenstate `q`.
- `x`: the `Np` Gauss--Chebyshev nodes of `H_norm` in ascending order;
  physical energies are `E = a x + b`.
- `P`: the anti-diagonal sums `P[p+1] = sum_{n+m=p} mu_tilde[n+1,m+1]`
  (zero-based orders, `p = 0 … 2NC-2`), all the static case reads.
- `a`, `b`: the rescaling `H_norm = (H - b I) / a`.
- `NH`: the Hilbert-space dimension `D`.

`Gamma` depends only on the moments, `NC`, the kernel, and `Np`, and is only
meaningful on the grid `x` it was contracted on; `P` does not depend on `Np`.
Treat the arrays as read-only. Everything is stored in double precision. The
constructor checks only the array shapes and that `a` and `NH` are positive;
it cannot verify the provenance of the arrays, and a mismatch in the fields
the chosen branch uses (`P` for `eta == 0`; `Gamma` and `x` for `eta > 0`) can
silently give an incorrect response, so build caches with
[`two_energy_nodes`](@ref).
"""
struct TwoEnergyNodes
    Gamma::Matrix{ComplexF64}
    x::Vector{Float64}
    P::Vector{ComplexF64}
    a::Float64
    b::Float64
    NH::Int
    function TwoEnergyNodes(Gamma, x, P, a, b, NH)
        !isempty(x) && size(Gamma) == (length(x), length(x)) || throw(
            ArgumentError(
                "TwoEnergyNodes: Gamma size $(size(Gamma)) does not match $(length(x)) nodes",
            ),
        )
        length(P) >= 3 && isodd(length(P)) || throw(
            ArgumentError(
                "TwoEnergyNodes: P must have length 2NC-1 with NC >= 2 (got $(length(P)))",
            ),
        )
        a > 0 || throw(ArgumentError("TwoEnergyNodes: a must be positive (got $a)"))
        NH > 0 || throw(ArgumentError("TwoEnergyNodes: NH must be positive (got $NH)"))
        return new(Gamma, x, P, a, b, NH)
    end
end

"""
    two_energy_nodes(mu2D::AbstractMatrix, a::Real; b::Real=0.0, NH::Integer,
                     kernel=JacksonKernel, NC::Integer=size(mu2D, 1),
                     Np::Integer=2*NC)
        -> TwoEnergyNodes

Apply `kernel` and the `h_n` factors to the leading `NC × NC` block of the
`kpm_2d` moments `mu2D` and contract them onto `Np` Gauss--Chebyshev nodes.
This is the `O(Np NC^2 + Np^2 NC)` part of [`two_energy_response`](@ref);
build it once and reuse it to sweep `beta`, `eta`, `omega`, or `Ef`. Index conventions are
documented on [`TwoEnergyNodes`](@ref). The static case (`eta == 0`) reads only
the anti-diagonal sums `P`, so it does not depend on `Np`.

`mu2D` must be square with at least 2 moments per axis, and `NC >= 2`. An
`NC` above the table size is reduced to it with a warning, as in the other
reconstructions; the default `Np = 2NC` still uses the requested `NC`, so the
result equals the `NC = size(mu2D, 1)` one at the same `Np`.
"""
function two_energy_nodes(
    mu2D::AbstractMatrix,
    a::Real;
    b::Real = 0.0,
    NH::Integer,
    kernel = JacksonKernel,
    NC::Integer = size(mu2D, 1),
    Np::Integer = 2 * NC,
)
    mu_tilde = _two_energy_moments(mu2D, a, NH, kernel, NC, Np)
    x, _ = gausschebyshevt(Int(Np))
    C = cos.((0:(size(mu_tilde, 1)-1)) .* acos.(x'))
    Gamma = transpose(C) * mu_tilde * C
    return TwoEnergyNodes(Gamma, x, _antidiagonal_sums(mu_tilde), a, b, NH)
end

# Validates the shared arguments and returns the host kernel- and h_n-improved
# NC × NC table.
function _two_energy_moments(mu2D, a, NH, kernel, NC, Np)
    size(mu2D, 1) == size(mu2D, 2) ||
        throw(ArgumentError("two_energy_nodes: mu2D must be square (got $(size(mu2D)))"))
    size(mu2D, 1) >= 2 || throw(
        ArgumentError(
            "two_energy_nodes: mu2D must hold at least 2 moments per axis (got $(size(mu2D)))",
        ),
    )
    NC >= 2 || throw(ArgumentError("two_energy_nodes: NC must be at least 2 (got $NC)"))
    NC = _table_nc(NC, size(mu2D, 1), "two_energy_nodes")
    a > 0 || throw(ArgumentError("two_energy_nodes: a must be positive (got $a)"))
    Np > 0 || throw(ArgumentError("two_energy_nodes: Np must be positive (got $Np)"))
    NH > 0 || throw(ArgumentError("two_energy_nodes: NH must be positive (got $NH)"))

    NC_int = Int(NC)
    return maybe_to_host(mu2D_apply_kernel_and_h(mu2D[1:NC_int, 1:NC_int], NC_int, kernel))
end

# P[p+1] = sum_{n+m=p} mu_tilde[n+1, m+1] over zero-based orders, p = 0 … 2NC-2.
function _antidiagonal_sums(mu_tilde::AbstractMatrix)
    NC = size(mu_tilde, 1)
    P = zeros(ComplexF64, 2NC - 1)
    @inbounds for m = 1:NC, n = 1:NC
        P[n+m-1] += mu_tilde[n, m]
    end
    return P
end

"""
    two_energy_response(nodes::TwoEnergyNodes; beta::Real, eta::Real,
                        omega::Real=0.0, Ef::Real=0.0, volume::Real,
                        g_J::Real=1.0)
        -> ComplexF64

Reconstruct the generic two-energy response (see the matrix method of
[`two_energy_response`](@ref)) from precomputed nodes. `f` is the Fermi
function at `Ef` and inverse temperature `beta`; `beta = Inf` is a step with
`f(Ef) = 1/2`. `beta`, `eta`, `omega`, and `Ef` are converted to `Float64`
before they are checked, so an `eta` that underflows to zero is the static
case.

For `eta > 0` it is the node sum

    Pi = (g_J NH / (volume Np^2)) sum_{P,Q} Gamma[P,Q] F(E_P, E_Q),

with `F = (f_P - f_Q) / (omega + E_P - E_Q + i eta)`, at cost `O(Np^2)` and no
`Np × Np` allocation. For `omega == 0` and finite `beta`, as `eta → 0` at
fixed `Np` the sum tends to its off-diagonal (`P ≠ Q`) part, which lacks the
diagonal of the node quadrature of the static integral,
`(g_J NH / (volume Np^2)) sum_P Gamma[P,P] f'(E_P)`; for fixed moments that
omitted term is `O(1/Np)`, separate from the ordinary quadrature error of the
grid. Where `omega + E_P - E_Q` can come close to zero, the width-`eta` kernel
is resolved when `eta` is large compared with the local node spacing; the
band-centre spacing `π a / Np` is a guide for this, not a necessary condition.

For `eta == 0`, which requires `omega == 0` and finite `beta`, it is the
continuum double integral of the kernel-improved polynomial against the Fermi
divided difference `f[E, E'] = (f(E) - f(E')) / (E - E')`,

    Pi = (g_J NH / volume) int int dE dE' rho(E, E') f[E, E'],

where, with `x = (E - b)/a` and `y = (E' - b)/a`,

    rho(E, E') = sum_{n,m} mu_tilde[n+1,m+1] T_n(x) T_m(y)
                 / (pi^2 a^2 sqrt(1 - x^2) sqrt(1 - y^2)).

It is evaluated in closed form through the anti-diagonal sums `P_p` of
[`TwoEnergyNodes`](@ref):

    Pi = (g_J NH / (volume a)) sum_{p=0}^{2NC-2} S_p P_p,
    S_0 = (g(1) - g(-1)) / 2,  S_1 = (g(1) + g(-1)) / 2 - c_0,
    S_p = S_{p-2} - c_{p-1},

where `g(x) = f(a x + b)` and `c_k = (h_k/pi) int_0^pi g(cos t) cos(k t) dt`
(`h_0 = 1`, `h_k = 2`) are its undamped Chebyshev coefficients. The result does
not depend on `Np` or `Gamma`. The `c_k` come from a Fermi-adapted
Gauss--Legendre rule in `t` whose panels are all refined (orders doubled)
until every `S_p` changes by at most `tol = max(1e-13, 2 NC eps)` (`1e-13` up
to `NC ≈ 225`, then the rounding floor of the sums); it throws if six
doublings do not reach that. The edge occupations `g(±1)` use the distances
`b + a - Ef` and `Ef - b + a` formed from the inputs without intermediate
rounding. The static case requires `beta * a <= 1e13` and throws an
`ArgumentError` above it: a contract bound kept below the point where the
Fermi edge becomes narrower than double precision resolves in `(E - b)/a` near
a band edge (at `1e13` it still spans ~1e3 ulp). Within it the `S_p` were
measured within `tol` of 200-bit references for `NC` up to 1024 with `Ef`
inside the band, at and a few ulp from its edges, and outside it, so the
absolute error of `Pi` is about `tol g_J NH sum|mu_tilde| / (volume a)`, with
`mu_tilde` the kernel- and `h_n`-improved moment table (the `P_p` are plain
sums, so cancellation inside them is measured against `sum|mu_tilde|`). The
cost is `O(NC × quadrature nodes)`, roughly `O(NC^2)`.

These statements assume inputs of ordinary floating-point magnitude. Moment
tables or scales (`a`, `b`, `Ef`, `volume`, `beta`) near `1e±300`, where an
intermediate sum or product overflows or underflows, are outside the
supported range and are not guarded.

Behaviour change: the former node sum sampled `f` on the nodes and replaced
the divided difference by the midpoint derivative on a strip
`|E_P - E_Q| < 1e-8 max(a, 1)` of fixed width; neither survives here, so it
differs from the former result even as `Np → ∞` when the thermal width is
comparable to that strip, and for `a ≲ 1e-8` the strip covered every pair.
"""
function two_energy_response(
    nodes::TwoEnergyNodes;
    beta::Real,
    eta::Real,
    omega::Real = 0.0,
    Ef::Real = 0.0,
    volume::Real,
    g_J::Real = 1.0,
)
    beta_f, eta_f, omega_f = Float64(beta), Float64(eta), Float64(omega)
    _check_two_energy_arguments(beta_f, eta_f, omega_f, volume)
    eta_f == 0 && return _two_energy_static(
        nodes.P,
        nodes.a,
        nodes.b,
        nodes.NH,
        beta_f,
        Float64(Ef),
        volume,
        g_J,
    )
    Np = length(nodes.x)
    size(nodes.Gamma) == (Np, Np) || throw(
        ArgumentError(
            "two_energy_response: Gamma size $(size(nodes.Gamma)) does not match $Np nodes",
        ),
    )

    fermi = fermiFunctions(Float64(Ef), beta_f)
    sum_GF = _two_energy_sum(nodes.Gamma, nodes.x, nodes.a, nodes.b, fermi, eta_f, omega_f)
    return ComplexF64(g_J * nodes.NH / volume / Np^2 * sum_GF)
end

function _check_two_energy_arguments(beta, eta, omega, volume)
    eta >= 0 ||
        throw(ArgumentError("two_energy_response: eta must be nonnegative (got $eta)"))
    beta > 0 ||
        throw(ArgumentError("two_energy_response: beta must be positive (got $beta)"))
    volume > 0 ||
        throw(ArgumentError("two_energy_response: volume must be positive (got $volume)"))
    eta == 0 &&
        !(omega == 0 && isfinite(beta)) &&
        throw(ArgumentError("eta=0 requires omega=0 and finite beta"))
    return nothing
end

# `fermi` is either the finite-beta closure or the beta = Inf step; passing it
# through this barrier specializes the O(Np^2) loop on it.
function _two_energy_sum(
    Gamma::Matrix{ComplexF64},
    x::Vector{Float64},
    a::Float64,
    b::Float64,
    fermi::Fermi,
    eta::Float64,
    omega::Float64,
) where {Fermi}
    Np = length(x)
    f = Vector{Float64}(undef, Np)
    @inbounds for P in 1:Np
        f[P] = fermi(a * x[P] + b)
    end
    acc = zero(ComplexF64)
    @inbounds for Q in 1:Np
        E_Q = a * x[Q] + b
        for P in 1:Np
            E_P = a * x[P] + b
            acc += Gamma[P, Q] * ((f[P] - f[Q]) / (omega + E_P - E_Q + im * eta))
        end
    end
    return acc
end

function _two_energy_static(
    P::Vector{ComplexF64},
    a::Float64,
    b::Float64,
    NH::Integer,
    beta::Float64,
    Ef::Float64,
    volume::Real,
    g_J::Real,
)
    βa = _check_static_resolution(beta, a)
    S = _static_tails(_fermi_edges(Ef, a, b)..., βa, (length(P) + 1) ÷ 2)
    acc = zero(ComplexF64)
    @inbounds for i in eachindex(P, S)
        acc += S[i] * P[i]
    end
    return ComplexF64(g_J * NH / (volume * a) * acc)
end

# Contract bound on βa: at 1e13 the thermal width is still ~1e3 ulp of
# (E - b)/a at a band edge. Every S_p stayed within tolerance of 200-bit
# references at interior, exact-edge, and few-ulp-from-edge Ef up to βa = 1e13
# for NC ≤ 1024, 1e15 for NC ≤ 256, and 1e20 for NC ≤ 31.
const STATIC_MAX_BETA_A = 1e13

function _check_static_resolution(beta, a)
    βa = Float64(beta) * Float64(a)
    βa <= STATIC_MAX_BETA_A || throw(
        ArgumentError(
            "two_energy_response: the static case needs beta*a <= $STATIC_MAX_BETA_A " *
            "(got $βa); the Fermi edge is then narrower than double precision " *
            "resolves in (E - b)/a",
        ),
    )
    return βa
end

# x + y + z with the rounding errors of both additions carried in a
# correction term, so that a band-edge distance such as Ef - b + a keeps its
# relative accuracy under cancellation. Not correctly rounded in general, and
# it overflows where an intermediate sum does.
function _sum3(x::Float64, y::Float64, z::Float64)
    s = x + y
    t = s - x
    e1 = (x - (s - t)) + (y - t)
    u = s + z
    v = u - s
    e2 = (s - (u - v)) + (z - v)
    return u + (e1 + e2)
end

# Rescaled Fermi level xF = (Ef - b)/a and its distances to the band edges,
# e_plus = 1 - xF and e_minus = 1 + xF, formed from the physical inputs: the
# rounding of xF itself would shift a cold edge by eps in thermal units.
function _fermi_edges(Ef::Float64, a::Float64, b::Float64)
    return (Ef - b) / a, _sum3(b, a, -Ef) / a, _sum3(Ef, -b, a) / a
end

# θ = acos(xF + m/βa), placed through the distance to the nearer band edge so
# that the thermal breakpoints of a cold edge do not round onto the edge.
function _fermi_angle(m, e_plus, e_minus, βa)
    d_minus = e_minus + m / βa
    d_plus = e_plus - m / βa
    d_minus <= 0 && return Float64(π)
    d_plus <= 0 && return 0.0
    d_minus <= d_plus && return π - 2 * asin(min(1.0, sqrt(d_minus / 2)))
    return 2 * asin(min(1.0, sqrt(d_plus / 2)))
end

# βa (cos θ - xF) without the cancellation of cos θ - xF near θF or, when
# |xF| ≥ 1, near the band edge.
function _thermal_argument(θ, e_plus, e_minus, θF, βa)
    e_plus <= 0 && return βa * (e_plus - 2 * sin(θ / 2)^2)
    e_minus <= 0 && return βa * (2 * cos(θ / 2)^2 - e_minus)
    return -2βa * sin((θ + θF) / 2) * sin((θ - θF) / 2)
end

# Composite Gauss–Legendre rule on [0, π] whose weights carry the occupation
# g(cos θ) = 1/(exp(βa (cos θ - xF)) + 1). Panels break at x = xF + m/βa
# (FERMI_PANEL_OFFSETS) and drop x > xF + 40/βa (g < 5e-18); panel k has
# `orders[k]` nodes.
function _static_fermi_rule(breaks, orders, e_plus, e_minus, θF, βa)
    θ = Float64[]
    w = Float64[]
    for k in eachindex(orders)
        t1, t2 = breaks[k], breaks[k+1]
        s, v = gausslegendre(orders[k])
        append!(θ, (t1 + t2) / 2 .+ (t2 - t1) / 2 .* s)
        append!(w, (t2 - t1) / 2 .* v)
    end
    w .*= @. 1 / (exp(_thermal_argument(θ, e_plus, e_minus, θF, βa)) + 1)
    return θ, w
end

const STATIC_TAIL_MAX_DOUBLINGS = 6

# S[p+1] = S_p for p = 0 … 2NC-2: the static kernel K_nm = S_{n+m} of
# g(x) = 1/(exp(βa (x - xF)) + 1). Each S_p is an endpoint value minus a finite
# parity sum of the c_k, so coefficient errors add with coefficient one and
# are never amplified. Panel orders start at two nodes per π per coefficient
# (at least FERMI_PANEL_MIN_NODES) and every level doubles every panel's
# order, so agreement between levels bounds the coarser level's error; it
# stops when no S_p moves by more than `atol`, whose default tracks the
# rounding floor of the sums, ~NC eps (measured 1e-13 at NC = 1024).
function _static_tails(
    xF::Float64,
    e_plus::Float64,
    e_minus::Float64,
    βa::Float64,
    NC::Int;
    atol::Float64 = max(1e-13, 2NC * eps()),
    max_doublings::Int = STATIC_TAIL_MAX_DOUBLINGS,
)
    g_plus = 1 / (exp(βa * e_plus) + 1)
    g_minus = 1 / (exp(-βa * e_minus) + 1)
    θF = _fermi_angle(0, e_plus, e_minus, βa)
    lo = _fermi_angle(40, e_plus, e_minus, βa)
    breaks = [lo, Float64(π)]
    append!(breaks, (_fermi_angle(m, e_plus, e_minus, βa) for m in FERMI_PANEL_OFFSETS))
    unique!(sort!(filter!(t -> lo <= t <= π, breaks)))
    nodes_per_π = 2 * (2NC - 2)
    orders = [
        max(FERMI_PANEL_MIN_NODES, ceil(Int, nodes_per_π * (breaks[k+1] - breaks[k]) / π)) for
        k = 1:(length(breaks)-1)
    ]
    c = Vector{Float64}(undef, 2NC - 2)
    S = Vector{Float64}(undef, 2NC - 1)
    S_prev = similar(S)
    change = Inf
    for level = 0:max_doublings
        θ, w = _static_fermi_rule(breaks, orders, e_plus, e_minus, θF, βa)
        _cosine_coefficients!(c, θ, w)
        S[1] = (g_plus - g_minus) / 2
        S[2] = (g_plus + g_minus) / 2 - c[1]
        for p = 2:(2NC-2)
            S[p+1] = S[p-1] - c[p]  # S_p = S_{p-2} - c_{p-1}; c[k+1] = c_k
        end
        if level > 0
            change = 0.0
            for i in eachindex(S, S_prev)
                change = max(change, abs(S[i] - S_prev[i]))
            end
            change <= atol && return S
        end
        S, S_prev = S_prev, S
        orders .*= 2
    end
    error(
        "two_energy_response: the static Fermi coefficients did not converge; " *
        "after $max_doublings doublings of every panel the tails S_p still changed " *
        "by $change > $atol (NC = $NC, beta*a = $βa, (Ef - b)/a = $xF). Rounding " *
        "at very large NC can do this.",
    )
end

# c[k+1] = (h_k/π) Σ_j w[j] cos(k θ[j]), k = 0 … length(c)-1; the weights carry
# the occupation. cos(kθ) comes from z ← z e^{iθ}: the rotation has modulus one
# to rounding, so the error grows linearly in k, as the phase rounding of a
# direct cos(k θ) does.
function _cosine_coefficients!(c::Vector{Float64}, θ::Vector{Float64}, w::Vector{Float64})
    if isempty(θ)
        fill!(c, 0.0)
        return c
    end
    z = complex.(w)
    r = cis.(θ)
    c[1] = sum(w) / π
    for k = 2:length(c)
        z .*= r
        c[k] = 2 / π * sum(real, z)
    end
    return c
end

"""
    two_energy_response(mu2D::AbstractMatrix, a::Real; b::Real=0.0,
                        beta::Real, eta::Real, omega::Real=0.0,
                        Ef::Real=0.0, NH::Integer, volume::Real,
                        g_J::Real=1.0, kernel=JacksonKernel,
                        NC::Integer=size(mu2D, 1), Np::Integer=2*NC)
        -> ComplexF64

Reconstruct the generic two-energy response

    Pi(omega) = (g_J / volume) sum_{p,q} (Jalpha)_{pq} (Jbeta)_{qp}
                (f_p - f_q) / (omega + E_p - E_q + i eta)

from moments produced by `kpm_2d`. The moment convention is

    mu2D[n,m] = Tr[Jalpha T_{m-1}(H_norm) Jbeta T_{n-1}(H_norm)] / D,

where `H_norm = (H - b I) / a` and `D = NH`. Consequently the reconstruction
row/node axis pairs with eigenstate `p`, the column/node axis pairs with
eigenstate `q`, and the Fermi kernel has `+f(E_P)` on the row-node axis.

Gauss--Chebyshev quadrature absorbs both spectral
`1 / (pi sqrt(1-x^2))` weights, so there is no edge cutoff and no residual
power of `1-x^2`. There is also no `a` or `a^2` Jacobian: the two spectral
`1/a` factors cancel the two physical-energy measures `dE = a dx` exactly.

When `eta == 0`, only the static finite-temperature case (`omega == 0` and
finite `beta <= 1e13 / a`) is defined. It is the continuum double integral of
the truncated, kernel-improved polynomial against the Fermi divided
difference, does not depend on `Np`, and is documented with its accuracy on
the [`TwoEnergyNodes`](@ref) method. Inputs are assumed to be of ordinary
floating-point magnitude; moments or scales near `1e±300` are outside the
supported range.

The result carries `[J]^2 / (energy × volume)` in the caller's units. The
primary use is BdG response, where the Fermi level is normally `Ef = 0`
because the chemical potential is already included in `H_BdG`.

This method is `two_energy_response(two_energy_nodes(mu2D, a; b, NH, kernel,
NC, Np); beta, eta, omega, Ef, volume, g_J)`, evaluated in double precision.
For `eta > 0` each call repeats the `O(Np NC^2 + Np^2 NC)` node contraction;
to sweep `beta`, `eta`, `omega`, or `Ef` at fixed moments, build
[`two_energy_nodes`](@ref) once and call the [`TwoEnergyNodes`](@ref) method.
The static case skips the contraction and needs only `O(NC^2)` work on the
moments.
"""
function two_energy_response(
    mu2D::AbstractMatrix,
    a::Real;
    b::Real = 0.0,
    beta::Real,
    eta::Real,
    omega::Real = 0.0,
    Ef::Real = 0.0,
    NH::Integer,
    volume::Real,
    g_J::Real = 1.0,
    kernel = JacksonKernel,
    NC::Integer = size(mu2D, 1),
    Np::Integer = 2 * NC,
)
    # reject bad reconstruction arguments before the O(Np NC^2) contraction
    _check_two_energy_arguments(Float64(beta), Float64(eta), Float64(omega), volume)
    if Float64(eta) == 0
        _check_static_resolution(beta, a)
        mu_tilde = _two_energy_moments(mu2D, a, NH, kernel, NC, Np)
        return _two_energy_static(
            _antidiagonal_sums(mu_tilde),
            Float64(a),
            Float64(b),
            NH,
            Float64(beta),
            Float64(Ef),
            volume,
            g_J,
        )
    end
    nodes = two_energy_nodes(mu2D, a; b = b, NH = NH, kernel = kernel, NC = NC, Np = Np)
    return two_energy_response(
        nodes;
        beta = beta,
        eta = eta,
        omega = omega,
        Ef = Ef,
        volume = volume,
        g_J = g_J,
    )
end

"""
    nambu_current_q(h::SparseMatrixCSC, pos::AbstractMatrix{<:Real},
                    q::AbstractVector{<:Real}; dir::Integer=1, disp=nothing,
                    hole_convention::Symbol=:conjugate)
        -> SparseMatrixCSC{ComplexF64, Int}

Build the finite-wavevector current vertex in the reduced Nambu convention.
For a Peierls field `A_x(r) = A u_q(r)`, with
`u_q(r) = exp(-im * dot(q, r))`, the hopping is

    h(A)_ij = h_ij exp(+im A d_dir u_q(m_ij)),

where `d = r_i - r_j` is the bond displacement and the unwrapped midpoint is
`m_ij = r_j + d / 2`. Thus `J_BdG(q) = (1/im) dH_BdG/dA` has entries

    J(q)_ij         = h_ij d_dir exp(-im q ⋅ m_ij),
    J(q)_(i+N,j+N) = j_hole exp(-im q ⋅ m_ij),

and zero off-diagonal Nambu blocks. For `hole_convention=:conjugate`
(`:singlet` is an accepted alias),
differentiating `-conj(h(A))` gives `j_hole = conj(h_ij d_dir)`. For
`hole_convention=:intervalley`, differentiating the same-`h`, opposite-Peierls-
phase hole block gives `j_hole = h_ij d_dir`. The conjugation in the conjugate
branch acts on the bond factor, not on the phase. Both branches coincide for
real `h`. Zero-displacement entries are skipped.

The input `h` must be the unrescaled hopping matrix; using a rescaled hopping
would spuriously divide a response by the square of its energy scale. With the
package's anti-Hermitian bond-current convention both vertices obey
`J(q)' == -J(-q)`; at `q = 0` and real `h`, both Nambu blocks equal the bond
current `(J_dir)_ij = h_ij d_dir`.

`disp(i, j)` should return the minimum-image displacement `r_i - r_j`.
When `disp=nothing`, raw coordinate differences are used, which is correct
only for open boundaries.

On periodic geometries `q` must be commensurate with the simulation torus
(a reciprocal-grid vector, e.g. `2π/L` multiples): the directed unwrapped
midpoints of a wrapped bond differ by a lattice vector `L`, so
`J(q)' == -J(-q)` — and the single-valuedness of `A(r) = exp(-im q ⋅ r)`
itself — require `exp(im q ⋅ L) = 1`. Incommensurate `q` silently breaks
the adjoint identity.

This operator is kinetic-only by construction: it is built from `h`, and
pairing never enters, realizing the rigid-Δ convention.
"""
function nambu_current_q(
    h::SparseMatrixCSC,
    pos::AbstractMatrix{<:Real},
    q::AbstractVector{<:Real};
    dir::Integer = 1,
    disp = nothing,
    hole_convention::Symbol = :conjugate,
)
    N = size(h, 1)
    size(h, 2) == N ||
        throw(ArgumentError("nambu_current_q: h must be square (got $(size(h)))"))
    size(pos, 1) == N ||
        throw(ArgumentError("nambu_current_q: pos has $(size(pos, 1)) rows; expected $N"))
    ndim = size(pos, 2)
    length(q) == ndim ||
        throw(ArgumentError("nambu_current_q: q has length $(length(q)); expected $ndim"))
    1 <= dir <= ndim || throw(
        ArgumentError("nambu_current_q: dir must satisfy 1 <= dir <= $ndim (got $dir)"),
    )
    hole_convention =
        _canonical_hole_convention(hole_convention; caller = "nambu_current_q")

    rows = Int[]
    cols = Int[]
    vals = ComplexF64[]
    I, J, V = findnz(h)
    sizehint!(rows, 2length(V))
    sizehint!(cols, 2length(V))
    sizehint!(vals, 2length(V))

    for k in eachindex(V)
        i = I[k]
        j = J[k]
        d = disp === nothing ? collect(view(pos, i, :) .- view(pos, j, :)) : disp(i, j)
        length(d) == ndim || throw(
            ArgumentError(
                "nambu_current_q: disp($i, $j) has length $(length(d)); expected $ndim",
            ),
        )
        all(iszero, d) && continue
        phase = exp(-im * sum(q[ν] * (pos[j, ν] + d[ν] / 2) for ν = 1:ndim))
        bond = V[k] * d[dir]
        hole_bond = hole_convention === :conjugate ? conj(bond) : bond
        push!(rows, i);
        push!(cols, j);
        push!(vals, ComplexF64(bond * phase))
        push!(rows, i + N);
        push!(cols, j + N);
        push!(vals, ComplexF64(hole_bond * phase))
    end

    return sparse(rows, cols, vals, 2N, 2N)
end

"""
    nambu_diamagnetic(h::SparseMatrixCSC, pos::AbstractMatrix{<:Real};
                      dir::Integer=1, disp=nothing,
                      hole_convention::Symbol=:conjugate)
        -> SparseMatrixCSC{ComplexF64, Int}

Build the zero-wavevector second Peierls derivative
`Dhat = d^2 H_BdG / dA_dir^2`. The finite-`q` phases from `u_q u_-q`
cancel, so this diamagnetic operator is independent of `q`. For bond
displacement `d = r_i - r_j`, its nonzero entries are

    Dhat_ij             = -h_ij d_dir^2
    Dhat_(i+N,j+N)      = +conj(h_ij) d_dir^2  (:conjugate; :singlet alias)
                         +h_ij d_dir^2        (:intervalley).

The off-diagonal Nambu blocks vanish and zero-displacement entries are
skipped. For Hermitian `h` and consistent bond displacements the construction
is Hermitian in both hole conventions. `disp(i, j)` should return the
minimum-image displacement on periodic geometries; raw coordinate differences
are used when `disp=nothing`.

This operator is kinetic-only by construction: it is built from `h`, and
pairing never enters, realizing the rigid-Δ convention.
"""
function nambu_diamagnetic(
    h::SparseMatrixCSC,
    pos::AbstractMatrix{<:Real};
    dir::Integer = 1,
    disp = nothing,
    hole_convention::Symbol = :conjugate,
)
    N = size(h, 1)
    size(h, 2) == N ||
        throw(ArgumentError("nambu_diamagnetic: h must be square (got $(size(h)))"))
    size(pos, 1) == N ||
        throw(ArgumentError("nambu_diamagnetic: pos has $(size(pos, 1)) rows; expected $N"))
    ndim = size(pos, 2)
    1 <= dir <= ndim || throw(
        ArgumentError("nambu_diamagnetic: dir must satisfy 1 <= dir <= $ndim (got $dir)"),
    )
    hole_convention =
        _canonical_hole_convention(hole_convention; caller = "nambu_diamagnetic")

    rows = Int[]
    cols = Int[]
    vals = ComplexF64[]
    I, J, V = findnz(h)
    sizehint!(rows, 2length(V))
    sizehint!(cols, 2length(V))
    sizehint!(vals, 2length(V))

    for k in eachindex(V)
        i = I[k]
        j = J[k]
        d = disp === nothing ? collect(view(pos, i, :) .- view(pos, j, :)) : disp(i, j)
        length(d) == ndim || throw(
            ArgumentError(
                "nambu_diamagnetic: disp($i, $j) has length $(length(d)); expected $ndim",
            ),
        )
        all(iszero, d) && continue
        d2 = d[dir]^2
        particle_bond = -V[k] * d2
        hole_bond = (hole_convention === :conjugate ? conj(V[k]) : V[k]) * d2
        push!(rows, i);
        push!(cols, j);
        push!(vals, ComplexF64(particle_bond))
        push!(rows, i + N);
        push!(cols, j + N);
        push!(vals, ComplexF64(hole_bond))
    end

    # Hermiticity follows from Hermitian h and d_ij^2 == d_ji^2; avoid an
    # O(nnz) runtime assertion here because this vertex is built at scale.
    return sparse(rows, cols, vals, 2N, 2N)
end

"""
    diamagnetic_term(op::BdGOperator, pos::AbstractMatrix{<:Real};
                     dir::Integer=1, disp=nothing, beta::Real,
                     NC::Integer=256, NR::Integer=8, rng=Xoshiro(0),
                     psi_in=nothing, volume::Real, g_J::Real=1.0,
                     kernel=JacksonKernel, Np::Integer=2*NC,
                     rescale_eps::Real=0.2,
                     a::Union{Nothing,Real}=nothing) -> Float64

Compute the lattice diamagnetic contribution

    Dia = (g_J / volume) sum_n f(E_n) <n|Dhat|n>,

where `Dhat` is `nambu_diamagnetic` and the BdG Fermi level is zero. It enters
the transverse electromagnetic kernel as `K_xx(q) = Dia - Pi(q)`. The
Chebyshev moments are probe-averaged estimates of
`Tr[Dhat T_m(H_scaled)] / (2N)`; the final `2N` factor restores the trace.
That estimator assumes a probe ensemble with `E[ψ ψ'] = I / (2N)`, which is
the caller's responsibility for supplied `psi_in` (identity columns, or any
weighted frame with `2N Ψ Ψ' / NR = I`, give the exact trace). The function
only rejects gross misnormalization: it throws an `ArgumentError` when the
mean squared column norm `sum(abs2, psi_in) / NR` lies outside `[1/2, 2]`,
which catches the common mistake of probes with `E|ψ|² = 2N`.
There is no `a`-Jacobian because the spectral `1/a` cancels `dE = a dx`, as
in `bdg_update`.

`g_J` depends on the Nambu layout, which the package does not infer. In the
reduced `(c_up, c_down^dagger)` layout every fermion mode appears once in the
spinor and `g_J = 1`. In a full `(c, c^dagger)` layout (spinless Kitaev, or
explicit spin with `i sigma_y Delta` pairing) every mode appears twice,
`H_mb = (1/2) Psi^dagger H_BdG Psi`, and the correct value is `g_J = 1/2`.

The primary entry point is `superfluid_stiffness(...; include_diamagnetic=true)`, which evaluates superconducting and normal terms
with common probes and a common scale (and passes its already device-resident
scaled operator via the internal `Hs` keyword; when supplied, `Hs.a` must
equal the requested scale, and it is placed like the operator). With a CUDA
GPU active, an operator that cannot be assembled to the device (a dense `h`
or matrix-free blocks) throws rather than mixing host and device residences.
"""
function diamagnetic_term(
    op::BdGOperator,
    pos::AbstractMatrix{<:Real};
    dir::Integer = 1,
    disp = nothing,
    beta::Real,
    NC::Integer = 256,
    NR::Integer = 8,
    rng = Xoshiro(0),
    psi_in = nothing,
    volume::Real,
    g_J::Real = 1.0,
    kernel = JacksonKernel,
    Np::Integer = 2 * NC,
    rescale_eps::Real = 0.2,
    a::Union{Nothing,Real} = nothing,
    Hs = nothing,
)
    op.h isa AbstractMatrix || throw(
        ArgumentError("diamagnetic_term needs an assembled sparse h to build the vertex"),
    )
    size(pos, 1) == op.N || throw(
        ArgumentError("diamagnetic_term: pos has $(size(pos, 1)) rows; expected $(op.N)"),
    )
    beta > 0 || throw(ArgumentError("diamagnetic_term: beta must be positive (got $beta)"))
    volume > 0 ||
        throw(ArgumentError("diamagnetic_term: volume must be positive (got $volume)"))
    NC >= 2 || throw(ArgumentError("diamagnetic_term: NC must be at least 2 (got $NC)"))
    Np > 0 || throw(ArgumentError("diamagnetic_term: Np must be positive (got $Np)"))
    0 < rescale_eps < 2 || throw(
        ArgumentError(
            "diamagnetic_term: rescale_eps must satisfy 0 < rescale_eps < 2 (got $rescale_eps)",
        ),
    )

    h_sparse = op.h isa SparseMatrixCSC ? op.h : sparse(op.h)
    Dhat = nambu_diamagnetic(
        h_sparse,
        pos;
        dir = dir,
        disp = disp,
        hole_convention = op.hole_convention,
    )
    scale = a === nothing ? rescale(op; eps = Float64(rescale_eps)).a : Float64(a)
    isfinite(scale) && scale > 0 ||
        throw(ArgumentError("diamagnetic_term: a must be finite and positive (got $scale)"))
    # On GPU, the assembled BdG matrix moves to the device once here; the
    # kpm_1d_current workspaces and vertex transfer follow the active device
    # (a non-device-assemblable operator throws rather than mix residences).
    # Internal callers pass an already-resident `Hs` to avoid a re-upload; a
    # supplied `Hs` is placed too, before the stability probe runs on it.
    if Hs === nothing
        Hs = ScaledOperator(_place_operator(op, dt_cplx, "diamagnetic_term"), scale, 0.0)
    else
        Hs.a == scale || throw(
            ArgumentError(
                "diamagnetic_term: supplied Hs has a=$(Hs.a) but the requested scale is $scale",
            ),
        )
        Hs = _place_operator(Hs, dt_cplx, "diamagnetic_term: Hs")
    end

    NH = 2 * op.N
    NC_int = Int(NC)
    stability = chebyshev_stability_probe(Hs, NH, NC_int)
    if !(stability <= 1.5)
        error(
            "Chebyshev recurrence is unstable (maximum probe norm $stability > 1.5); pass a larger rescale_eps (0 < rescale_eps < 2) or a larger scale a.",
        )
    end

    NR_int = Int(NR)
    if psi_in === nothing
        NR_int > 0 ||
            throw(ArgumentError("diamagnetic_term: NR must be positive (got $NR)"))
        psi_in = random_phase_vectors(rng, NH, NR_int)
    else
        NR_int = size(psi_in, 2)
    end
    size(psi_in) == (NH, NR_int) || throw(
        ArgumentError(
            "diamagnetic_term: psi_in has size $(size(psi_in)); expected ($NH, $NR_int)",
        ),
    )
    _check_probe_normalization(psi_in, "diamagnetic_term")

    # The diamagnetic vertex is Hermitian, so its trace is real.
    Gamma = real.(kpm_1d_current(Hs, Dhat, NC_int, NR_int, NH; psi_in = psi_in))
    Np_int = Int(Np)
    gh = kernel.(0:(NC_int-1), NC_int) .* hn.(0:(NC_int-1))
    nodes, _ = gausschebyshevt(Np_int)
    wf = fermiFunctions(0.0, Float64(beta)).(scale .* nodes) ./ Np_int
    C = cos.((0:(NC_int-1)) .* acos.(nodes'))
    Dia_raw = dot(gh .* Gamma, C * wf)
    return Float64(g_J * NH / volume * Dia_raw)
end

# The `2N` trace prefactor assumes E[ψψ'] = I/(2N). That ensemble property is
# the caller's to ensure; this only catches probes normalized to E|ψ|² = 2N.
function _check_probe_normalization(psi_in, caller)
    NR = size(psi_in, 2)
    NR > 0 || throw(ArgumentError("$caller: psi_in must have at least one column"))
    mean_norm2 = sum(abs2, psi_in) / NR
    1 / 2 <= mean_norm2 <= 2 || throw(
        ArgumentError(
            "$caller: psi_in has mean squared column norm $mean_norm2; the 2N trace prefactor assumes E[ψψ'] = I/(2N), i.e. a mean squared norm of 1",
        ),
    )
    return nothing
end

"""
    _kpm2d_workspace(NH::Integer, NR::Integer;
                     arr_size::Integer, right_block::Integer) -> NamedTuple

Allocate the complete workspace keyword set consumed by `kpm_2d!` for an
already resolved blocking (see [`kpm_2d_blocking`](@ref)).
"""
function _kpm2d_workspace(NH::Integer, NR::Integer; arr_size::Integer, right_block::Integer)
    NH > 0 || throw(ArgumentError("_kpm2d_workspace: NH must be positive (got $NH)"))
    NR > 0 || throw(ArgumentError("_kpm2d_workspace: NR must be positive (got $NR)"))
    arr_size >= 2 || throw(
        ArgumentError("_kpm2d_workspace: arr_size must be at least 2 (got $arr_size)"),
    )
    right_block >= 1 || throw(
        ArgumentError(
            "_kpm2d_workspace: right_block must be at least 1 (got $right_block)",
        ),
    )
    return (
        ψ0r = maybe_on_device_zeros(dt_cplx, NH, NR),
        Jψ0r = maybe_on_device_zeros(dt_cplx, NH, NR),
        JTnHJψr = maybe_on_device_zeros(dt_cplx, NH, NR, right_block),
        ψall_r = maybe_on_device_zeros(dt_cplx, NH, NR, 3),
        ψ0l = maybe_on_device_zeros(dt_cplx, NH, NR),
        ψall_l = maybe_on_device_zeros(dt_cplx, NH, NR, arr_size),
        ψw = maybe_on_device_zeros(dt_cplx, NH, NR),
        μblock = maybe_on_device_zeros(dt_cplx, right_block, arr_size),
    )
end

# Exact-trace odd-(n+m) stiffness moments vanish, at every q, when a unitary
# S = W τ_y W' (W = diag(e^{iθ}, e^{-iθ}), a global Nambu phase) anticommutes
# with H_BdG and commutes with J(±q). That needs a hole kinetic block equal to
# -h itself (:intervalley, or real h under :conjugate; then both vertex blocks
# coincide too) and D' == c D for a unimodular scalar c. The antiunitary
# particle-hole symmetry alone does not make them vanish. The tolerance is
# roundoff-level: a symmetry broken at 1e-9 leaves odd moments of that size.
function _even_parity_exact(op::BdGOperator)
    tol = 100 * eps()
    h = op.h
    if op.hole_convention === :conjugate && eltype(h) <: Complex
        vals = h isa SparseMatrixCSC ? nonzeros(h) : h
        maximum(x -> abs(imag(x)), vals; init = 0.0) <=
        tol * maximum(abs, vals; init = 0.0) || return false
    end
    op.D isa AbstractMatrix || return false
    D = SparseMatrixCSC{ComplexF64,Int}(sparse(op.D))
    vals = nonzeros(D)
    isempty(vals) && return true
    scale, k = findmax(abs, vals)
    scale == 0 && return true
    i = rowvals(D)[k]
    j = searchsortedlast(D.colptr, k)
    c = conj(D[j, i]) / vals[k]
    return maximum(abs, nonzeros(sparse(D') - c * D); init = 0.0) <= tol * scale
end

"""
    superfluid_stiffness(op::BdGOperator, pos::AbstractMatrix{<:Real},
                         q::AbstractVector{<:Real}; beta, eta, ...)
        -> NamedTuple

Compute the finite-`q` paired paramagnetic response

    D_s / pi = Re Pi_N - Re Pi_SC.

By default this is the paired paramagnetic subtraction of Eq. 24, with no
separate diamagnetic term. It is exact for strictly linear
(continuum-Dirac-like) dispersions, where the diamagnetic operator vanishes
and the subtraction removes the ultraviolet cutoff dependence. On a lattice,
pass `include_diamagnetic=true` to also compute

    Ds_over_pi_complete = (Re Pi_N - Re Pi_SC) + (Dia_SC - Dia_N).

The added diamagnetic difference vanishes as `Delta -> 0` (so the zero-gap
cancellation is exact) but is generically `O(Delta^2)`. The normal reference
retains the superconducting state's assembled hopping, chemical potential,
interaction, and converged Hartree density, changing only `Delta` to zero.

This is the package's fixed-gauge, rigid-`D` functional: Peierls phases enter
kinetic bonds only, and the pairing block contributes no current or
diamagnetic vertex. It reduces to the standard mean-field Kubo
(Scalapino–White–Zhang) treatment for onsite pairing. The normal reference
zeroes the entire pairing block while retaining hopping, chemical potential,
interaction, and Hartree density, and the free-energy-curvature anchor tests
exactly this functional. Local gauge covariance of a nonlocal pair field and
the charge-2e pairing response are out of scope.

Both responses use `Jalpha = J(q)` and `Jbeta = J(-q)`, the same probes,
`NC`, kernel, `Np`, `eta`, chemical potential, and Hartree field. The `2N`
trace prefactor assumes a probe ensemble with `E[ψ ψ'] = I / (2N)`; for
supplied `psi_in` that is the caller's responsibility (identity columns, or
any weighted frame with `2N Ψ Ψ' / NR = I`, give the exact trace). Only gross
misnormalization is rejected: an `ArgumentError` is thrown when the mean
squared column norm lies outside `[1/2, 2]`, as for probes with
`E|ψ|² = 2N`. Candidate
SC and normal scales are estimated separately, then both calculations use
`a_common = max(a_SC, a_N)`. This gives the subtraction equal physical
regularization because finite-`NC` Jackson broadening scales as `a/NC`.

The default returned quantity is the finite-`q` paired paramagnetic response,
and its NamedTuple fields are unchanged. With `include_diamagnetic=true`, the
return additionally contains `Dia_SC`, `Dia_N`, and
`Ds_over_pi_complete`. `Ds_over_pi` is its transverse `q -> 0` limit only
under the documented continuum/paramagnetic-only definition. Choose `q`
perpendicular to `dir`, typically `q_y = 2pi/L_y` for an `x` current, and
scan several commensurate wavevectors for extrapolation. Choose `eta` between
the finite-size level spacing and the gap, and as a resolution rule use
`eta >= 5*a_common*pi/NC`. `eta = 0` uses the static two-energy response and
requires `beta * a_common <= 1e13`, checked before any moments. Vertices are
always built from the unrescaled assembled hopping.

All returned responses carry the prefactor `g_J * 2N / volume`, and `g_J`
depends on the Nambu layout, which the package does not infer. In the reduced
`(c_up, c_down^dagger)` layout every fermion mode appears once in the spinor
and `g_J = 1`. In a full `(c, c^dagger)` layout (spinless Kitaev, or explicit
spin with `i sigma_y Delta` pairing) every mode appears twice,
`H_mb = (1/2) Psi^dagger H_BdG Psi`, and the correct value is `g_J = 1/2`.

The two moment runs share one `kpm_2d!` workspace whose blocking is resolved
once by [`kpm_2d_blocking`](@ref) with `NH = 2N` (the BdG dimension):
`arr_size`, `right_block`, and `workspace_bytes` default to `:auto`, so the
left recurrence block grows to the largest size the memory budget allows
(capped at `NC`). Explicit integers are passed through unchanged.
`workspace_bytes` budgets that shared kpm_2d workspace only: the moment
matrices, operators, vertices, probes, and the diamagnetic traces' buffers are
outside it (the reference to the workspace is dropped before those traces
run). A budget too small for the minimum workspace throws an `ArgumentError`,
as does `KPM_WORKSPACE_BYTES` set that small for the `:auto` budget.

`moment_parity=:EVEN` zeroes the odd-`(n+m)` moments of the stochastic
estimator. It is accepted only when the *exact-trace* odd moments vanish, so
the zeroed entries are pure probe noise and the estimator stays unbiased; for
a fixed probe realization the individual estimate does change (with identity
probes it does not, to roundoff). The function certifies a sufficient
condition: a *unitary* operator, a global Nambu phase times `tau_y`,
anticommuting with `H_BdG` and commuting with `J(±q)`. It exists when the hole
kinetic block is `-h` itself (`hole_convention=:intervalley`, or real `h`
under `:conjugate`) and `D' == c*D` for a unimodular scalar `c` (onsite gap of
uniform phase, real even- or odd-parity bond pairing, Hermitian `D`), both
checked to roundoff. The antiunitary particle-hole symmetry (`tau_y K` or
`tau_x K`) does not by itself make the odd moments vanish. Otherwise, and for
`:ODD`, the function throws an `ArgumentError`.

With a CUDA GPU active, both moment computations (and the optional
diamagnetic traces) run on the device: the assembled BdG matrices, vertices,
probes, and Chebyshev workspaces are moved automatically, while scale
estimation and the spectral reconstruction stay on the host. Operators that
cannot be assembled to the device (a dense `h` or matrix-free blocks) throw
an `ArgumentError` here rather than mixing host and device residences —
sparsify/assemble the blocks or run without the GPU device.
"""
function superfluid_stiffness(
    op::BdGOperator,
    pos::AbstractMatrix{<:Real},
    q::AbstractVector{<:Real};
    beta::Real,
    eta::Real,
    omega::Real = 0.0,
    dir::Integer = 1,
    disp = nothing,
    NC::Integer = 256,
    NR::Integer = 8,
    rng = Xoshiro(0),
    psi_in = nothing,
    volume::Real,
    g_J::Real = 1.0,
    kernel = JacksonKernel,
    Np::Integer = 2 * NC,
    moment_parity::Symbol = :NONE,
    arr_size = :auto,
    right_block = :auto,
    workspace_bytes = :auto,
    rescale_eps::Real = 0.2,
    verbose::Integer = 0,
    include_diamagnetic::Bool = false,
)
    op.h isa AbstractMatrix || throw(
        ArgumentError(
            "superfluid_stiffness needs an assembled sparse h to build vertices; matrix-free users can call nambu_current_q-equivalent vertices + kpm_2d + two_energy_response directly",
        ),
    )
    size(pos, 1) == op.N || throw(
        ArgumentError(
            "superfluid_stiffness: pos has $(size(pos, 1)) rows; expected $(op.N)",
        ),
    )
    0 < rescale_eps < 2 || throw(
        ArgumentError(
            "superfluid_stiffness: rescale_eps must satisfy 0 < rescale_eps < 2 (got $rescale_eps)",
        ),
    )
    # Mirror two_energy_response's checks so bad input fails before any moments.
    beta > 0 ||
        throw(ArgumentError("superfluid_stiffness: beta must be positive (got $beta)"))
    eta >= 0 ||
        throw(ArgumentError("superfluid_stiffness: eta must be nonnegative (got $eta)"))
    isnan(omega) && throw(ArgumentError("superfluid_stiffness: omega must not be NaN"))
    eta == 0 &&
        !(omega == 0 && isfinite(beta)) &&
        throw(ArgumentError("eta=0 requires omega=0 and finite beta"))
    volume > 0 ||
        throw(ArgumentError("superfluid_stiffness: volume must be positive (got $volume)"))
    NC >= 2 || throw(ArgumentError("superfluid_stiffness: NC must be at least 2 (got $NC)"))
    Np > 0 || throw(ArgumentError("superfluid_stiffness: Np must be positive (got $Np)"))
    moment_parity in (:NONE, :EVEN) || throw(
        ArgumentError(
            "superfluid_stiffness: moment_parity must be :NONE or :EVEN (got $moment_parity)",
        ),
    )
    moment_parity === :EVEN &&
        !_even_parity_exact(op) &&
        throw(
            ArgumentError(
                "superfluid_stiffness: moment_parity=:EVEN needs exact-trace odd moments that vanish; it is accepted only for a real h (or hole_convention=:intervalley) and a pairing matrix with D' == c*D for a unimodular scalar c (e.g. an onsite gap of uniform phase, or real even- or odd-parity bond pairing), both to roundoff. Use moment_parity=:NONE.",
            ),
        )

    op_n = BdGOperator(
        op.h;
        mu = op.μ,
        U = copy(op.U),
        n = copy(op.n),
        Delta = zeros(ComplexF64, op.N),
        hole_convention = op.hole_convention,
        h_hole = op.hole_convention === :conjugate ? op.h_hole : nothing,
        assume_intervalley = op.hole_convention === :intervalley,
    )
    h_sparse = op.h isa SparseMatrixCSC ? op.h : sparse(op.h)
    Jq = nambu_current_q(
        h_sparse,
        pos,
        q;
        dir = dir,
        disp = disp,
        hole_convention = op.hole_convention,
    )
    Jmq = nambu_current_q(
        h_sparse,
        pos,
        -q;
        dir = dir,
        disp = disp,
        hole_convention = op.hole_convention,
    )
    q_norm = norm(q)
    if q_norm > 0 && abs(q[dir]) > 1e-12 * q_norm
        @warn "superfluid_stiffness: q has a longitudinal component; transverse stiffness requires q perpendicular to dir"
    end

    rh_sc = rescale(op; eps = Float64(rescale_eps))
    rh_n = rescale(op_n; eps = Float64(rescale_eps))
    a_common = max(rh_sc.a, rh_n.a)
    Float64(eta) == 0 && _check_static_resolution(beta, a_common)
    # Scale estimation runs on the host (deterministic, one-time); the moment
    # recurrences run wherever the active device puts the assembled operator.
    # A non-device-assemblable operator throws rather than mix residences.
    op_placed = _place_operator(op, dt_cplx, "superfluid_stiffness")
    op_n_placed = _place_operator(op_n, dt_cplx, "superfluid_stiffness")
    Hs_sc = ScaledOperator(op_placed, a_common, 0.0)
    Hs_n = ScaledOperator(op_n_placed, a_common, 0.0)

    NH = 2 * op.N
    NR_int = Int(NR)
    if psi_in === nothing
        NR_int > 0 ||
            throw(ArgumentError("superfluid_stiffness: NR must be positive (got $NR)"))
        psi_in = random_phase_vectors(rng, NH, NR_int)
    else
        NR_int = size(psi_in, 2)
    end
    size(psi_in) == (NH, NR_int) || throw(
        ArgumentError(
            "superfluid_stiffness: psi_in has size $(size(psi_in)); expected ($NH, $NR_int)",
        ),
    )
    _check_probe_normalization(psi_in, "superfluid_stiffness")

    NC_int = Int(NC)
    stability_sc = chebyshev_stability_probe(Hs_sc, NH, NC_int)
    stability_n = chebyshev_stability_probe(Hs_n, NH, NC_int)
    max_stability = max(stability_sc, stability_n)
    if !(max_stability <= 1.5)
        error(
            "Chebyshev recurrence is unstable (maximum probe norm $max_stability > 1.5); pass a larger rescale_eps (0 < rescale_eps < 2).",
        )
    end
    # One workspace serves both runs, so the budget is resolved once, after
    # the operators are resident (the device budget is a fraction of free
    # memory).
    blocking = kpm_2d_blocking(
        NH,
        NR_int,
        NC_int;
        workspace_bytes = workspace_bytes,
        arr_size = arr_size,
        right_block = right_block,
    )
    ws = _kpm2d_workspace(
        NH,
        NR_int;
        arr_size = blocking.arr_size,
        right_block = blocking.right_block,
    )
    mu_sc = zeros(dt_cplx, NC_int, NC_int)
    mu_n = zeros(dt_cplx, NC_int, NC_int)
    kpm_2d!(
        Hs_sc,
        Jq,
        Jmq,
        NC_int,
        NR_int,
        NH,
        mu_sc,
        psi_in;
        ws...,
        moment_parity = moment_parity,
        verbose = verbose,
    )
    kpm_2d!(
        Hs_n,
        Jq,
        Jmq,
        NC_int,
        NR_int,
        NH,
        mu_n,
        psi_in;
        ws...,
        moment_parity = moment_parity,
        verbose = verbose,
    )
    # Drop the reference; when it is reclaimed is up to the GC.
    ws = nothing

    Np_int = Int(Np)
    Pi_SC = two_energy_response(
        mu_sc,
        a_common;
        b = 0.0,
        beta = beta,
        eta = eta,
        omega = omega,
        Ef = 0.0,
        NH = NH,
        volume = volume,
        g_J = g_J,
        kernel = kernel,
        Np = Np_int,
    )
    Pi_N = two_energy_response(
        mu_n,
        a_common;
        b = 0.0,
        beta = beta,
        eta = eta,
        omega = omega,
        Ef = 0.0,
        NH = NH,
        volume = volume,
        g_J = g_J,
        kernel = kernel,
        Np = Np_int,
    )

    result = (
        Ds_over_pi = real(Pi_N) - real(Pi_SC),
        Pi_SC = Pi_SC,
        Pi_N = Pi_N,
        a_SC = rh_sc.a,
        a_N = rh_n.a,
        a_common = a_common,
        q = collect(Float64, q),
        dir = Int(dir),
        eta = Float64(eta),
        beta = Float64(beta),
        omega = Float64(omega),
        NC = NC_int,
        NR = NR_int,
        Np = Np_int,
    )
    if include_diamagnetic
        Dia_SC = diamagnetic_term(
            op,
            pos;
            dir = dir,
            disp = disp,
            beta = beta,
            NC = NC_int,
            NR = NR_int,
            psi_in = psi_in,
            volume = volume,
            g_J = g_J,
            kernel = kernel,
            Np = Np_int,
            rescale_eps = rescale_eps,
            a = a_common,
            Hs = Hs_sc,
        )
        Dia_N = diamagnetic_term(
            op_n,
            pos;
            dir = dir,
            disp = disp,
            beta = beta,
            NC = NC_int,
            NR = NR_int,
            psi_in = psi_in,
            volume = volume,
            g_J = g_J,
            kernel = kernel,
            Np = Np_int,
            rescale_eps = rescale_eps,
            a = a_common,
            Hs = Hs_n,
        )
        return merge(
            result,
            (
                Dia_SC = Dia_SC,
                Dia_N = Dia_N,
                Ds_over_pi_complete = result.Ds_over_pi + Dia_SC - Dia_N,
            ),
        )
    end
    return result
end
