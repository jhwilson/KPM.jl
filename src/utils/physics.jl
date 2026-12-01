using FastGaussQuadrature: gausslegendre

#export sigmaMatrices, sigmaMatricesDot, fermiFunction, fermiFunctions
#export gammaMatrices
#export σx, σy, σz, σ0 
#export σ2dot, σ3dot

"""
    fermiFunction(E, E_f, beta)

calculate Fermi-Dirac function at energy E, Fermi energy μ and temperature β =1/T.
Input and output all Float64.
Infinite β only allowed when accessing fermi energy through fermiFunctions(). [For performance reason for now. TODO: allow β=Inf here withouth perf. reduction. ]

Allow sloppy use of type as long as convertion is available, if using keyword arguments.
"""
function fermiFunction(E::Float64, E_f::Float64, beta::Float64)
    return 1/(exp((E-E_f)*beta)+1);
end
fermiFunction(; E, E_f, beta) = fermiFunction(Float64(E), Float64(E_f), Float64(beta))

"""
    fermiFunctions(E_f::Float64, beta::Float64)

returns a fermi function with given E_f and beta.

Allow sloppy use of type as long as convertion is available, if using keyword arguments.
"""
function fermiFunctions(E_f::Float64, beta::Float64)
    f(x) = fermiFunction(Float64(x), E_f, beta)
    g(x) = ((x < E_f) + (x <= E_f)) / 2
    if isinf(beta)
        return g
    else
        return f
    end
end
fermiFunctions(; E_f, beta) = fermiFunctions(Float64(E_f), Float64(beta))

# Composite Gauss–Legendre rule for ∫_{θlo}^{θhi} f(cos θ) g(θ) dθ, with
# θ = acos(x), f(x) = 1/(exp(βa (x - xF)) + 1) the occupation in rescaled
# units (βa = β·a ≥ 0), and g resolved by `nodes_per_π` nodes per π of θ.
# The returned weights include f.
# A fixed node grid would place a Fermi edge sharper than its spacing with
# O(spacing) error, so the panels are tied to xF instead: at βa = Inf the
# step is the lower limit θF = acos(xF) (occupied ⟺ θ > θF); at finite
# βa > 0 breakpoints sit at x = xF + m/βa, where f varies, and x > xF + 40/βa
# (f < 5e-18) is dropped; βa = 0 is the constant occupation 1/2.
# `extra_breaks` adds caller breakpoints (e.g. for a non-polynomial g); those
# outside the integrated interval are ignored.
# `stable_argument = true` evaluates βa (cos θ - xF) without cancellation (see
# `_cos_minus`); the default keeps the plain form its existing callers were
# validated with, bit for bit.
const FERMI_PANEL_OFFSETS = (-40, -10, -3, 0, 3, 10)
const FERMI_PANEL_MIN_NODES = 16

function fermi_theta_quadrature(
    xF::Real,
    βa::Real,
    θlo::Real,
    θhi::Real,
    nodes_per_π::Integer;
    extra_breaks = (),
    stable_argument::Bool = false,
)
    θof(x) = acos(clamp(x, -1.0, 1.0))
    θ = Float64[]
    w = Float64[]
    lo = iszero(βa) ? θlo : max(θlo, θof(isinf(βa) ? xF : xF + 40 / βa))
    lo < θhi || return θ, w
    breaks = [lo, θhi]
    0 < βa < Inf && append!(breaks, (θof(xF + m / βa) for m in FERMI_PANEL_OFFSETS))
    append!(breaks, extra_breaks)
    unique!(sort!(filter!(t -> lo <= t <= θhi, breaks)))
    for k = 1:(length(breaks)-1)
        t1, t2 = breaks[k], breaks[k+1]
        n = max(FERMI_PANEL_MIN_NODES, ceil(Int, nodes_per_π * (t2 - t1) / π))
        s, v = gausslegendre(n)
        append!(θ, (t1 + t2) / 2 .+ (t2 - t1) / 2 .* s)
        append!(w, (t2 - t1) / 2 .* v)
    end
    if iszero(βa)
        w ./= 2
    elseif isfinite(βa) && stable_argument
        θF = θof(xF)
        w .*= @. 1 / (exp(βa * _cos_minus(θ, xF, θF)) + 1)
    elseif isfinite(βa)
        w .*= @. 1 / (exp(βa * (cos(θ) - xF)) + 1)
    end
    return θ, w
end

# cos θ - xF with θF = acos(xF). Near θ = θF, and near a band edge when
# |xF| ≥ 1, the plain difference cancels to an absolute error ~eps, which a
# cold edge (βa ≳ 1e8) amplifies; the product forms do not subtract (for
# interior xF they use the rounded θF, an O(eps) shift of the Fermi level).
function _cos_minus(θ, xF, θF)
    xF >= 1 && return -2 * sin(θ / 2)^2 - (xF - 1)
    xF <= -1 && return 2 * cos(θ / 2)^2 - (1 + xF)
    return -2 * sin((θ + θF) / 2) * sin((θ - θF) / 2)
end

"""
    fermi_window(E_f, beta)

Return the thermal window function `w(E) = -df/dE = beta*f(E)*(1-f(E))` for
the Fermi function at Fermi energy `E_f` and inverse temperature `beta`.
Throws `ArgumentError` for `beta <= 0` or `beta == Inf` (the window
degenerates to a delta function, which callers reject; the physically relevant
`T -> 0` thermoelectric statement is the Mott relation).
"""
function fermi_window(E_f::Float64, beta::Float64)
    isfinite(beta) && beta > 0 ||
        throw(ArgumentError("fermi_window: beta must be finite and positive."))
    function window(E)
        f = fermiFunction(Float64(E), E_f, beta)
        return beta * f * (1 - f)
    end
    return window
end
fermi_window(E_f, beta) = fermi_window(Float64(E_f), Float64(beta))
