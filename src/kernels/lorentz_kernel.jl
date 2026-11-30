"""
    LorentzKernels(λ::Real)

Returns function LorentzKernel(n, N) that evaluates the Lorentz kernel
`sinh(λ(1-n/N))/sinh(λ)` with parameter `λ > 0` at the n-th expansion
coefficient with N in total (NC). The damping acts as a Lorentzian lifetime
broadening only where the reflected `e^{-2λ}` term is negligible (λ ≳ 2);
see [`greens`](@ref) for the equivalent width.
"""
function LorentzKernels(λ::Real)
    (isfinite(λ) && λ > 0) || throw(
        ArgumentError(
            "LorentzKernels: λ must be finite and positive (got $λ); λ ≲ 2 also degrades the Lorentzian-broadening correspondence",
        ),
    )
    λf = float(λ)
    LorentzKernel(n::Integer, N::Integer) = sinh(λf*(1-n/N))/sinh(λf)
    return LorentzKernel
end
