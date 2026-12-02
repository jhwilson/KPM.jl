module KPM

using Serialization

const dt_real = Float64
const dt_cplx = ComplexF64
const dt_num = Union{Float64,ComplexF64}

include("device.jl")

include("utils/Utils.jl")

include("kernels/kernels.jl")

include("moment.jl")

include("applications/dos.jl")
include("applications/greens.jl")
include("applications/evolution.jl")
include("applications/chern_marker.jl")
include("applications/ldos_mu.jl")
include("applications/conductivity.jl")
include("applications/thermoelectric.jl")
include("applications/spectral_coefficients.jl")
include("applications/cpge.jl")
include("applications/optical_cond.jl")
include("applications/bdg.jl")
include("applications/stiffness.jl")
include("frontend.jl")

# The supported API. Every other name is internal and may change without
# notice. The package exports nothing: call these as `KPM.name`.
const PUBLIC_NAMES = (
    # rescaling, probes, device query and transfer
    :rescale, :RescaledHamiltonian, :ScaledOperator, :spectral_radius, :normalizeH,
    :random_phase_vectors, :whichcore, :to_device,
    # typed moments
    :dos_moments, :DosMoments, :cond_moments, :ConductivityMoments, :current_moments,
    :CurrentMoments,
    :green_moments, :ldos_moments, :GreenMoments,
    # raw moments
    :kpm_1d, Symbol("kpm_1d!"), :kpm_1d_current, Symbol("kpm_1d_current!"), :kpm_2d,
    Symbol("kpm_2d!"), :kpm_2d_blocking, :kpm_3d, Symbol("kpm_3d!"),
    # kernels
    :JacksonKernel, :LorentzKernels,
    # spectral reconstruction
    :dos, :dos0, :greens, :ldos, :spectral_function, :spectral_weights,
    # DC transport
    :kubo_bastin_cond, :kubo_bastin_response, :KuboBastinResponse, :d_dc_cond, :dc_cond0,
    :dc_cond_single, :dc_long,
    # optical and second-order response
    :optical_cond, :optical_cond1, :optical_cond2, :d_optical_cond1, :d_optical_cond2,
    :cpge, :d_cpge,
    # thermoelectric response
    :thermoelectric, :ThermoelectricResult, :transport_response, :TransportResponse,
    :transport_distribution, :transport_integrals, :seebeck_uVK, :fermi_window,
    # matrix-function action and Fermi projector
    :chebyshev_action, Symbol("chebyshev_action!"), :fermi_coefficients, :fermi_projector,
    # Chern markers and evolution
    :chern_marker, :chern_marker_average, :chern_marker_region, :evolve, Symbol("evolve!"),
    :evolution_order,
    # BdG
    :BdGOperator, :BdGSCFResult, :PairingChannel, :pairing_matrix, :channel_amplitude,
    Symbol("bdg_solve!"), :bdg_update, :bdg_channel_update, :bdg_assemble, :bdg_checkpoint,
    Symbol("bdg_restore!"),
    :bdg_site_moments, :bdg_local_moments, :bdg_channel_moments, :LocalBdGMoments,
    :ChannelBdGMoments,
    # stiffness
    :nambu_current_q, :nambu_diamagnetic, :superfluid_stiffness, :diamagnetic_term,
    :two_energy_response, :two_energy_nodes, :TwoEnergyNodes,
)

# `public` exists from Julia 1.11; the compat lower bound is 1.10.
@static if VERSION >= v"1.11.0-DEV.469"
    eval(Expr(:public, PUBLIC_NAMES...))
end

end # module
