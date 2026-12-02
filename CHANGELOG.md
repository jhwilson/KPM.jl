# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.3.0] — unreleased

### Changed

- `kpm_1d_current` now computes the complex `Tr[J T_n]/D`; it previously used
  the real part of `⟨psi|J† T_n|psi⟩`, which vanishes for bond currents.
- `optical_cond1` and `optical_cond2` now use the correct Chebyshev weight and
  factor-of-two convention, the Kubo–Bastin index orientation for unequal
  operators, analytically continued Green coefficients, and adaptive
  quadrature with an explicit error contract. The `Omega` keyword was removed
  and `lambda` was added; `d_optical_cond1` and `d_optical_cond2` are host-side
  and no longer accept `delta`.
- `cpge` now returns the bare three-current `chi_alpha_beta_gamma` without an
  `Omega` or `1/(omega1*omega2)` prefactor. Calls with `omega2 = -omega1` are
  supported through `delta` or `lambda` regularization, with corrected index
  orientation and Chebyshev factor-of-two convention.
- kpm_3d/kpm_3d! now take the three operators in trace order:
  μ[n,m,p] = Tr[Jα T_m Jβ T_n Jγ T_p]/D (previously Jβ and Jγ were exchanged).
- `d_dc_cond` and `dos` support arbitrary derivative order through
  ForwardDiff; Zygote is no longer a dependency.
- The finite-`beta` `chern_marker` documentation now distinguishes the
  smoothed Fermi-operator marker from finite-temperature Hall conductivity.
- `d_optical_cond1` and `d_optical_cond2` now accept the finite resolved integrand at `omega = 0`.
- `cpge` and `d_cpge` now reject unregularized coincident Green edges at individual, sum, or opposite-edge frequency shifts.
- `optical_cond2` and typed `optical_cond` now require `lambda > 0` at `|omega_tilde| = 2`, where the unregularized integral is logarithmically singular.

- `dc_long` takes its operators as given: `H_norm` must be Hermitian and `Jα`
  is used exactly as passed. It previously reinterpreted both as
  upper-triangular Hermitian input, which gave the response of a different
  operator for the anti-Hermitian bond current. It gains a `b` keyword for
  centred rescalings, zeroes its accumulator workspace, accepts a single
  `kernel` function only, and no longer takes `debug_mode`. For the same
  probes it equals `dc_cond_single` on the `kpm_2d` moments.
- `kubo_bastin_cond` and finite-`beta` `fermi_coefficients` integrate in θ
  with panel breakpoints at the Fermi level and, for Kubo–Bastin, at the
  retained band edges. Zero-temperature metallic σ_xx no longer steps with the
  quadrature grid, and the large-`beta` coefficients approach the `beta = Inf`
  closed form. `kubo_bastin_cond` rejects negative `beta`.
- `superfluid_stiffness` chooses its `kpm_2d` blocking automatically
  (`arr_size`, `right_block`, new `workspace_bytes`, all `:auto`), replacing a
  fixed `arr_size = 3`. `moment_parity = :EVEN` is refused unless the
  exact-trace odd moments vanish by a unitary symmetry, and `:ODD` is refused.
  Supplied probes with grossly wrong normalization are rejected, and
  reconstruction arguments are validated before any moments are computed.
- `kpm_3d` and `kpm_3d!` choose their blocking with `kpm_2d_blocking`
  (`arr_size`, `right_block`, new `workspace_bytes`, all `:auto`), replacing
  the fixed `arr_size = 3`. The budget covers the inner `kpm_2d` workspace
  only. Explicit block sizes keep their meaning, and `kpm_2d_blocking` no
  longer reads `KPM_WORKSPACE_BYTES` when `arr_size` is explicit. When
  `arr_size ≥ NC` the left Chebyshev states are computed once instead of once
  per outer order. `kpm_3d!` rejects an output smaller than `NC × NC × NC`
  before writing to it.
- `kpm_2d!` no longer accepts the workspace array keywords `ψ0r`, `Jψ0r`,
  `JTnHJψr`, `ψall_r`, `ψ0l`, `ψall_l`, `ψw` and `μblock`; passing one is a
  `MethodError`. The workspace is always allocated from the blocking that
  `arr_size`, `right_block` and `workspace_bytes` resolve to, so `NC = 1`,
  which ran only with supplied workspaces, now throws an `ArgumentError` like
  every other call. The output is zeroed only after the blocking and the
  probe sizes have been checked; a call that throws there leaves it unchanged
  (it used to be zeroed first).
- The `kpm_2d!` workspace (also used by `kpm_3d!` and `superfluid_stiffness`)
  is `arr_size + right_block + 3` recurrence blocks plus the GEMM result
  buffer, four blocks less than before: the right Chebyshev states advance in
  a two-slot ring without a block copy per step, the left recurrence is
  seeded in its own first two slots, and the right probe is staged in the
  right ring. `kpm_2d_blocking` reports the
  smaller footprint, so under a fixed `workspace_bytes` the automatic
  `arr_size` can be larger than before.
- Matrix-free operators passed to `kpm_2d!`, `kpm_2d`, `kpm_3d!` and
  `kpm_3d` must accept strided matrix views (`SubArray`s of the internal
  workspace) as the input block of their three-argument `mul!`. `H` and `Jα`
  of `kpm_2d!` and `Jγ` of `kpm_3d!` were previously given plain `Matrix`
  inputs there; an operator whose `mul!` accepts only `Matrix` operands now
  throws a `MethodError`. Defining the methods for `AbstractMatrix` (or
  `StridedMatrix`) operands, as the other products already required, is
  enough. The blocks of a matrix-free `BdGOperator` (`superfluid_stiffness`)
  likewise now receive views of the 3-D workspace as input.
- `dos` and `d_dc_cond` honour the `NC` keyword (it previously threw for any
  `NC` below the number of moments). `d_dc_cond` accepts `Real` arguments and
  bounds `NC` by the smaller moment dimension; `kubo_bastin_cond` warns when
  `NC` exceeds the available moments.
- `current_moments` rejects `rng` together with `psi_in` and validates probe
  sizes; `cond_moments` takes `psi_in_l`/`psi_in_r` as explicit keywords;
  typed `optical_cond` rejects current moments shorter than the conductivity
  moments.
- `RescaledHamiltonian` and the moment types require a finite positive `a` and
  a finite `b`; `rescale` rejects a negative `fixed_a`; `LorentzKernels`
  accepts any positive finite `Real`.
- `bdg_restore!` is all-or-nothing: a checkpoint that fails validation or
  conversion leaves the operator unchanged, and a non-finite saved μ throws.
  The restart warning reports a differing μ.
- On the CPU, the split accumulation behind `chebyshev_action!` (and so
  `evolve`, `fermi_projector`, `chern_marker`) and `dc_long`, taken when the
  number of active output slots is at most the thread count, is type-stable
  and makes one threaded call per recurrence step instead of one per slot. In
  the `chebyshev_action_slots_NH65536_NC{512,1024}_NR8_K2` benchmarks (8
  threads, supplied slots; increment from NC = 512 to 1024) a recurrence step
  allocates 92 times instead of 249, almost all of it the cost of the two
  `Threads.@threads` calls. Results are bit-identical for workspaces that do
  not share memory.
- `bdg_solve!` builds the moment extraction plan, the recurrence and moment
  storage, the Gauss–Chebyshev table and the gap-equation bond index once per
  solve instead of once per iteration; the `kernel` is still evaluated on every
  iteration. In the onsite benchmark case (N = 256, NC = 256, batch size 64,
  default kernel, one thread) an iteration allocates 1.7 MB in 269 allocations
  instead of 10.4 MB in 5010, for about 4.3 MB once per solve.
  `bdg_channel_moments` and `bdg_site_moments` allocate their work arrays once
  per call instead of once per batch and gather moments on the host without
  temporaries. With a kernel returning `Float64` (such as the default),
  `bdg_channel_update` no longer allocates for every bond: its gap-equation
  loop ran on values whose type the compiler could not infer. Fields,
  residuals and scales are bit-identical for the same inputs.
- `dc_long` passes its kernel weights to the accumulation as column views
  instead of copying a column of the weight table at every step.
- `dc_long` throws an `ArgumentError` when its workspaces `ψr`, `ψ0` and
  `ψall_r` share memory.
- Kubo–Bastin and Kubo–Greenwood reconstruction (`kubo_bastin_cond`,
  `transport_distribution`, `transport_integrals`, `thermoelectric`) now
  costs O(nodes · NC) per evaluation after one O(NC²) reduction of the
  moments, instead of O(nodes · NC²).
- `kubo_bastin_cond` throws an `ArgumentError` for `NC ≤ 0`, and the default
  `sigma_min` band scan of the scalar `thermoelectric` sizes its grid from `NC`
  after clamping to the moment table.
- Every reconstruction from a stored moment table reduces an `NC` above the
  moment limit to that limit with one warning naming both values, and throws an
  `ArgumentError` for `NC ≤ 0`, except that `dos`, `dos0`, `d_dc_cond` and the
  `greens` family keep `NC = 0` as "all moments" and reject only negative `NC`.
  The limit is the smallest table dimension, and for `greens`, `ldos` and
  `spectral_function` the number of moments (first axis). `dc_cond0` and
  `dc_cond_single` previously threw a `BoundsError` for an oversized `NC` and
  returned zero for `NC ≤ 0`; their default stays `size(mu, 1)`, so a table
  with a shorter second axis warns at the default. `transport_response`,
  `transport_distribution`, `transport_integrals` and `thermoelectric` clamped
  without a warning. `optical_cond1`, `optical_cond2`, `d_optical_cond1`,
  `d_optical_cond2`, `cpge` and `d_cpge` threw an `ArgumentError` for an
  oversized `NC`, and the `d_optical_cond1`/`d_optical_cond2` grid methods
  returned empty arrays for `NC ≤ 0` at the default `N_int`. `dos` and `dos0`
  returned a meaningless result and `d_dc_cond` threw an `AssertionError` for
  negative `NC`; `greens` already rejected it. `spectral_function` gives one
  clamp warning instead of two. Defaults derived from `NC` (`quad_N = 8NC`,
  `N_int = 2NC`) still use the requested `NC`. The tensor `thermoelectric`
  sizes its default `sigma_min` band scan from the reduced `NC`, as the scalar
  method already did. `two_energy_nodes` and
  `two_energy_response` (matrix and `ConductivityMoments` methods) threw an
  `ArgumentError` for an oversized `NC`; they still require a square table
  with at least 2 moments per axis.
- The static case of `two_energy_response` (`eta = 0`, also used by
  `superfluid_stiffness` with `eta = 0`) is now the continuum double integral
  of the kernel-improved moment polynomial against the Fermi divided
  difference, computed in closed form from the anti-diagonal sums of the
  moments and the Chebyshev coefficients of the Fermi function. It no longer
  depends on `Np` or on where `Ef` falls between Gauss–Chebyshev nodes. The
  former code sampled the Fermi function on the `Np` nodes, which erred by up
  to ~1e-2 relative once `beta * a * pi / Np` exceeded a few, and replaced the
  divided difference by the midpoint derivative on a strip of fixed width
  `1e-8 max(a, 1)` in energy (every pair for `a ≲ 1e-8`). The new value is
  accurate to about `max(1e-13, 2 NC eps)` times
  `g_J NH sum|mu_tilde| / (volume a)`, with `mu_tilde` the kernel-improved
  moment table (measured for `NC` up to 1024, `Ef` inside, at, and outside
  the band edges). The static case now requires `beta * a <= 1e13` and
  throws an `ArgumentError` above it, where the Fermi edge is narrower than
  double precision resolves in `(E - b)/a`. `TwoEnergyNodes` gains the field
  `P`, and its constructor takes it after `x`. The `eta > 0` path is
  unchanged. Responses are in `[J]^2 / (energy × volume)`. Inputs are assumed
  to be of ordinary floating-point magnitude: moment tables or scales near
  `1e±300` are outside the supported range.
- With a GPU active, the entry points that place their own operators
  (`kpm_1d!`, `kpm_1d_current!`, `kpm_2d!`, `kpm_3d!` and the allocating
  forms that call them, the typed `evolve`, `fermi_projector`,
  `chern_marker`, `chern_marker_region`, and `superfluid_stiffness` and
  `diamagnetic_term`) throw an `ArgumentError` for an operator that cannot
  move to the device: a `SubArray`, `Hermitian`, `Symmetric` or `Adjoint`
  wrapper (of a host or device matrix; a contiguous view of a `CuArray` is a
  `CuArray` and moves), a `BdGOperator` whose `h` is not sparse or whose
  `h_hole` or `D` is matrix-free, or another matrix-free operator. The typed
  `evolve`, `fermi_projector` and Chern markers previously ran such a host
  operator on the host, which `evolve!` and `chebyshev_action!` still do;
  the moment routines previously combined it with device workspaces. An
  operator already on the device whose element type differs from the one the
  routine computes in (`ComplexF64` by default; `eltype(α_all)` for the two
  `kpm_1d!` methods) now throws instead of being used as is. `bdg_solve!`
  still runs an operator it cannot place on the host.

### Removed

- `d_dc_cond_old`, `Lambda_nm`, and the unused `broadcast_dot_1d_1d!` and
  `broadcast_dot_reduce_avg_2d_1d!` helpers.
- The `JTn1HJψr` and `sub_*` workspace keywords of `kpm_3d!`; the inner
  workspace is now allocated from the chosen blocking.

### Added

- A defined public API: `KPM.PUBLIC_NAMES` lists the supported names, which
  are declared `public` on Julia 1.11 and later. Nothing is exported. Names
  outside the list are internal and may change without notice, and the
  documentation now publishes only the public ones. Internal from here on,
  among names the documentation used to list: the device helpers
  (`maybe_to_device`, `maybe_to_host`, `maybe_on_device_zeros`,
  `maybe_on_device_rand`), `ldos_mu`, `wrapAdd`, `isNotBoundary`,
  `timestamp`, `fermiFunctions`, `seebeck_solve`, `evolution_coefficients`,
  `evolution_tail` and `green_coefficients!`.
- `to_device(x[, T])` places an operator or array on the active device, with
  element type `T`, and throws for an operand it cannot move; without a GPU
  it returns `x` unchanged. It replaces the internal `maybe_to_device` that
  the `bdg_channel_moments` documentation named. `Array(x)` copies a device
  array back.
- `chebyshev_action` and `chebyshev_action!` are public: the general
  `f(H)` applied to a block of vectors from caller-supplied Chebyshev
  coefficients. The `slots` keyword lets repeated calls reuse the two
  recurrence workspaces.
- `KuboBastinResponse` (`kubo_bastin_response`) and `TransportResponse`
  (`transport_response`): a conductivity moment table reduced once to the
  Fourier or Chebyshev coefficients of its node contraction, for sweeps of
  `kubo_bastin_cond`, `transport_distribution`, `transport_integrals` and
  `thermoelectric` over Fermi energy, chemical potential and temperature.
- `CurrentMoments`, `current_moments`, and the typed `optical_cond` API, which
  accepts physical energies and returns two-dimensional conductivity in
  `e^2/h`.
- `rescale(H; fixed_a, fixed_b)` for a caller-chosen scale and centre.
- Documentation of the `g_J` rule for `superfluid_stiffness` and
  `diamagnetic_term`: 1 for the reduced `(c↑, c†↓)` layout, 1/2 for a full
  `(c, c†)` Nambu layout.
- `two_energy_nodes` and `TwoEnergyNodes`: the node contraction of the 2D
  moments, built once and passed to `two_energy_response` to sweep `beta`,
  `eta`, `omega`, or `Ef` at `O(Np^2)` cost per point without an `Np × Np`
  allocation.
- Documentation of the `eta → 0` limit of the `two_energy_response` node sum
  at fixed `Np`: for `omega = 0` and finite `beta` it tends to the
  off-diagonal node sum, which omits an `O(1/Np)` diagonal contribution to the
  static value; the band-centre spacing `π a / Np` is a guide for resolving
  the width-`eta` kernel near a resonance. Also that the `TwoEnergyNodes`
  constructor cannot verify the provenance of its arrays.
