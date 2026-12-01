#!/usr/bin/env julia

# Benchmark the KPM compute core.  This file deliberately bootstraps its local
# environment instead of using [sources], which keeps it compatible with Julia
# 1.10 while always testing the package adjacent to this benchmarks directory.
import Pkg

const BENCHMARK_DIR = @__DIR__
const PACKAGE_DIR = normpath(joinpath(BENCHMARK_DIR, ".."))
Pkg.develop(path = PACKAGE_DIR)

using BenchmarkTools
using KPM
using LinearAlgebra
using Printf
using Random
using SparseArrays

const SEED = 1234
const BENCH_SAMPLES = 3
const BENCH_SECONDS = 60
# The requested NC=256 2D suite, and then NC=128, exceeded five minutes on
# the baseline laptop; 64 keeps the same path practical while retaining a
# meaningful block-size comparison. The actual size is in every result JSON.
const COND_NC = 64
const CASE_FILTER = Regex(get(ENV, "KPM_BENCH_FILTER", ""))

"""
    square_lattice(Lx, Ly; currents=false, bond_disorder=0.0)

Complex nearest-neighbor hopping on a periodic square lattice.  For current
vertices, this follows the package examples' minimum-image construction:
`Jα[i, j] = H[i, j] * (rᵢ - rⱼ)_α` with boundary-crossing bonds displaced by
one lattice spacing, rather than by the full coordinate jump around the torus.
With `bond_disorder = w > 0` each undirected bond amplitude is drawn uniformly
from `1 ± w/2`, which breaks translation invariance so that `Jx` and `Jy` no
longer commute.
"""
function square_lattice(
    Lx::Int,
    Ly::Int;
    currents::Bool = false,
    bond_disorder::Float64 = 0.0,
)
    NH = Lx * Ly
    site(x, y) = x + 1 + Lx * y
    minimum_image(delta, L) = mod(delta + fld(L, 2), L) - fld(L, 2)
    # tx[s] / ty[s] belong to the bond from site s to its +x / +y neighbor.
    rng = Xoshiro(SEED + 1)
    tx = bond_disorder == 0 ? ones(NH) : 1 .+ bond_disorder .* (rand(rng, NH) .- 0.5)
    ty = bond_disorder == 0 ? ones(NH) : 1 .+ bond_disorder .* (rand(rng, NH) .- 0.5)

    rows = Int[]
    cols = Int[]
    hvals = ComplexF64[]
    jxvals = ComplexF64[]
    jyvals = ComplexF64[]

    # Add each directed nearest-neighbor entry explicitly.  This makes H
    # Hermitian and lets the current use the matching directed displacement.
    for y = 0:(Ly - 1), x = 0:(Lx - 1)
        i = site(x, y)
        xm = mod(x - 1, Lx)
        ym = mod(y - 1, Ly)
        for (xn, yn, t) in ((mod(x + 1, Lx), y, tx[i]), (xm, y, tx[site(xm, y)]),
                            (x, mod(y + 1, Ly), ty[i]), (x, ym, ty[site(x, ym)]))
            j = site(xn, yn)
            dx = minimum_image(x - xn, Lx)
            dy = minimum_image(y - yn, Ly)
            hij = ComplexF64(-t)
            push!(rows, i); push!(cols, j); push!(hvals, hij)
            currents && (push!(jxvals, hij * dx); push!(jyvals, hij * dy))
        end
    end

    H = sparse(rows, cols, hvals, NH, NH)
    currents || return H
    return H, sparse(rows, cols, jxvals, NH, NH), sparse(rows, cols, jyvals, NH, NH)
end

function normalized_square(Lx::Int, Ly::Int; currents::Bool = false)
    lattice = square_lattice(Lx, Ly; currents = currents)
    H = currents ? lattice[1] : lattice
    a, Hn = KPM.normalizeH(H)
    return currents ? (Hn, lattice[2], lattice[3]) : Hn
end

"""
    bdg_square(L; Delta=0.1)

Onsite-pairing `BdGOperator` on a periodic `L × L` square lattice with real
hopping `-1`, together with site coordinates and the minimum-image
displacement closure used for its current vertices.
"""
function bdg_square(L::Int; Delta = 0.1 + 0.0im)
    N = L * L
    h = real.(square_lattice(L, L))
    pos = Float64[[mod(i - 1, L) for i = 1:N] [div(i - 1, L) for i = 1:N]]
    minimum_image(delta) = mod(delta + fld(L, 2), L) - fld(L, 2)
    disp(i, j) = minimum_image.(pos[i, :] .- pos[j, :])
    op = KPM.BdGOperator(h; mu = -0.5, U = 3.0, n = fill(0.5, N), Delta = fill(Delta, N))
    return op, pos, disp
end

measured(estimate) = (
    time = BenchmarkTools.time(estimate) / 1e9,
    memory = BenchmarkTools.memory(estimate),
    allocs = BenchmarkTools.allocs(estimate),
)

"""
    bench!(cases, name, workload, run; setup=nothing, blocking=nothing)

Time `run()` (or `run(setup())`, with a fresh `setup()` before every
one-evaluation sample) and append the minimum time with its memory and
allocation count to `cases`.  A failing case is recorded as `nothing` so the
reference side of `compare.sh` can report it rather than abort the suite.
`blocking()` returns the `(arr_size, right_block)` actually used, if any.
"""
function bench!(cases, name, workload, run; setup = nothing, blocking = nothing)
    occursin(CASE_FILTER, name) || return cases
    measurement = try
        trial = if setup === nothing
            @benchmark $run() samples = BENCH_SAMPLES evals = 1 seconds = BENCH_SECONDS
        else
            @benchmark $run(state) setup = (state = $setup()) samples = BENCH_SAMPLES evals = 1 seconds = BENCH_SECONDS
        end
        measured(minimum(trial))
    catch err
        @warn "benchmark case $(name) failed; recorded as null" exception = (err, catch_backtrace())
        nothing
    end
    used_blocking = try
        blocking === nothing ? nothing : blocking()
    catch err
        @warn "blocking for $(name) unavailable" exception = err
        nothing
    end
    push!(cases, (name = name, workload = workload, measurement = measurement,
                  blocking = used_blocking))
    return cases
end

json_escape(s::AbstractString) = replace(s, "\\" => "\\\\", '"' => "\\\"")

function json_measurement(m)
    m === nothing && return "null"
    isfinite(m.time) || return "null"
    return @sprintf("{\"time\": %.9g, \"memory\": %d, \"allocs\": %d}", m.time, m.memory, m.allocs)
end

function git_revision()
    try
        return readchomp(`git -C $PACKAGE_DIR rev-parse --short HEAD`)
    catch
        return "unknown"
    end
end

# compare.sh parses the "cases" block line by line: keep one case per line.
function write_results(path, label, revision, cases)
    mkpath(dirname(path))
    function print_block(io, key, entries)
        println(io, "  \"$(key)\": {")
        for (i, (name, value)) in enumerate(entries)
            suffix = i == length(entries) ? "" : ","
            println(io, "    \"$(name)\": $(value)$(suffix)")
        end
    end
    open(path, "w") do io
        println(io, "{")
        println(io, "  \"label\": \"$(json_escape(label))\",")
        println(io, "  \"julia_version\": \"$(VERSION)\",")
        println(io, "  \"nthreads\": $(Threads.nthreads()),")
        println(io, "  \"blas_threads\": $(BLAS.get_num_threads()),")
        println(io, "  \"git_rev\": \"$(json_escape(revision))\",")
        print_block(io, "cases", [c.name => json_measurement(c.measurement) for c in cases])
        println(io, "  },")
        print_block(io, "workloads", [c.name => "\"$(json_escape(c.workload))\"" for c in cases])
        println(io, "  },")
        blocked = filter(c -> c.blocking !== nothing, cases)
        print_block(io, "blocking", [
            c.name => "{\"arr_size\": $(c.blocking.arr_size), \"right_block\": $(c.blocking.right_block)}"
            for c in blocked
        ])
        println(io, "  }")
        println(io, "}")
    end
end

function main()
    revision = git_revision()
    label = isempty(ARGS) ? revision : ARGS[1]
    cases = NamedTuple[]

    # One rescaled 256 × 256 lattice serves every NH=65536 case.  Probes are
    # made before timing and are never regenerated by the measured function.
    H256, Jx256, _ = square_lattice(256, 256; currents = true)
    a256, Hn256 = KPM.normalizeH(H256)
    psi1 = KPM.random_phase_vectors(Xoshiro(SEED), 1 << 16, 8)
    bench!(cases, "kpm_1d_dos_NH65536_NC1024_NR8",
           "NH=65536 (256x256 periodic square), NC=1024, NR=8",
           () -> KPM.kpm_1d(Hn256, Int64(1024), Int64(8), Int64(1 << 16); psi_in = psi1))

    H2 = normalized_square(512, 512)
    psi2 = KPM.random_phase_vectors(Xoshiro(SEED), 1 << 18, 4)
    bench!(cases, "kpm_1d_dos_NH262144_NC512_NR4",
           "NH=262144 (512x512 periodic square), NC=512, NR=4",
           () -> KPM.kpm_1d(H2, Int64(512), Int64(4), Int64(1 << 18); psi_in = psi2))

    # Bra ≠ ket: distinct probe blocks take the full-recurrence l/r method of
    # kpm_1d!, not the moment-doubling one.
    rh3 = KPM.RescaledHamiltonian(Hn256, a256, 0.0)
    psi_l3 = KPM.random_phase_vectors(Xoshiro(SEED), 1 << 16, 4)
    psi_r3 = KPM.random_phase_vectors(Xoshiro(SEED + 2), 1 << 16, 4)
    bench!(cases, "green_moments_lr_NH65536_NC512_NR4",
           "NH=65536 (256x256 periodic square), NC=512, NR=4, distinct bra/ket probes",
           () -> KPM.green_moments(rh3, psi_l3, psi_r3; NC = 512))

    psij = KPM.random_phase_vectors(Xoshiro(SEED), 1 << 16, 4)
    bench!(cases, "kpm_1d_current_NH65536_NC512_NR4",
           "NH=65536 (256x256 periodic square), NC=512, NR=4, Jx vertex",
           () -> KPM.kpm_1d_current(Hn256, Jx256, Int64(512), Int64(4), Int64(1 << 16); psi_in = psij))

    Hc, Jx, Jy = normalized_square(128, 128; currents = true)
    psic = KPM.random_phase_vectors(Xoshiro(SEED), 1 << 14, 4)
    for (suffix, kwargs) in (("default", NamedTuple()), ("arr_size3", (arr_size = 3,)), ("arr_size64", (arr_size = 64,)))
        bench!(cases, "kpm_2d_cond_NH16384_NC$(COND_NC)_NR4_$(suffix)",
               "NH=16384 (128x128 periodic square), NC=$(COND_NC) (shrunk from 256), NR=4, $(suffix)",
               () -> KPM.kpm_2d(Hc, Jx, Jy, Int64(COND_NC), Int64(4), Int64(1 << 14); psi_in = psic, kwargs...);
               blocking = () -> KPM.kpm_2d_blocking(1 << 14, 4, COND_NC; kwargs...))
    end

    # Bond disorder makes the three vertices mutually non-commuting.
    H3d, Jx3d, Jy3d = square_lattice(64, 64; currents = true, bond_disorder = 0.5)
    Hn3d = last(KPM.normalizeH(H3d))
    Jd3d = Jx3d - Jy3d
    psi3d = KPM.random_phase_vectors(Xoshiro(SEED), 1 << 12, 4)
    for NC in (16, 32), (suffix, kwargs) in (("default", NamedTuple()), ("arr_size$(NC)", (arr_size = NC,)))
        # kpm_3d does not consult kpm_2d_blocking; the default mirrors its
        # keyword defaults (arr_size = 3, right_block = min(NC, 16)) and must
        # change with them.
        used = (arr_size = get(kwargs, :arr_size, 3), right_block = min(NC, 16))
        bench!(cases, "kpm_3d_NH4096_NC$(NC)_NR4_$(suffix)",
               "NH=4096 (64x64 periodic square, bond disorder 0.5), NC=$(NC), NR=4, vertices (Jx, Jy, Jx-Jy), $(suffix)",
               () -> KPM.kpm_3d(Hn3d, Jx3d, Jy3d, Jd3d, Int64(NC), Int64(4), Int64(1 << 12); psi_in = psi3d, kwargs...);
               blocking = () -> used)
    end

    psi6 = KPM.random_phase_vectors(Xoshiro(SEED), 1 << 16, 4)
    bench!(cases, "dc_long_NH65536_NC256_512_NR4",
           "NH=65536 (256x256 periodic square), NC_all=[256, 512], NR=4, Ef=0.1",
           () -> KPM.dc_long(Hn256, Jx256, a256, [256, 512], Int64(4), Int64(1 << 16); Ef = 0.1, psi_in = psi6))

    op8, _, _ = bdg_square(32)
    rh8 = KPM.rescale(op8)
    bench!(cases, "bdg_site_moments_N1024_NC128_sites1024",
           "N=1024 (32x32 periodic square onsite BdG, matrix-free), NC=128, all sites, batch_size=64",
           () -> KPM.bdg_site_moments(rh8.H, op8.N, 1:op8.N, 128))

    # tol = 0 is unreachable, so each sample runs exactly four iterations; the
    # setup rebuilds the operator so no sample continues another's trajectory.
    bench!(cases, "bdg_solve_onsite_N256_NC256_iter4",
           "N=256 (16x16 periodic square onsite BdG), NC=256, beta=10, mix=0.3, maxiter=4, fresh fields per sample",
           op -> KPM.bdg_solve!(op; beta = 10.0, NC = 256, mix = 0.3, tol_delta = 0.0, tol_n = 0.0, maxiter = 4);
           setup = () -> first(bdg_square(16)))

    op9, pos9, disp9 = bdg_square(24; Delta = 0.45 + 0.2im)
    psi9 = KPM.random_phase_vectors(Xoshiro(SEED), 2 * op9.N, 4)
    bench!(cases, "superfluid_stiffness_N576_NC256_NR4",
           "N=576 (24x24 periodic square onsite BdG, NH=1152), NC=256, NR=4, q=(0, 2pi/24), beta=10, eta=0.3",
           () -> KPM.superfluid_stiffness(op9, pos9, [0.0, 2pi / 24]; beta = 10.0, eta = 0.3, NC = 256,
                                          psi_in = psi9, volume = Float64(op9.N), disp = disp9);
           blocking = () -> KPM.kpm_2d_blocking(2 * op9.N, 4, 256))

    Va = KPM.random_phase_vectors(Xoshiro(SEED), 1 << 16, 8)
    # `fermi_coefficients` is already Jackson-damped and includes the complete
    # Chebyshev-series weights expected verbatim by chebyshev_action!.
    fermi_steps(NC) = hcat(
        KPM.fermi_coefficients(1.0, 0.0, 0.0; beta = Inf, NC = NC),
        KPM.fermi_coefficients(1.0, 0.0, 0.25; beta = Inf, NC = NC),
    )
    C = fermi_steps(1024)
    out = zeros(ComplexF64, 1 << 16, 8, 2)
    bench!(cases, "chebyshev_action_NH65536_NC1024_NR8_K2",
           "NH=65536 (256x256 periodic square), NC=1024, NR=8, K=2",
           () -> KPM.chebyshev_action!(out, Hn256, Va, C; check_every = 0))

    # Caller-supplied slots remove the fixed workspace allocation, so the
    # allocation difference between the two orders is the per-step part.
    slots = (zeros(ComplexF64, 1 << 16, 8), zeros(ComplexF64, 1 << 16, 8))
    for NC in (512, 1024)
        Cs = fermi_steps(NC)
        bench!(cases, "chebyshev_action_slots_NH65536_NC$(NC)_NR8_K2",
               "NH=65536 (256x256 periodic square), NC=$(NC), NR=8, K=2, caller-supplied slots",
               () -> KPM.chebyshev_action!(out, Hn256, Va, Cs; slots = slots, check_every = 0))
    end

    Hi = normalized_square(512, 512)
    Vpp = KPM.random_phase_vectors(Xoshiro(SEED), 1 << 18, 8)
    Vp = copy(Vpp)
    # This intentionally measures only one raw recurrence update; the
    # preallocated workspaces are mutated between samples.
    bench!(cases, "chebyshev_iter_single_NH262144_NR8",
           "NH=262144 (512x512 periodic square), NR=8, one raw recurrence step",
           () -> KPM.chebyshev_iter_single(Hi, Vpp, Vp))

    println("Julia $(VERSION), threads $(Threads.nthreads()), BLAS threads $(BLAS.get_num_threads())")
    println("| case | seconds | memory (bytes) | allocs |")
    println("| --- | ---: | ---: | ---: |")
    for c in cases
        m = c.measurement
        m === nothing ? println("| $(c.name) | n/a | n/a | n/a |") :
        @printf("| %s | %.6f | %d | %d |\n", c.name, m.time, m.memory, m.allocs)
    end
    println("Peak RSS: $(Sys.maxrss()) bytes")

    result_path = joinpath(BENCHMARK_DIR, "results", "$(label).json")
    write_results(result_path, label, revision, cases)
    println("Wrote $(result_path)")
end

main()
