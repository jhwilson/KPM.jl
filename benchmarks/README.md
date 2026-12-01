# KPM compute-core benchmarks

Run the current working tree with a stable eight-thread setting:

```bash
julia -t 8 --project=benchmarks benchmarks/core_bench.jl work
```

`core_bench.jl` develops the adjacent package path before loading KPM. This is
intentional: Julia 1.10 does not support the `[sources]` project-table needed
to express the local path declaratively. Results are printed as Markdown and
saved to `benchmarks/results/<label>.json`; omit the label to use the current
short git revision. Set `KPM_BENCH_FILTER` to a regular expression to run
only the matching cases; the fixtures of the other cases are not built.
Case names must not contain spaces (`compare.sh` splits on them).

Compare the working tree with a reference revision (default: `main`):

```bash
benchmarks/compare.sh main              # reference first, then work
benchmarks/compare.sh main work-first   # reversed order
```

The order can also be set with `KPM_BENCH_ORDER=work-first`. On a noisy
machine the run order can bias a pair, so run both orders before trusting a
time ratio; comparing a revision with itself gives the noise floor.

The comparison script creates a detached temporary worktree, seeds it with
the current harness (so it can compare revisions that predate `benchmarks/`),
benchmarks it and the current tree with `julia -t 8` in the chosen order, and
copies the reference result to `benchmarks/results/ref-<rev>.json`. It then
prints one Markdown row per case in the union of the two result files; the
temporary worktree is removed when the script exits, whether or not it
succeeded.

| column | meaning |
| --- | --- |
| ref / work time (s) | BenchmarkTools minimum time over the samples |
| ref/work | time ratio; above 1 means the working tree is faster |
| ref / work memory (B) | BenchmarkTools minimum bytes allocated over the samples |
| ref / work allocs | BenchmarkTools minimum allocation count over the samples |

The three minima are taken independently, so they need not come from the
same invocation. Allocation counts have been identical across repeated runs
of the same revision; bytes have differed by about 1 MB between runs in a few
cases, so treat small byte changes with care. Time ratios are noisy. The
script exits nonzero, naming the case and side, if a case is missing from
either file or recorded as `null` (a case whose preparation or timing threw,
for example on a reference that predates a function it calls). It also exits
nonzero if either result file cannot be read, has no `cases` block, or if
neither has any case. It parses only the line layout that `core_bench.jl`
writes, not arbitrary JSON.

Probe vectors come from fixed `Xoshiro` seeds. Most cases time a prepared
primitive: the Hamiltonian, current vertices, rescaling and probes are built
before timing. Two cases are end-to-end driver calls whose internal setup is
part of the measurement: `bdg_solve_onsite_*` (a radius estimate and
rescaling every iteration) and `superfluid_stiffness_*` (normal-state
operator, current vertices, rescaling and stability probes). Each result JSON
also records the Julia version,
`Threads.nthreads()`, `BLAS.get_num_threads()`, and for the `kpm_2d`,
`kpm_3d` and `superfluid_stiffness` cases the `arr_size` and `right_block`
used (omitted for a case recorded as `null`).

| Case | What it measures |
| --- | --- |
| `kpm_1d_dos_NH65536_NC1024_NR8` | DOS moments on a 256x256 periodic square lattice (moment-doubling path). |
| `kpm_1d_dos_NH262144_NC512_NR4` | Larger DOS-moment workload on a 512x512 lattice. |
| `green_moments_lr_NH65536_NC512_NR4` | `green_moments` with distinct bra and ket probe blocks: the full-recurrence `kpm_1d!` method for independent `psi_in_l`/`psi_in_r`, not the doubling one. |
| `kpm_1d_current_NH65536_NC512_NR4` | `kpm_1d_current` moments `⟨ψ|Jx T_n|ψ⟩` with supplied probes. |
| `kpm_2d_cond_NH16384_NC64_NR4_*` | Conductivity moments on a 128x128 lattice, using minimum-image bond currents `Jα[i,j] = H[i,j](rᵢ-rⱼ)α`; runs package-default blocking, `arr_size=3`, and `arr_size=64`. This is shrunk from the requested `NC=256` via `NC=128` because both full sampled configurations exceeded five minutes on the baseline laptop. |
| `kpm_3d_NH4096_NC{16,32}_NR4_{default,arr_sizeNC}` | Three-vertex moments on a 64x64 lattice with random bond amplitudes, so the vertices `Jx`, `Jy`, `Jx-Jy` do not commute; `kpm_3d`'s default blocking and the left block widened to `NC`. |
| `dc_long_NH65536_NC256_512_NR4` | `dc_long` at two truncation orders from one recurrence, `Ef = 0.1`. |
| `bdg_site_moments_N1024_NC128_sites1024` | Local density and onsite anomalous moments for every site of a 32x32 onsite BdG problem (matrix-free operator, batches of 64 seeds). |
| `bdg_solve_onsite_N256_NC256_iter4` | End-to-end: exactly four SCF iterations of `bdg_solve!` on a 16x16 onsite BdG problem (unreachable tolerance, iteration count checked once before timing); every sample starts from freshly built, identical fields. |
| `superfluid_stiffness_N576_NC256_NR4` | End-to-end `superfluid_stiffness` call on a 24x24 onsite BdG problem: normal-state operator and current vertices, rescaling, stability probes, two `kpm_2d` runs and the two-energy reconstruction. |
| `chebyshev_action_NH65536_NC1024_NR8_K2` | Two Jackson-damped Fermi-step polynomial actions sharing one recurrence, workspaces allocated by the call. |
| `chebyshev_action_slots_NH65536_NC{512,1024}_NR8_K2` | The same action with caller-supplied recurrence slots at two orders. The difference between them is the growth of whole-call allocations with `NC`: the coefficient table and per-coefficient views built before the recurrence as well as the per-step work. |
| `chebyshev_iter_single_NH262144_NR8` | One raw, preallocated Chebyshev recurrence step. |
| `kubo_bastin_cond_NC512_Ef64` | Kubo–Bastin reconstruction at 64 Fermi energies from a synthetic `NC=512` moment table, one raw-moment call per energy. |
| `kubo_bastin_response_NC512_Ef64` | The same sweep through one `kubo_bastin_response` build; `null` on revisions without it. |

Each reported time is BenchmarkTools' minimum of at most three one-evaluation
samples. Each case has a 60-second sampling budget, checked between samples,
so a slow case can run past it; the warm-up evaluation is outside the budget. Values are machine-specific:
use a consistent laptop setup to detect local regressions, and run the same
suite on the cluster for a pull-request performance table. If a case exceeds
five minutes on the target machine, halve `NC` or `NH` and update both this
table and the workload metadata stored in its JSON result. The present
baseline made this adjustment only for the 2D cases: `NC=256` to `NC=64` (two
successive halvings); every other workload retains its requested size.
