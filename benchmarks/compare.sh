#!/usr/bin/env bash
set -euo pipefail

# Usage: benchmarks/compare.sh [REV] [ref-first|work-first]
# The order may also be set with KPM_BENCH_ORDER; the argument wins.
REV="${1:-main}"
ORDER="${2:-${KPM_BENCH_ORDER:-ref-first}}"
case "$ORDER" in
    ref-first|work-first) ;;
    *) echo "order must be ref-first or work-first (got '$ORDER')" >&2; exit 2 ;;
esac

ROOT="$(git rev-parse --show-toplevel)"
TMPROOT="$(mktemp -d "${TMPDIR:-/tmp}/kpm-core-bench.XXXXXX")"
REF_TREE="$TMPROOT/reference"
SAFE_REV="${REV//\//-}"
REF_LABEL="ref-$SAFE_REV"

cleanup() {
    git -C "$ROOT" worktree remove --force "$REF_TREE" 2>/dev/null || true
    rmdir "$TMPROOT" 2>/dev/null || true
}
trap cleanup EXIT

git -C "$ROOT" worktree add --detach "$REF_TREE" "$REV"
# The reference can predate this suite.  Seed only the harness files from the
# working tree; `core_bench.jl` still develops the reference worktree's `..`.
mkdir -p "$REF_TREE/benchmarks"
cp "$ROOT/benchmarks/Project.toml" "$ROOT/benchmarks/core_bench.jl" "$REF_TREE/benchmarks/"

run_reference() { (cd "$REF_TREE" && julia -t 8 --project=benchmarks benchmarks/core_bench.jl "$REF_LABEL"); }
run_work() { (cd "$ROOT" && julia -t 8 --project=benchmarks benchmarks/core_bench.jl work); }
if [[ "$ORDER" == work-first ]]; then
    run_work
    run_reference
else
    run_reference
    run_work
fi

# Keep the reference result after the temporary worktree is removed.
REF_JSON="$ROOT/benchmarks/results/$REF_LABEL.json"
WORK_JSON="$ROOT/benchmarks/results/work.json"
mkdir -p "$ROOT/benchmarks/results"
cp "$REF_TREE/benchmarks/results/$REF_LABEL.json" "$REF_JSON"

# Print "name time memory allocs" for each case; a null case prints "null"
# fields.  This reads only the layout core_bench.jl writes: one case per line
# inside a "cases" block indented by two spaces.  A missing file or block fails.
cases_of() {
    awk '
        function field(s, key,    r) {
            if (match(s, "\"" key "\": *[^,}]+")) {
                r = substr(s, RSTART, RLENGTH)
                sub(/^[^:]*: */, "", r)
                return r
            }
            return "null"
        }
        /^  "cases": \{/ { inside = 1; found = 1; next }
        inside && /^  \}/ { inside = 0; next }
        inside {
            split($0, parts, "\"")
            print parts[2], field($0, "time"), field($0, "memory"), field($0, "allocs")
        }
        END {
            if (!found) {
                print "no \"cases\" block in the layout core_bench.jl writes: " FILENAME > "/dev/stderr"
                exit 1
            }
        }
    ' "$1"
}

header_of() {
    awk -F': ' '
        /"julia_version"|"nthreads"|"blas_threads"|"git_rev"/ {
            key = $1; value = $2
            gsub(/[ ",]/, "", key); gsub(/[ ",]/, "", value)
            printf "%s=%s ", key, value
        }
    ' "$1"
}

if ! REF_CASES="$(cases_of "$REF_JSON")"; then
    echo "FAIL cannot read cases from reference result $REF_JSON" >&2
    exit 1
fi
if ! WORK_CASES="$(cases_of "$WORK_JSON")"; then
    echo "FAIL cannot read cases from work result $WORK_JSON" >&2
    exit 1
fi
if [[ -z "$REF_CASES$WORK_CASES" ]]; then
    echo "FAIL no cases in either result file" >&2
    exit 1
fi

echo "order: $ORDER"
echo "reference ($REV): $(header_of "$REF_JSON")"
echo "work: $(header_of "$WORK_JSON")"
echo
echo "| case | ref time (s) | work time (s) | ref/work | ref memory (B) | work memory (B) | ref allocs | work allocs |"
echo "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"

# Join on the union of case names, in order of first appearance.
STATUS=0
{
    if [[ -n "$REF_CASES" ]]; then printf '%s\n' "$REF_CASES" | sed 's/^/ref /'; fi
    if [[ -n "$WORK_CASES" ]]; then printf '%s\n' "$WORK_CASES" | sed 's/^/work /'; fi
} | awk '
    function finite(x) { return x ~ /^-?[0-9]+(\.[0-9]*)?([eE][-+]?[0-9]+)?$/ }
    function seconds(x) { return finite(x) ? sprintf("%.6g", x) : x }
    {
        side = $1; name = $2
        if (!(name in seen)) { seen[name] = 1; order[++n] = name }
        t[side, name] = $3; m[side, name] = $4; a[side, name] = $5
        present[side, name] = 1
    }
    END {
        for (i = 1; i <= n; i++) {
            name = order[i]
            ok = 1
            for (s = 1; s <= 2; s++) {
                side = (s == 1) ? "ref" : "work"
                if (!((side, name) in present)) {
                    t[side, name] = "missing"; m[side, name] = "missing"; a[side, name] = "missing"
                    problem[++np] = name ": missing on " side
                    ok = 0
                } else if (!finite(t[side, name]) || t[side, name] + 0 <= 0 ||
                           !finite(m[side, name]) || !finite(a[side, name])) {
                    problem[++np] = name ": non-finite or null on " side
                    ok = 0
                }
            }
            ratio = ok ? sprintf("%.3f", t["ref", name] / t["work", name]) : "n/a"
            printf "| %s | %s | %s | %s | %s | %s | %s | %s |\n", name,
                seconds(t["ref", name]), seconds(t["work", name]), ratio,
                m["ref", name], m["work", name], a["ref", name], a["work", name]
        }
        if (np > 0) {
            print "" > "/dev/stderr"
            for (i = 1; i <= np; i++) print "FAIL " problem[i] > "/dev/stderr"
            exit 1
        }
    }
' || STATUS=$?

exit "$STATUS"
