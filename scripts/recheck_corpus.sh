#!/usr/bin/env bash
# Re-check every translation-validation obligation in ordeal's fragment with
# both engines over the repository's wasm/wat corpus (D-20261217-loom-recheck).
#
# Fails when:
#   - a corpus file that parses fails to optimize, which includes any
#     obligation Z3 and ordeal decide differently (`loom optimize` exits
#     non-zero on a disagreement under LOOM_VERIFY_BACKEND=both);
#   - no obligation reached a solver (the run measured nothing);
#   - the share of obligations both engines decided is below MIN_SHARE.
#
# Usage: scripts/recheck_corpus.sh <path-to-loom> [MIN_SHARE, default 0.20]
set -euo pipefail

loom=${1:?usage: recheck_corpus.sh <path-to-loom> [min-share]}
min_share=${2:-0.20}
out=$(mktemp -d "${TMPDIR:-/tmp}/recheck.XXXXXX")
trap 'rm -rf "$out"' EXIT

# Fixtures loom does not parse under either engine; they have no obligations.
skip='^(tests/fixtures/control_flow/branches\.wat|tests/fixtures/spec-features/(exception_handling|multi_memory|ref_types|simd_v128|tail_calls)_minimal\.wat)$'

n=0
while IFS= read -r f; do
  n=$((n + 1))
  if ! LOOM_VERIFY_BACKEND=both "$loom" optimize "$f" -o "$out/out.wasm" \
      --stats-json "$out/stats-$n.json" > "$out/log-$n" 2>&1; then
    echo "::error::loom optimize failed on $f under LOOM_VERIFY_BACKEND=both"
    tail -20 "$out/log-$n"
    exit 1
  fi
done < <(git ls-files '*.wat' '*.wasm' | grep -v '^fuzz/' | grep -Ev "$skip")

[ "$n" -gt 0 ] || { echo "::error::empty corpus"; exit 1; }

summary=$(jq -s '
  def merge(f): map(f) | reduce .[] as $m ({}; reduce ($m | to_entries[]) as $e (.; .[$e.key] += $e.value));
  { files: length,
    total: (map(.obligations.total) | add),
    both_agreed: (map(.obligations.both_agreed) | add),
    both_one_undecided: (map(.obligations.both_one_undecided) | add),
    both_disagreed: (map(.obligations.both_disagreed) | add),
    z3_only_deferred_by_reason: merge(.obligations.z3_only_deferred_by_reason),
    z3_only_outside_seam_by_site: merge(.obligations.z3_only_outside_seam_by_site) }
  | .rechecked_share = (if .total == 0 then 0 else .both_agreed / .total end)
' "$out"/stats-*.json)
echo "$summary"

jq -e '.total > 0' <<< "$summary" > /dev/null \
  || { echo "::error::no obligation reached a solver"; exit 1; }
jq -e '.both_disagreed == 0' <<< "$summary" > /dev/null \
  || { echo "::error::solver disagreement"; exit 1; }
jq -e --argjson min "$min_share" '.rechecked_share >= $min' <<< "$summary" > /dev/null \
  || { echo "::error::re-checked share below $min_share"; exit 1; }
