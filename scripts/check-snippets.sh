#!/usr/bin/env bash
# Run every documentation snippet under docs/snippets/ and fail when its
# output differs from the recorded expected output.
#
# Usage: scripts/check-snippets.sh <path-to-loom-binary>
# Needs wasm-tools on PATH.
#
# A snippet is a directory docs/snippets/<id>/ holding:
#   command       the one command line the docs show, starting with `loom `
#   expected.txt  its combined stdout and stderr after the normalisations below
#   c.wat         the input module as text; c.wasm must be its exact encoding
#   c.loom.wat    `wasm-tools print` of the module the command writes
# The snippet runs in an empty directory holding only c.wasm, so the paths in
# the output are the relative ones the docs show.
#
# Normalisations (the only lines allowed to differ between runs):
#   "🔧 LOOM Optimizer v<version>"   the release version
#   "✓ Parsed in <duration>"         wall-clock parse time
#   "✓ Optimized in <n> ms"          wall-clock optimisation time
#
# Every page under docs/ that marks a block with
#   <!-- snippet:<id> command -->  or  <!-- snippet:<id> output -->
# must carry the command or the expected output verbatim in the fenced block
# that follows the marker, so a page cannot drift from the checked snippet.
set -euo pipefail

LOOM="${1:?usage: scripts/check-snippets.sh <path-to-loom-binary>}"
LOOM="$(cd "$(dirname "$LOOM")" && pwd)/$(basename "$LOOM")"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
command -v wasm-tools >/dev/null || { echo "FAIL: wasm-tools not on PATH" >&2; exit 1; }

normalise() {
  sed -E \
    -e 's/^(🔧 LOOM Optimizer v).*/\1<version>/' \
    -e 's/^(✓ Parsed in ).*/\1<duration>/' \
    -e 's/^(✓ Optimized in )[0-9]+ ms$/\1<n> ms/'
}

# Print the fenced block that follows `<!-- snippet:<id> <kind> -->` in a page.
fenced_after() {
  awk -v m="<!-- snippet:$2 $3 -->" '
    $0 == m { found = 1; next }
    found && /^```/ { if (inside) exit; inside = 1; next }
    inside { print }
  ' "$1"
}

WORK="$(mktemp -d "${TMPDIR:-/tmp}/loom-snippets.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
fail=0
count=0

for dir in "$ROOT"/docs/snippets/*/; do
  [ -d "$dir" ] || continue
  dir="${dir%/}"
  id="$(basename "$dir")"
  count=$((count + 1))
  for f in command expected.txt c.wat c.wasm c.loom.wat; do
    [ -f "$dir/$f" ] || { echo "FAIL $id: missing $f" >&2; fail=1; continue 2; }
  done

  wasm-tools parse "$dir/c.wat" -o "$WORK/$id.reencoded.wasm"
  if ! cmp -s "$dir/c.wasm" "$WORK/$id.reencoded.wasm"; then
    echo "FAIL $id: c.wasm is not the encoding of c.wat" >&2; fail=1; continue
  fi

  cmdline="$(cat "$dir/command")"
  case "$cmdline" in
    "loom "*) ;;
    *) echo "FAIL $id: command must start with 'loom '" >&2; fail=1; continue ;;
  esac

  run="$WORK/$id"
  mkdir -p "$run"
  cp "$dir/c.wasm" "$run/"
  # Word-split the recorded command; it holds no quoting or globbing.
  read -r -a argv <<<"$cmdline"
  rc=0
  (cd "$run" && "$LOOM" "${argv[@]:1}") >"$WORK/$id.raw.txt" 2>&1 || rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "FAIL $id: exited $rc" >&2; cat "$WORK/$id.raw.txt" >&2; fail=1; continue
  fi
  normalise <"$WORK/$id.raw.txt" >"$WORK/$id.actual.txt"
  if ! diff -u "$dir/expected.txt" "$WORK/$id.actual.txt"; then
    echo "FAIL $id: output differs from expected.txt" >&2; fail=1; continue
  fi

  written="$(cd "$run" && ls | grep -v -x 'c\.wasm' || true)"
  if [ "$written" != "c.loom.wasm" ]; then
    echo "FAIL $id: expected the command to write c.loom.wasm, found: ${written:-nothing}" >&2
    fail=1; continue
  fi
  wasm-tools validate "$run/c.loom.wasm"
  wasm-tools print "$run/c.loom.wasm" >"$WORK/$id.c.loom.wat"
  if ! diff -u "$dir/c.loom.wat" "$WORK/$id.c.loom.wat"; then
    echo "FAIL $id: optimized module differs from c.loom.wat" >&2; fail=1; continue
  fi

  echo "ok   $id"
done

if [ "$count" -eq 0 ]; then
  echo "FAIL: no snippets found under docs/snippets/" >&2
  exit 1
fi

# Pages that quote a snippet must quote it exactly.
marker_re='^<!-- snippet:[^ ]+ (command|output) -->$'
while IFS= read -r page; do
  while IFS= read -r marker; do
    id="$(sed -E 's/^<!-- snippet:([^ ]+) (command|output) -->$/\1/' <<<"$marker")"
    kind="$(sed -E 's/^<!-- snippet:([^ ]+) (command|output) -->$/\2/' <<<"$marker")"
    rel="${page#"$ROOT"/}"
    dir="$ROOT/docs/snippets/$id"
    [ -d "$dir" ] || { echo "FAIL $rel: unknown snippet $id" >&2; fail=1; continue; }
    if [ "$kind" = command ]; then want="$dir/command"; else want="$dir/expected.txt"; fi
    fenced_after "$page" "$id" "$kind" >"$WORK/quoted.txt"
    if diff -u "$want" "$WORK/quoted.txt"; then
      echo "ok   $rel quotes $id $kind"
    else
      echo "FAIL $rel: the $id $kind block differs from the snippet" >&2; fail=1
    fi
  done < <(grep -E "$marker_re" "$page")
done < <(grep -rlE "$marker_re" "$ROOT/docs" --include='*.md' || true)

[ "$fail" -eq 0 ] || exit 1
echo "all $count snippet(s) match"
