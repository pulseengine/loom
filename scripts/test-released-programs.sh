#!/usr/bin/env bash
# Run the issue examples through the loom programs inside release archives.
#
#   scripts/test-released-programs.sh DIR TARGET...
#
# DIR holds the archives as they are published. Each TARGET, such as
# x86_64-unknown-linux-musl, must have exactly one archive there, and its
# program runs on this machine. Every other archive in DIR is named as not
# tested. Red when an archive is missing, a program fails, or no example ran.
set -euo pipefail
dir=$(cd "${1:?usage: test-released-programs.sh DIR TARGET...}" && pwd)
shift
[ $# -gt 0 ] || { echo "::error::no target named, nothing would be tested"; exit 1; }
sum() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi; }

cd "$(dirname "$0")/.."
work=$(mktemp -d "${TMPDIR:-/tmp}/released.XXXXXX")
tested=()
for target in "$@"; do
  found=$(find "$dir" -type f -name "loom-*-$target.tar.gz")
  [ -n "$found" ] && [ "$(printf '%s\n' "$found" | wc -l)" -eq 1 ] \
    || { echo "::error::expected one archive for $target, found: ${found:-none}"; exit 1; }
  mkdir "$work/$target"
  tar -xzf "$found" -C "$work/$target"
  echo "== $target"
  sum "$found"
  sum "$work/$target/loom"
  "$work/$target/loom" --version
  # The test program itself is built without a solver, so no Z3 is compiled.
  LOOM_UNDER_TEST="$work/$target/loom" LOOM_UNDER_TEST_SOLVER=yes \
    cargo +1.100.0 test --locked -p loom-cli --no-default-features --features attestation \
    --test issue_examples | tee "$work/$target.log"
  for t in small_examples_keep_their_results examples_above_the_size_limit_keep_their_results \
    examples_above_the_size_limit_keep_their_results_with_verify each_pass_alone_keeps_the_results; do
    grep -Fxq "test $t ... ok" "$work/$target.log" \
      || { echo "::error::$t did not run for $target"; exit 1; }
  done
  tested+=("$found")
done
while IFS= read -r other; do
  case " ${tested[*]} " in
    *" $other "*) ;;
    *) echo "::notice::not tested here: ${other##*/}" ;;
  esac
done < <(find "$dir" -type f \( -name '*.tar.gz' -o -name '*.zip' -o -name '*.wasm' \) | sort)
echo "tested: ${#tested[@]} of $# programs"
