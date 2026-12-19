#!/usr/bin/env bash
# Decide whether a pull request changes only documentation, for the `changes`
# job in .github/workflows/ci.yml. Appends code=true or code=false to
# $GITHUB_OUTPUT. Run from the root of the checked-out repository.
#
# Environment: EVENT_NAME, BASE_SHA, GITHUB_OUTPUT.
# Test: scripts/test_changed_areas.sh
set -uo pipefail

run_all() { echo "code=true" >> "$GITHUB_OUTPUT"; echo "→ $1; running the full suite"; exit 0; }

[ "$EVENT_NAME" = "pull_request" ] || run_all "event $EVENT_NAME"
[ -n "$BASE_SHA" ] || run_all "no base sha"
# --no-renames lists both the old and the new path of a moved file. -z gives the
# names unquoted. A name can hold any byte but NUL, so one is printed only
# through quoted and after a label.
list=$(mktemp "${TMPDIR:-/tmp}/changed-list.XXXXXX") || run_all "mktemp failed"
trap 'rm -f "$list"' EXIT
git diff --no-renames --name-only -z "$BASE_SHA"...HEAD > "$list" || run_all "git diff failed against $BASE_SHA"
[ -s "$list" ] || run_all "git diff returned no paths"
# %q leaves "##[" as it is in a name with a control character.
quoted() { local q; printf -v q '%q' "$1"; printf '%s' "${q//##[/##\\[}"; }
while IFS= read -r -d '' f; do echo "changed: $(quoted "$f")"; done < "$list"
while IFS= read -r -d '' f; do
  case "$f" in
    *.md|LICENSE|LICENSE-*) ;;
    *) run_all "non-docs file $(quoted "$f")" ;;
  esac
  if git grep -qF -e "${f##*/}" -- '*.rs'; then
    run_all "$(quoted "$f") is referenced from Rust source"
  fi
  # loom#567: a page quoting a checked snippet is tested by the build.
  if [ -f "$f" ] && grep -qE -e '^<!-- snippet:' -- "$f"; then
    run_all "$(quoted "$f") quotes a checked snippet"
  fi
done < "$list"
echo "code=false" >> "$GITHUB_OUTPUT"
echo "→ docs-only change; skipping the compile/test suite"
