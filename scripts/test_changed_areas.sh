#!/usr/bin/env bash
# Run changed-areas.sh on one-commit changes in a throwaway repository and
# compare its verdict with the expected one.
#
# Usage: scripts/test_changed_areas.sh [path-to-changed-areas.sh]
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
script=${1:-$here/changed-areas.sh}
script=$(cd "$(dirname "$script")" && pwd)/$(basename "$script")
work=$(mktemp -d "${TMPDIR:-/tmp}/changed-areas.XXXXXX")
trap 'rm -rf "$work"' EXIT

export GIT_AUTHOR_NAME=test GIT_AUTHOR_EMAIL=test@example.invalid
export GIT_COMMITTER_NAME=test GIT_COMMITTER_EMAIL=test@example.invalid
# Rename detection and path quoting are git's defaults; state them so a local
# config cannot hide a missing --no-renames or -z.
export GIT_CONFIG_COUNT=2 GIT_CONFIG_KEY_0=diff.renames GIT_CONFIG_VALUE_0=true
export GIT_CONFIG_KEY_1=core.quotePath GIT_CONFIG_VALUE_1=true

git init -q "$work/repo"
cd "$work/repo"
mkdir src docs
seq 1 60 > src/a.rs
echo 'const PAGES: [&str; 2] = ["used.md", "prüfung.md"];' > src/b.rs
seq 100 160 > docs/used.md
seq 200 260 > docs/free.md
printf '<!-- snippet: x -->\n' > docs/snippet.md

# commit-tree makes the commit without hooks or signing.
commit() { git add -A; git commit-tree "$(git write-tree)" "$@" -m test; }
base=$(commit)
git update-ref HEAD "$base"

cases=0 fail=0
check() { # expected-code description command...
  local want=$1 what=$2 got
  shift 2
  git reset -q --hard "$base"
  "$@"
  git update-ref HEAD "$(commit -p "$base")"
  : > "$work/out"
  EVENT_NAME=${event:-pull_request} BASE_SHA=${base_sha-$base} GITHUB_OUTPUT=$work/out \
    bash "$script" > "$work/log" 2>&1 || true
  got=$(cat "$work/out")
  cases=$((cases + 1))
  # The runner executes a log line that starts with "::" after any spaces, and
  # "##[" anywhere in a line.
  if grep -qE '^[[:space:]]*::|##\[' "$work/log"; then
    echo "FAIL $what: a file name reaches the log as a runner command"; fail=1
  elif [ "$got" = "code=$want" ]; then
    echo "ok   $what: $got"
  else
    echo "FAIL $what: expected code=$want, got '${got}'"; fail=1
    sed -e 's/::/: :/g' -e 's/##\[/## [/g' -e 's/^/     | /' "$work/log"
  fi
}
# shellcheck disable=SC2329 # called through check
edit() { echo more >> "$1"; }

check false "edit a page"                        edit docs/free.md
check false "rename a page"                      git mv docs/free.md docs/free2.md
check true  "edit a source file"                 edit src/a.rs
check true  "delete a source file"               git rm -q src/a.rs
check true  "move a source file into docs"       git mv src/a.rs docs/a.rs
check true  "rename a source file to .md"        git mv src/a.rs docs/a.md
check true  "edit a page Rust source names"      edit docs/used.md
check true  "rename a page Rust source names"    git mv docs/used.md docs/other.md
check true  "edit a page with a checked snippet" edit docs/snippet.md
check false "add a page with an umlaut"         edit docs/übersicht.md
check true  "add a source file with an umlaut"  edit src/größe.rs
check true  "add an umlaut page Rust names"     edit docs/prüfung.md
check false "a page name with a line break"     edit $'docs/line\n::error::planted.md'
check true  "a source name with a line break"   edit $'src/line\n::error::planted.rs'
check false "a page name starting with ::"      edit '::error::planted.md'
check false "a page name with ##["              edit 'docs/##[error]planted.md'
check false "a page name with a line break and ##[" edit $'docs/line\n##[error]planted.md'
check true  "no change"                          true
event=push    check true "an event other than pull_request" edit docs/free.md
base_sha=''   check true "no base sha"                      edit docs/free.md
base_sha=nope check true "a base git cannot resolve"        edit docs/free.md

echo "$cases cases"
exit "$fail"
