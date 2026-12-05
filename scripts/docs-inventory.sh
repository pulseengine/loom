#!/usr/bin/env bash
# Write docs-inventory.json (schema docs-inventory.v1) for a release.
#
# Usage: scripts/docs-inventory.sh <version> <output-file>
#
# Lists every page under docs/<diataxis-type>/ that quotes a checked snippet
# (a `<!-- snippet:<id> ... -->` marker, see scripts/check-snippets.sh). The page
# id is its path below docs/ without .md; the Diátaxis type is its first
# directory; anchors are its `## ` headings as GitHub renders them; sha256 is
# over the page file at the commit being released. Every snippet is `tested`:
# scripts/check-snippets.sh runs it in CI on every push to main.
set -euo pipefail

VERSION="${1:?usage: scripts/docs-inventory.sh <version> <output-file>}"
OUT="${2:?usage: scripts/docs-inventory.sh <version> <output-file>}"
VERSION="${VERSION#v}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
command -v jq >/dev/null || { echo "FAIL: jq not on PATH" >&2; exit 1; }

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
slug() { tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9 _-]//g; s/ /-/g'; }

pages='[]'
while IFS= read -r page; do
  rel="${page#"$ROOT"/}"
  id="${rel#docs/}"; id="${id%.md}"
  type="${id%%/*}"
  case "$type" in
    tutorials) diataxis=tutorial ;;
    how-to) diataxis=how-to ;;
    reference) diataxis=reference ;;
    explanation) diataxis=explanation ;;
    *) echo "FAIL $rel: a page quoting a snippet must live under docs/{tutorials,how-to,reference,explanation}/" >&2; exit 1 ;;
  esac
  title="$(grep -m1 '^# ' "$page" | sed 's/^# //')"
  [ -n "$title" ] || { echo "FAIL $rel: no '# ' title" >&2; exit 1; }
  anchors="$(grep '^## ' "$page" | sed 's/^## //' | slug | jq -R . | jq -s .)"
  snippets="$(grep -E '^<!-- snippet:[^ ]+ (command|output) -->$' "$page" \
    | sed -E 's/^<!-- snippet:([^ ]+) .*/\1/' | sort -u \
    | jq -R '{id: ., evidence: "tested"}' | jq -s .)"
  pages="$(jq --arg id "$id" --arg title "$title" --arg d "$diataxis" --arg path "$rel" \
    --arg sha "$(sha256 "$page")" --argjson anchors "$anchors" --argjson snippets "$snippets" \
    '. + [{id: $id, title: $title, diataxis: $d, path: $path, anchors: $anchors, sha256: $sha, snippets: $snippets}]' \
    <<<"$pages")"
done < <(grep -rlE '^<!-- snippet:[^ ]+ (command|output) -->$' "$ROOT/docs" --include='*.md' | sort)

n="$(jq length <<<"$pages")"
[ "$n" -gt 0 ] || { echo "FAIL: no page quotes a snippet" >&2; exit 1; }
jq -n --arg v "$VERSION" --argjson pages "$pages" \
  '{schema: "docs-inventory.v1", repo: "loom", version: $v, pages: $pages}' >"$OUT"
echo "docs-inventory.json: $n page(s) -> $OUT"
