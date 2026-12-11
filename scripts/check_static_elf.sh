#!/usr/bin/env bash
# Exit 0 only if the ELF file $1 is statically linked: no program interpreter
# and no NEEDED shared library. Fails closed when readelf cannot read it.
set -euo pipefail
bin="${1:?usage: check_static_elf.sh <elf>}"
command -v readelf >/dev/null || { echo "readelf missing; cannot decide" >&2; exit 2; }
test -f "$bin" || { echo "$bin: not found" >&2; exit 2; }
headers=$(readelf -lW "$bin")
grep -q 'LOAD' <<<"$headers" || { echo "$bin: no LOAD segment in readelf output; probe broken" >&2; exit 2; }
if grep -q 'INTERP' <<<"$headers"; then
  echo "$bin: has a program interpreter (dynamically linked)" >&2
  exit 1
fi
needed=$(readelf -dW "$bin" | grep 'NEEDED' || true)
if [ -n "$needed" ]; then
  echo "$bin: needs shared libraries:" >&2
  echo "$needed" >&2
  exit 1
fi
echo "$bin: static"
