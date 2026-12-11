#!/usr/bin/env bash
# Build a static loom for TARGET (x86_64- or aarch64-unknown-linux-musl) in an
# Alpine container, check that it is static, and run it on the host and in a
# bare Alpine container (musl, no glibc). DD-18. Needs docker; run from the
# repository root. ALPINE names the pinned image.
set -euo pipefail
: "${TARGET:?set TARGET}" "${ALPINE:?set ALPINE}"
start=$(date +%s)
docker run --rm -e TARGET -v "$PWD:/src" -w /src "$ALPINE" sh -euc '
  # Z3 builds with cmake and needs python3 for its code generation.
  apk add --no-cache build-base cmake python3 rustup
  rustup-init -y --profile minimal --default-toolchain 1.100.0 --target "$TARGET"
  . "$HOME/.cargo/env"
  # Link libstdc++ statically, as the gnu builds do: z3-sys emits the -l
  # flag, and rustc must find libstdc++.a.
  export CXXSTDLIB=static=stdc++
  export RUSTFLAGS="-C target-feature=+crt-static -L native=$(dirname "$(g++ -print-file-name=libstdc++.a)")"
  cargo build --locked --release --target "$TARGET" -p loom-cli
  chown -R "$(stat -c %u:%g /src)" target
'
echo "build time: $(( $(date +%s) - start )) s"
bin="target/$TARGET/release/loom"

scripts/check_static_elf.sh "$bin"
# Negative control: a dynamically linked binary of the runner must be rejected,
# or the check above could be passing vacuously.
if scripts/check_static_elf.sh /bin/ls >/dev/null 2>&1; then
  echo "negative control: /bin/ls was reported static; the check is vacuous" >&2
  exit 1
fi
echo "negative control: /bin/ls correctly rejected"
ls -l "$bin"

"$bin" --version
printf '(module (func (export "f") (result i32) i32.const 2 i32.const 3 i32.add))' > musl-smoke.wat
docker run --rm -v "$PWD/$bin:/loom:ro" -v "$PWD/musl-smoke.wat:/smoke.wat:ro" "$ALPINE" \
  sh -euc '/loom --version; /loom optimize /smoke.wat -o /tmp/smoke.wasm'
rm -f musl-smoke.wat
