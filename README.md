<div align="center">

# Loom

<sup>WebAssembly optimizer with per-pass translation validation</sup>

&nbsp;

[![CI](https://github.com/pulseengine/loom/actions/workflows/ci.yml/badge.svg)](https://github.com/pulseengine/loom/actions/workflows/ci.yml)
![Rust](https://img.shields.io/badge/Rust-CE422B?style=flat-square&logo=rust&logoColor=white&labelColor=1a1b27)
![WebAssembly](https://img.shields.io/badge/WebAssembly-654FF0?style=flat-square&logo=webassembly&logoColor=white&labelColor=1a1b27)
![Translation validation](https://img.shields.io/badge/Translation_validation-Z3-00C853?style=flat-square&logoColor=white&labelColor=1a1b27)
![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square&labelColor=1a1b27)

&nbsp;

<h6>
  <a href="https://github.com/pulseengine/meld">Meld</a>
  &middot;
  <a href="https://github.com/pulseengine/loom">Loom</a>
  &middot;
  <a href="https://github.com/pulseengine/synth">Synth</a>
  &middot;
  <a href="https://github.com/pulseengine/kiln">Kiln</a>
  &middot;
  <a href="https://github.com/pulseengine/sigil">Sigil</a>
</h6>

</div>

&nbsp;

Meld fuses. Loom weaves. Synth transpiles. Kiln fires. Sigil seals.

WebAssembly optimization pipeline built on Cranelift's ISLE pattern-matching engine. Constant folding, strength reduction, CSE, inlining, dead code elimination. After each pass a Z3 SMT translation validator compares each changed function with its previous version and keeps the change when the two are proven equivalent. The comparison is exact: return values, globals, every linear memory and its size, and traps, including the globals and memory a trap leaves behind. Each loop is paired with the loop in the same place in the other function and proven one iteration at a time; a change that alters a loop's structure (for example hoisting code out of it) cannot be proven this way and is not kept. A function with an instruction outside the model, or over 2,000 instructions (`LOOM_Z3_MAX_INSTRUCTIONS`), is not changed. Changes to the file as a whole, such as removing unused functions and renumbering the calls to the others, are checked for being valid WebAssembly, not proven. In a component, that includes calls that loom redirects or removes. Some transforms are kept without a proof; each reason is listed in `safety/VALIDATOR_TRUST_LEDGER.txt`, and `--stats` counts them by reason. Floating-point arithmetic on non-constant operands is compared as uninterpreted functions, and a NaN result is taken to have one payload per operation and operands. Includes a fused mode purpose-built for Meld output.

## Quick Start

```bash
# Build from source
git clone https://github.com/pulseengine/loom
cd loom
cargo build --release

# Optimize a WebAssembly module
loom optimize input.wasm -o output.wasm

# With statistics
loom optimize input.wasm -o output.wasm --stats

# With Z3 verification
loom optimize input.wasm -o output.wasm --verify

# Keep an output larger than the input (inlining for speed)
loom optimize input.wasm -o output.wasm --allow-growth
```

`loom optimize` writes the input unchanged when the optimized output would be larger, and says so on stdout and in `--stats-json` (`size_gate`). The CLI inliner works within a growth budget: a function with several call sites is copied only while the call overhead saved by moving single-site functions pays for it. `--allow-growth` lifts both limits.

## Architecture

- **loom-core** — Optimization pipeline implementation
- **loom-shared** — Core ISLE definitions and WebAssembly IR (stable API)
- **loom-cli** — Command-line interface
- **loom-testing** — Differential testing framework

Two pipeline surfaces:

- **Library `optimize_module()`** (loom-core) runs the canonical pipeline: Inline → Constant Folding → Advanced Instructions → Simplify Locals → DCE → Code Folding → LICM → Remove Unused Branches → Optimize Added Constants → DCE → Coalesce Locals.
- **CLI `loom optimize --passes`** exposes selectable passes: inline, precompute, constant-folding, cse, advanced, branches, dce, merge-blocks, vacuum, simplify-locals.

See [docs/architecture.md](docs/architecture.md) for the full pipeline design.

## Features

- **Constant folding** — Compile-time evaluation with cross-function propagation via inlining
- **Strength reduction** — Replace expensive ops with cheaper equivalents (`x * 8` becomes `x << 3`)
- **Common subexpression elimination** — Deduplicate redundant computations
- **Function inlining** — Inline small functions to expose cross-function optimizations
- **Dead code elimination** — Remove unreachable code and unused locals
- **Loop-invariant code motion** — Hoist invariant expressions out of loops (hoists are not yet provable under the validator, so they are reverted; #523)
- **Component Model support** — wasm32-wasip2 build target
- **Stateful dataflow analysis** — Track locals and memory state across passes
- **Idempotent passes** — Safe to run multiple times without degradation

## Translation Validation

Z3 SMT translation validation is **on by default** (`default = ["verification", "attestation"]` in loom-core / loom-cli Cargo.toml). After each optimization pass the validator asks for an input on which the original and the optimized function differ, and keeps the change when there is none; otherwise the function is reverted to its pre-pass state. Proven means equal results whenever both versions finish; it does not show that the optimized function finishes. The comparison is exact: return values, globals, every linear memory and its size, and traps, including the globals and memory a trap leaves behind. Each loop is paired with the loop in the same place in the other function and proven one iteration at a time; a change that alters a loop's structure (for example hoisting code out of it) cannot be proven this way and is not kept. A function with an instruction outside the model, or over 2,000 instructions (`LOOM_Z3_MAX_INSTRUCTIONS`), is not changed. Changes to the file as a whole, such as removing unused functions and renumbering the calls to the others, are checked for being valid WebAssembly, not proven. In a component, that includes calls that loom redirects or removes. Some transforms are kept without a proof; each reason is listed in `safety/VALIDATOR_TRUST_LEDGER.txt`, and `--stats` counts them by reason. Floating-point arithmetic on non-constant operands is compared as uninterpreted functions, and a NaN result is taken to have one payload per operation and operands. `--stats` reports how many accepted transforms were proven and how many were kept without a proof, with the reason. It also splits the proven attempts by what decided them: `unchanged` (the pass left the function as it was), `no_solver` (both sides encoded to the same term), `z3`, or `ordeal` (certificate re-checked). `--stats-json <file>` writes the same data, with one record per attempt, as JSON.

```bash
# Default build — Z3 verification on
cargo build --release
loom optimize input.wasm -o output.wasm --verify

# Without a solver: loom can prove no change, so each pass takes back its changes to a function.
# Changes to the file as a whole, such as removing unused functions, stay; they are not proven
cargo build --release --no-default-features
```

See [docs/guides/formal-verification.md](docs/guides/formal-verification.md) for details.

> [!NOTE]
> **Cross-cutting verification** &mdash; Rocq mechanized proofs, Kani bounded model checking, Z3 SMT verification, and Verus Rust verification are used across the PulseEngine toolchain. Sigil attestation chains bind it all together.

## Documentation

- [Usage Guide](docs/guides/usage.md) — Complete CLI reference and best practices
- [Quick Reference](docs/guides/quick-reference.md) — Cheat sheet for common tasks
- [Architecture](docs/architecture.md) — Deep dive into the optimization pipeline
- [Formal Verification](docs/guides/formal-verification.md) — verification approaches and Z3 SMT internals
- [WASM Build](docs/guides/wasm-build.md) — Building Loom to WebAssembly
- [Fused Component Optimization](docs/design/fused-component-optimization.md) — Meld-Loom pipeline
- [Contributing](CONTRIBUTING.md) — How to contribute

## Building

```bash
cargo build --release                            # Standard build (Z3 on by default)
cargo build --release --no-default-features      # Without a solver: passes keep no change to a function
cargo test                                       # Run tests
cargo bench                                      # Run benchmarks

# WASM build (CI uses these exact steps)
rustup target add wasm32-wasip2
cargo build --release --target wasm32-wasip2 --package loom-cli --no-default-features --features attestation
```

## License

Apache-2.0

---

<div align="center">

<sub>Part of <a href="https://github.com/pulseengine">PulseEngine</a> &mdash; a WebAssembly Component Model engine for safety-critical systems</sub>

</div>
