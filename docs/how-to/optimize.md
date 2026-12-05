# Optimize a core module

Run loom on a core WebAssembly module and write the optimized module next to it.

## Run

<!-- snippet:optimize command -->
```sh
loom optimize c.wasm -o c.loom.wasm
```

`c.wasm` is a core module, for example the output of `meld fuse`. loom also
accepts a component or a `.wat` text file.

## Expected output

<!-- snippet:optimize output -->
```text
🔧 LOOM Optimizer v<version>
Input: c.wasm
📦 Parsing WASM binary format...
✓ Parsed in <duration>
⚡ Optimizing...
  Running: directize
  Running: inline
  Running: forward-carrier
  Running: dce-functions
  Running: precompute
  Running: constant-folding
  Running: canonicalize
  Running: egraph
  Running: peephole-synth
  Running: cse
  Running: advanced
  Running: branches
  Running: dce
  Running: merge-blocks
  Running: vacuum
  Running: simplify-locals
  Running: dead-stores
  Running: dead-locals
  Running: vacuum-final
✓ Optimized in <n> ms
🔏 Adding transformation attestation...
✓ Attestation added to custom section
📦 Encoding to WASM binary...
✓ Written to: c.loom.wasm

✅ Optimization complete!
```

`<version>`, `<duration>` and `<n>` stand for the loom version and two timings
that change from run to run. The command exits 0 and writes `c.loom.wasm`.

## Check the output

`wasm-tools validate c.loom.wasm` accepts the output. When the optimized module
would fail validation, loom writes the input module unchanged instead and says
so on stderr.

## How this page is checked

CI runs `scripts/check-snippets.sh` on every pull request and every push to
main. It runs the command above on `docs/snippets/optimize/c.wasm` in an empty
directory and fails when any of these differ:

- the output, after the three placeholders, from `docs/snippets/optimize/expected.txt`;
- the optimized module, printed by `wasm-tools print`, from `docs/snippets/optimize/c.loom.wat`;
- the two blocks on this page from the snippet.
