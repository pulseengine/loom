# loom and wasm-opt

Both read a WebAssembly file and write a shorter one. After each pass, loom
compares every changed function with the one before and restores it when it
can't prove the change; [the trust ledger](../../safety/VALIDATOR_TRUST_LEDGER.txt)
lists the exceptions. Changes to the file as a whole, such as removing unused
functions, are checked for being valid WebAssembly, not proven. wasm-opt does
not prove its changes, and it makes files smaller than loom does.

## Measured sizes

loom 1.8.0 (`loom optimize <file> --attestation false`) and wasm-opt 116
(`wasm-opt -O3 --all-features`), on four files of this repository.

Code sections, in bytes:

| File | Original | loom | wasm-opt |
|---|---|---|---|
| `tests/corpus/httparse.wasm` | 3,452 | 3,432 (−0.6 %) | 3,399 (−1.5 %) |
| `tests/corpus/json_lite.wasm` | 2,125 | 2,077 (−2.3 %) | 2,017 (−5.1 %) |
| `tests/corpus/state_machine.wasm` | 1,055 | 1,037 (−1.7 %) | 992 (−6.0 %) |
| `loom-core/tests/fixtures/issue254-records-fused.wasm` | 93,555 | 93,029 (−0.6 %) | 73,583 (−21.3 %) |

Whole files, in bytes:

| File | Original | loom | wasm-opt |
|---|---|---|---|
| `httparse.wasm` | 4,766 | 3,952 | 4,487 |
| `json_lite.wasm` | 3,510 | 2,668 | 3,124 |
| `state_machine.wasm` | 1,655 | 1,558 | 1,525 |
| `issue254-records-fused.wasm` | 108,701 | 106,432 | 87,596 |

Whole files shrink more than their code because both tools also leave out
other sections. These are sizes only: no speed was measured, and neither
tool's output was run for this table.

## Which one to use

- For the smallest file, use wasm-opt.
- For proofs of the changes to functions, with the limits above, use loom with
  `--verify`.
- loom reads components. wasm-opt 116 refused
  `loom-core/tests/component_fixtures/calc.component.wasm`.

## Why loom removes less

- A function with more than 2,000 instructions keeps its original body,
  because no proof is attempted above that size (`LOOM_Z3_MAX_INSTRUCTIONS`).
- Some passes skip functions with conditional branches.
