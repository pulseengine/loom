# What ordeal-only decisions cost (TEST-O3-ORDEAL-BASELINE-GATE)

Measured 2026-12-12 on main `9924f48` (`loom 1.7.0`), release build with the default `verification` feature, ordeal 0.38.1. Each input was optimized once with `LOOM_VERIFY_BACKEND=z3` and once with `LOOM_VERIFY_BACKEND=ordeal`, recording `--stats-json` and the `LOOM_VERBOSE_REVERTS` defer reasons.

**Inputs:** every `*.wat` and `*.wasm` in the repository outside `target*` and `fuzz/` (58 files).
- 52 optimized.
- 6 fail to parse under both engines: `tests/fixtures/control_flow/branches.wat` and five `tests/fixtures/spec-features/*_minimal.wat`.
- 2 of the 52 are left unchanged as modules (#196).

**What decides the cost.** In `ordeal` mode, an attempt is counted as proven by `z3` or `mixed` when Z3 decided at least part of it. Those are the attempts the switch in REQ-19 would turn into reverts.

## Result

| | `z3` | `ordeal` |
|---|---|---|
| attempts proven | 9669 | 9669 |
| reverted | 275 | 275 |
| proven, function unchanged | 9019 | 9019 |
| proven without a solver call | 505 | 505 |
| proven by ordeal | 0 | 142 |
| proven by Z3 | 145 | 3 |
| wall time, 58 runs | 19.6 s | 13.7 s |

The switch would cost **3 of 9669 proven attempts**. All 3 are `narrow_division`: 1 in `tests/fixtures/bench_math.wat` and 2 in `tests/fixtures/test_phase8_division.wat`. They depend on the per-constant lemma `narrow_division_lemma_holds` in `loom-core/src/verify.rs`, which asks Z3 directly rather than going through the solver seam. Moving that lemma to ordeal removes the cost.

## Defer reasons in `ordeal` mode

| reason | obligations |
|---|---|
| operand is not a bitvector (array-sorted whole-memory comparisons) | 200 |
| term exceeds node budget (4096) | 22 |
| array term that is neither a named memory nor a store | 4 |
| floored modulo, or a Z3-internal partial-op node | 1 |

All of these fall in attempts that end reverted under both engines: every proven attempt in `ordeal` mode is accounted for above. So today they cost no optimization. They are where Z3, not ordeal, decides the "no", which REQ-19 moves to ordeal.

## Not covered

- `loom optimize --verify` (the whole-function check after the pipeline) and `loom verify` were not run here.
- The meld-fused modules outside this repository were not included.
