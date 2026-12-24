# Changelog

All notable changes to LOOM will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.8.1] - 2026-12-25

A loom without a solver could write programs that compute wrong results, with
exit code 0. This affects `loom.wasm` and any loom built with
`--no-default-features`. If you used one, optimize again from the original file.

### Fixed

- Without a solver, loom keeps no changed function that it cannot prove, prints a warning on every run, and `--verify` fails. Up to 1.8.0 it kept every change, also those the solver rejects. `loom.wasm` therefore optimizes much less than the native program.
- The build command for `loom.wasm` in the README names the features it needs.

### Added

- The release job runs the examples of #588 to #592 and #594 to #596 through the `loom.wasm` and the Linux programs it is about to publish, and stops when a result is wrong. The same script runs on pull requests that change more than documentation.

## [1.8.0] - 2026-12-23

loom refuses modules with parts it does not support, and `--verify` checks the
file that was written. Optimize after linking or fusing, not before.

### Security

- wasmtime 51.0.2 and cranelift 0.138.2 in `Cargo.lock` and `fuzz/Cargo.lock` fix RUSTSEC-2026-0691, -0692 and -0693. The manifests in `loom-core`, `loom-testing` and `fuzz` require at least 51.0.2.
- `varve.toml` pins covalent 2026.12.7, whose wasmtime is 51.0.2 (2026.11.28 dispatched 51.0.0) and whose meld is 0.77.0. CI's self-optimization job runs wasmtime and wasm-tools from this layer.

### Added

- `loom optimize --proven-safe FILE` writes the access list synth reads with `--proven-safe` (schema `scry/safe-accesses/v1`, #581): each load or store of memory 0 whose address is an `i32.const` literal and whose last byte lies inside the declared minimum memory, keyed by the sha256 of the written file. The list is computed from the written bytes, parsed again. Functions containing `nop` are left out: synth 0.91.0 numbers operators without `nop`, synth after synth#1850 with it, and only nop-free functions get the same numbers under both. On the meld-fused monitors modules it lists 58, 22 and 41 accesses; synth 0.91.0 accepts each list and elides every listed guard.

- `--stats-json` reports an `obligations` block: every translation-validation obligation that reached a solver, split into decided by both engines (agreed, one undecided, disagreed), decided by one engine, Z3-only by ordeal's deferral reason, and Z3-only outside the solver seam. Under `LOOM_VERIFY_BACKEND=both`, `loom optimize` exits non-zero when Z3 and ordeal decide an obligation differently; the function is still reverted. `scripts/recheck_corpus.sh` runs the repository corpus that way in the Verification Gate (TEST-RECHECK-BOTH-CORPUS): 151 of 379 obligations (39.8%) are decided by both, 0 disagree.

### Changed

- loom refuses modules with features it does not support, with an error that names the feature: 64-bit tables, tables with a start value or with typed references, exception tags, memory offsets above 32 bits, and `dylink.0`, `linking` or `reloc.*` sections. The exit code is 1 and no file is written.
- A module with related function types (subtypes) is written unchanged.
- A component inside a component is copied unchanged. A component without a core module of its own is refused. In a component, `linking` and `reloc.*` sections are left out of the optimized modules, with a message.
- A data segment's address is written in full when it is not a plain number.
- `loom optimize --verify` reads the written file back from disk and compares it with the input, including declarations, constant data and global start values. It prints how many of the output's functions were checked, and exits non-zero unless all of them were. With a component as input or `--islands` above 1 it stops with an error and writes nothing. If the output has no functions, it says that there is nothing to compare. With a counterexample it prints how to run again without `directize`, which can cause a false alarm.
- Float additions, subtractions, multiplications and divisions with an identity constant (`x + 0.0`, `x * 1.0`) are kept: the rewrite changed the sign of -0.0 and signaling NaNs (#593). v1.7.0 already reverted it by proof.
- 64-bit `div_u`/`rem_u` with both operands zero-extended from 32 bits are validated through `div_u_narrowing`/`rem_u_narrowing`, proven in Rocq (`proofs/simplify/NarrowDivision.v`, #605), instead of a solver query per divisor.

## [1.7.0] - 2026-12-11

loom v1.0.0 through v1.6.0 keep a changed function body over 2000
instructions (`LOOM_Z3_MAX_INSTRUCTIONS`) without a proof, and such a change
can alter what the function computes: #588, #589, #591 and #593 each show a
function whose results differ after optimization, confirmed under wasmtime on
main before #586. 1.7.0 reverts every such change instead (#577, #586), and
every example in #588 to #596 computes the same results after optimization.
Also new: static musl Linux binaries (#597), `narrow-div` (#585) and memories
with one-byte pages (#584).

### Fixed

- A change to a function body over `LOOM_Z3_MAX_INSTRUCTIONS` (default 2000) instructions is reverted instead of kept without a proof (#577). `--stats` reports it as a revert tagged `instructions-over-threshold`; the kept-without-proof reason "body over the solver size threshold" is removed from the validator and its trust ledger. On the 724-function records fixture this reverts 2 precompute attempts that were previously kept.

### Added

- Static Linux release binaries, `x86_64-unknown-linux-musl` and `aarch64-unknown-linux-musl` (DD-18), published beside the gnu archives and listed in `SHA256SUMS.txt`. They need no glibc, so they run on Alpine. `scripts/build-musl.sh` builds them in an Alpine container, checks that no interpreter or shared library is needed, and runs the binary on the runner and in a bare Alpine container; CI runs it on every PR.
- `narrow-div`: `i64.div_u` and `i64.rem_u` of a zero-extended 32-bit value by a constant in (0, 2^32) become the 32-bit operation, zero-extended. A local counts as zero-extended when every write keeps it below 2^32 (computed as a greatest fixpoint, also used by the verifier inside loops). The validator relates the two forms only after Z3 proves the lemma for that constant. On the three meld-fused monitors modules it narrows 2 of 3 such operations; `--verify` proves every function.
- Memories with one-byte pages (custom-page-sizes proposal, `(pagesize 1)`, written by `meld fuse --memory-page-size 1`) are parsed, optimized and written back with their page size (#457). Until now loom rejected these modules. The exact verifier sizes each memory by its declared page size: the bounds of loads, stores and bulk operations, the `memory.grow` limit, and the page-count range. Before, all three assumed 64 KiB pages, which for one-byte pages would accept rewrites that hold only when the memory size is a multiple of 64 KiB. `loom-core/tests/custom_page_sizes.rs` checks that two such rewrites (a byte load at 65535, a 70,000-page grow) are accepted with 64 KiB pages and rejected with one-byte pages; hardwiring the size helpers to 64 KiB fails it.

## [1.6.0] - 2026-12-09

Shipped-binary changes since 1.5.4. Component optimization in v1.0.4 through
v1.5.4 could change what a component computes; both passes responsible are
removed (#575, #578). `loom optimize --verify` checks every function and fails
unless all are proven or removed by function DCE (#573, #574). `loom optimize`
no longer claims an attestation it never wrote (#576, #579). Translation
validation decides functions with loops exactly (#524). wasmtime 51.0.1 and
serde_json 1.0.157 fix the listed advisories (#571, #572).

### Security

- wasmtime 51.0.1 and cranelift-codegen 0.138.1 in both lockfiles (#571) fix RUSTSEC-2026-0633 to -0644, -0646, -0647 and -0648. serde_json 1.0.157 (#572) fixes RUSTSEC-2026-0649, -0650 and -0659.
- wasmtime 50.0.3 in `Cargo.lock` and `fuzz/Cargo.lock` (the fuzz crate moves from 49.0 to 50.0), the version that fixes RUSTSEC-2026-0587; rustix 1.1.6 fixes RUSTSEC-2026-0486.

### Added
- `docs/how-to/optimize.md` shows `loom optimize c.wasm -o c.loom.wasm` with its output (#567). `scripts/check-snippets.sh` runs that command on `docs/snippets/optimize/c.wasm` in the self-optimization CI job and fails when the output (version and two timings normalised), the optimized module or the page differs from what is recorded; five planted changes (output, module, input, the page's command, the page's output), a loom that prints nothing, and an empty snippet set each fail it. A pull request that edits a page quoting a snippet runs the full suite. Releases attach `docs-inventory.json` (schema `docs-inventory.v1`), listed in `SHA256SUMS.txt`.
- Modules whose element segments reference functions are optimized (#196). Until now `optimize_module`, the CLI and the component optimizer left every such module unchanged. A table module is still left unchanged when one of its types is not a final function type in its own rec group, because the encoder declares functions by signature and would turn a `call_indirect` signature trap into a call. The self-optimization CI job now runs the optimized `loom.wasm`, whose core modules dispatch through function tables, under wasmtime 50.0.3 against the unoptimized `loom.wasm` on every corpus and table fixture, and requires the same exit code and byte-identical output. The reference is not native loom, which is built with Z3 and can accept different transforms. The differential job adds the table fixtures and the 724-function meld-fused table module.
- CI job `loom.wasm fused by meld under kiln` (advisory): meld 0.70.0 fuses the CLI component into a core module, twice, and requires identical bytes. kiln 0.9.1 must then print native loom's `--version`, produce `optimize` output byte-identical to native loom on `tests/corpus/state_machine.wasm`, and exit with each documented code: 0, 1, and 2 from `loom verify`. Each kiln call is capped at 120 s, and a timeout is reported as a hang (kiln#737). kiln 0.9.0 hung on its first call on the x86_64 Linux runner; 0.9.1 carries the fix. `KILN_PARKED` parks the job again if needed. `varve.toml` pins covalent 2026.11.28, which carries the same meld version and kiln 0.9.0.
- Releases ship `loom-<tag>-wasm32-wasip2.wasm`, the wasm32-wasip2 component of the CLI built without Z3 (`--no-default-features --features attestation`). It is listed in `SHA256SUMS.txt`, so the cosign signature covers it, and it carries build provenance. Before upload, the release job checks the component header and runs the component under wasmtime 50.0.3: `--version` must print the tag's version.
- `loom-core/tests/start_function_preserved.rs`: the optimization pipeline rewrites a module with a `(start)` function, and wasmtime confirms the output keeps the start and runs it exactly once. Planted controls (start dropped, start effect doubled) fail the check, and so does an encoder that stops emitting the start section.
- `loom optimize --stats-json <file>` writes the validation outcome of every attempt (one function after one pass) as JSON: counts by outcome, the engine that decided each accepted attempt (`unchanged`, `no_solver`, `z3`, `ordeal`, `mixed`), kept-without-proof reasons, revert keys, and one record per attempt. Attempts are counted when the validator is entered, so an attempt that ends without an outcome, or a revert recorded outside any attempt, shows as an inconsistency instead of disappearing. `--stats` prints the same engine split under "Proven". Reverts a pass decides by its own check (the forward_carrier_locals size guard, the constant-folding trap backstop, the structural-validity nets) are reported separately as pass-check reverts, not as validator rejections, because no validator attempt corresponds to them.
- `safety/VALIDATOR_TRUST_LEDGER.txt` lists every way the translation validator accepts a transform without proving it, every `LOOM_*` variable that changes its verdicts, and reviewed structural trust (the encoder, the parser and binary encoder, floats, NaN payloads, the #196 module skip, #345). Kept-without-proof reasons are a `KeptReason` enum, so the compiler enumerates them; `loom-core/tests/validator_trust_ledger.rs` fails on an escape the ledger lacks, on an entry the code no longer has, on an `env::var` with a computed name, and, on pull requests, on a line removed without a link to the change that removed the escape. The README no longer claims a size reduction or optimization time it has no measurement for, and points to the ledger for transforms kept without a proof.

### Compatibility

- Running a wasm32-wasip2 build of LOOM, or a component LOOM optimized, that was compiled with Rust 1.100.0 or later needs wasmtime 46.0.0 or later. The Rust 1.100 standard library makes every wasip2 component import `wasi:cli/exit@0.2.12` `exit-with-code`; wasmtime 41.0.0 refuses such a component ("instance export `exit-with-code` has the wrong type"). LOOM keeps that import and its `canon lower` wiring intact, and CI runs components on wasmtime 50.0.3.

### Removed

- No x86_64-apple-darwin (Intel macOS) assets from this release on. Intel Mac users: build from source. `release.yml` no longer builds that target.

### Fixed

- Component optimization no longer changes what a component computes (#575). Two passes in the component pipeline produced valid output with different results. One fold assumed a call before an `i32.const 0; i32.eq; if` test returns 0, and kept only the then-branch. `forward_global_shim` erased `global.set g; global.get g` when the module had one writer of `g`, although other functions read `g`. Both passes are removed; the remaining async-chain passes keep their per-function translation-validation gate. `loom-core/tests/component_semantics_preserved.rs` runs both reproducers under wasmtime before and after `optimize_component`; both fail on 1.5.4.
- `loom optimize --verify` checks every function and fails unless all are accounted for (#573). Until now it stopped at the first function the module check could not decide, printed a warning and exited 0, so the remaining functions went unchecked. When function DCE changed the function count, it reported "counterexample found" without checking anything. `verify::check_module` now maps the output back through the index map function DCE reports (`eliminate_dead_functions_kept`): calls, exports, the start function and element segments. Every output function is proven against its original. The summary line counts proven, removed, not verified and refuted functions, and the command exits non-zero unless nothing is unverified or refuted. A build without the `verification` feature fails `--verify`. The ISLE "property" check that followed, which only confirmed that each constant simplifies to itself, is removed. Callees modelled by body are now closed over the original call graph, so a call inlined two levels deep is no longer refuted against the abstraction. On a 196-function meld-fused async module, 1.5.4 reported a counterexample; now 186 functions are proven and 10 are removed as unreferenced. `loom-core/tests/module_check.rs` plants a miscompile after a function the check cannot decide; stopping at the first undecided function fails it, and so does dropping the closure.
- `loom optimize` no longer prints "✓ Attestation added to custom section" (#576). The encoder strips every `wsc.*` custom section, so no attestation was ever written. `--attestation` is still accepted and has no effect until loom writes a reproducible attestation. The `optimize` docs snippet and `docs/how-to/optimize.md` no longer quote the line, and `loom-cli/tests/no_false_attestation.rs` checks that neither the claim nor a `wsc.*` section appears.
- `loom optimize --stats` names the direction of every change: "+17.9% growth", "5.9% reduction" or "no change" on the instruction, binary-size, component and module-size lines, "+N bytes growth" for the optimization effect, and a per-pass delta of after minus before (#554). Growth used to print as a negative reduction ("-13.5% reduction"), so a module that got larger read as if it got smaller.
- `directize` no longer replaces `i32.const N; call_indirect` with a direct call when slot N can hold something else at run time: a table that is imported or exported, a later element segment that puts `ref.null` (or any item other than `ref.func`) in the slot, or an active segment whose offset is not a literal `i32.const` (#196). With table modules optimized, a later `ref.null` segment turned a trapping call into a result; its Z3 check shared the same table model and proved it.
- Function summaries index calls by function-space index (imports first) and classify import calls, float-to-int truncation, loops, call cycles, unknown instructions and state reads conservatively; CSE and the verifier's pure-call encoding require callees that read no state (#526).
- `parse_wasm` validated a module's sections but never ran the validator for
  function bodies, so a body the spec rejects (operators after its final
  `end`) was parsed and optimized, and the output gave the invalid input a
  meaning (#479). Function bodies are now validated and such input is
  refused. Four test fixtures that were not valid WebAssembly are corrected.
- Component optimization counted a core module skipped under #196
  (function-referencing element table) as optimized and printed
  "Successfully optimized N of N core modules" (#530). `ComponentStats` now
  lists skipped and failed modules with their reasons, `modules_optimized`
  counts only modules the pipeline ran on, and the status line names each
  skipped or failed module.

### Changed

- `loom optimize` no longer writes an output larger than its input (#555). When the optimized module or component encodes larger than the input (attestation and facts sections excluded), the input is written unchanged, stdout prints both sizes, and `--stats-json` records them as `size_gate`. `--allow-growth` keeps the larger output. Callers that inline for speed rather than size pass `--allow-growth`.
- Without `--allow-growth`, the CLI core-module path inlines within a growth budget of 0% of the module's instruction count. A callee with several call sites is copied only while single-site inlines, whose body moves and then dies, have saved enough instructions to pay for it. With `--allow-growth` inlining is unbudgeted, as before. On a 4,809,987-byte meld-fused loom.wasm core module the output is 4,805,095 bytes (unbudgeted: 5,571,946); on `issue254-records-fused.wasm`, 108,701 bytes in and 106,498 out (unbudgeted: 134,858). The fused module's largest function keeps 76 declared locals (unbudgeted: 1,112). The component path is not budgeted yet; a component that grows is caught by the size gate.
- Translation validation decides functions with loops with the exact
  executor too. Loops are paired in order with their counterparts and
  proven one iteration at a time: from the same header state, both bodies
  take the same exit (back to the header, out to an enclosing label, off the
  end, a trap) with the same locals, globals and memories. The rest of the
  function uses each proven loop as the same function of its entry state.
  The loop verifier this replaces compared only loop-body locals after one
  iteration: code outside loops, globals, memory and traps were not
  compared, loops it found complex were skipped, and two functions with
  different numbers of loops were accepted. Changes that alter a loop's
  structure, such as loop-invariant code motion, are not provable this way
  and are reverted (#523).

## [1.5.4] - 2026-11-17

Shipped-binary changes since 1.5.3: #518 (fixes for #516 and #517) and #514
(translation validation decides loop-free functions with an exact model).

### Changed

- Translation validation decides every loop-free function with one exact
  model of its control flow and state, for every pass. It compares return
  values, globals, every linear memory and its size, and traps together with
  the globals and memory they leave behind. It models `br_if` and `br_table`
  (including carried values), early `return`, conditional stores, aliasing
  loads and stores, calls (callees whose call count changed are executed by
  body; other calls are functions of their position, arguments, globals and
  memories), `call_indirect` (resolved when the slot is a known constant),
  bulk memory, `memory.size`/`memory.grow`, multiple memories, i64 globals,
  float operations and the remaining integer operations. Before, the main
  encoder approximated branches, did not carry memory into `block`/`if`
  bodies, compared neither memory nor traps, skipped functions that use a
  second memory, and gave the results of unmodelled operations shared names,
  so different operands could compare equal.
- A loop-free function the model does not cover (`data.drop`, shared or
  64-bit memories, multi-value blocks) is no longer changed. Functions with
  loops still go through the loop verifier, which compares less; `--stats`
  lists those acceptances as kept without a proof.
- `--stats` counts an accepted transform as proven only when the exact model
  decided it.
- `LOOM_VERIFY_BACKEND=both`: when one engine returns unknown and the other
  decides, the obligation is reported as unknown instead of failing as a
  solver disagreement. Only proven against disproven is a disagreement.
- The README, the `--verify` output and the docs say what is compared.

### Fixed

- Shift amounts were not reduced modulo the width in the validator's model,
  and every global was modelled as 32 bits.
- `dead-stores` could remove a live store inside a loop when the value is
  read after a branch out of a nested loop (#516). The removed store in the
  reproducer was a loop counter's update, so the optimized function no
  longer terminated. The liveness walk set the live set before a loop from
  the loop's own reads and discarded what branches out of it need; it now
  iterates the loop entry to a fixpoint.
- `simplify-locals` rewrote a read of a local to the source of a copy that
  came after the read, and kept rewriting after the source was written again
  (#517); `f(5)` returned 31 instead of 36. Copies are now tracked in order
  and only from the copy until either local is written.

## [1.5.3] - 2026-11-14

Shipped-binary changes since 1.5.2: #506 (fixes for #503 and #504), #510
(fixes for #508 and #509), #505 and #501 (fused passes removed). #497, #500
and #502 change proofs and CI.

### Fixed

- Inlining a callee with an early `return` (or a branch to its own function
  label) made that exit leave the caller (#508). A saturating add called in a loop
  ended the loop on its first overflow: `scan(100)` returned 2147483647
  instead of 19. The inlined body now gets its own block when it can exit
  early, and `return` branches to it.
- `dead-stores` could remove a live store in one arm of an `if`/`else` and
  keep a dead one in the other: its liveness walk numbered the stores in the
  opposite order to the pass that removes them. A function storing 7 in the
  `else` arm returned 0 (#509).
- A result-less `if` (likewise a void `block`, `loop`, call, `br_if`, `drop`
  or `nop`) followed by a store could be moved after that store (#503). On
  `if (x) { g = 7 }; g = 3`, `f(1)` left `g` at 7 instead of 3, and the
  output validated. `instructions_to_terms` emitted its side-effect list
  before its value stack and kept void statements on the stack; void
  statements now go into the ordered list, and a side effect recorded while
  a value is still pending makes the conversion decline, so the function is
  left unchanged. Reproduced by `constant-folding` and `advanced`.
- A local could be read after it was reassigned (#504): `h(1.5, 1)` returned
  -3.0 instead of 0.0. Two passes did this independently:
  - `forward_carrier_locals` now forwards a defining expression only if it
    reads no global and no local that the function writes;
  - `coalesce_locals` used a local's color as its new index, so color 0
    landed on parameter 0, and it could merge locals of different types.
    Colors now number the slots after the parameters, and locals of
    different types always interfere. Live ranges are also more
    conservative: they span every occurrence, a loop extends them to the
    whole loop, and a local first touched anywhere but a top-level
    `local.set`/`local.tee` gets its own slot.

### Removed

- Scalar adapter inlining (fused Pass 1.1) is no longer run (#169). It was
  only given adapters from `detect_adapters`, which are already pass-throughs,
  so in the pipeline it changed nothing and only counted them. Its other
  branch rewrote a load/call/store adapter into a bare forward, dropping the
  loads and stores, and had no proof. `scalar_adapters_inlined` is always 0.
- Function type deduplication (fused Pass 3) is no longer run (#169). It
  returned 0 whenever the raw type section was present, which the parser
  sets for every module with a type section, so it never changed a parsed
  module; it ran only on modules built in memory through the API. It had no
  proof: its two Rocq statements restated their own hypotheses.
  `FusedOptimizationStats::types_deduplicated` is always 0.

### Verification

- Translation validation now covers side-effect ordering on globals: the
  final value of every global must match, for void functions as well.
- Dead-function elimination (fused Pass 4) is proven against the concrete
  call semantics in `proofs/simplify/FusedSemantics.v`
  (`dead_function_elim_correct`, #500). The statements it replaces in
  `FusedOptimization.v` concluded `x = x` or assumed their conclusion, as did
  `fused_optimization_correct`; all three are removed.
- Function body deduplication (fused Pass 1.2) is proven against the same
  semantics (`body_dedup_correct`): redirecting calls from a defined function
  to one with the same signature, locals and body preserves every function.
- Every Rocq library is re-checked with `rocqchk`, and the trusted
  declarations are ratcheted (#497).

### CI

- A `Verify-Filter:` line in a PR body widens the verification gate's
  default artifact set instead of replacing it (#510).

## [1.5.2] - 2026-11-11

Shipped-binary changes since 1.5.1: #492 and #495 (fixes for #494 and
#496). #489 and #491 change proofs and documentation.

### Fixed

- The fused optimizer no longer collapses same-memory adapters (former
  Pass 0b, #492). An adapter that allocates with `cabi_realloc`, copies the
  caller's bytes with `memory.copy {N, N}` and calls the target with the new
  pointer was rewritten to pass the caller's pointer instead, so the target
  worked on the caller's buffer rather than a private copy. With a target
  that writes 99 into its argument, a caller that wrote 7 read back 99 after
  optimization (7 before); with a target that returns its argument, the
  adapter returned 16 instead of 1024. Both outputs were valid wasm. The pass
  is removed; `same_memory_adapters_collapsed` is always 0.
- Dead-function elimination (`loom optimize`'s `dce-functions` pass) no
  longer leaves `ref.func` items in expression-form element segments with
  their old function indices (#494). After a lower-indexed function was
  removed, `ref.func N` named whichever function inherited N; on the #494
  module, `run(0)` returned 7 instead of 42 with the 1.5.0 and 1.5.1
  binaries, and the output validated. The element section is now rebuilt
  before anything is removed, and the pass removes nothing when a segment
  cannot be rewritten.
- The parser refuses value types its IR does not represent (externref,
  funcref, v128 and other reference types) instead of reading them as `i32`
  (#496). The encoder re-derives each function's type from its parsed
  signature, so a function of type `(externref) -> externref` was emitted as
  `(i32) -> i32`; on the #496 module a `call_indirect` that trapped on the
  type mismatch returned 5 after optimization, and the output validated.
  `loom optimize` now exits with an error on such modules; inside a
  component, the module keeps its original bytes.

### Verification

- Function import deduplication (#489) and memory import deduplication
  (Pass 0a, #491) are proven against the concrete call semantics in
  `proofs/simplify/FusedSemantics.v`. The two
  same-memory-adapter axioms and the five collapse theorems built on them are
  removed from `FusedOptimization.v`; its only remaining axiom is the
  abstract `exec_call`.

## [1.5.1] - 2026-11-10

A patch release whose signature names its own tag. v1.5.0's tag-push release
run failed to build x86_64-apple-darwin (vendored Z3, z3-src 503.2.2, did not
compile with the macos-14 image's clang), and v1.5.0 was rebuilt by a
`workflow_dispatch` run from main after #481. Its binaries are v1.5.0's code,
but `SHA256SUMS.txt` is signed as `release.yml@refs/heads/main`. v1.5.1 is
released by the tag-push run of its own tag, so the signing identity is
`release.yml@refs/tags/v1.5.1`.

The only change to the shipped binary since v1.5.0 is the fix below.

### Fixed

- **Import deduplication could re-point a `ref.func` held in a global
  (#486).** `deduplicate_imports` moves every defined function down by the
  number of imports it removes, but the raw global section is re-emitted
  verbatim. On a module with two identical imports and
  `(global (export "gf") funcref (ref.func $d))`, `gf` named the next function
  after the pass, and `wasm-tools validate` accepted the output. The pass now
  declines when the global section holds a `ref.func` (or cannot be parsed),
  as dead-function elimination already does (#326), and when the element
  section references functions. These passes run on the component path and in
  `optimize_module`, not on the CLI's core-module path.

### Release process

- `release.yml` builds x86_64-apple-darwin on the same image as
  aarch64-apple-darwin (#481).
- `sigstore/cosign-installer` 3.9.1 -> 4.1.2 (#472); cosign itself stays
  pinned at v2.4.1. This release run is the first to use the new installer.
- When a tag's release run fails, the fix is the next patch tag, not a
  `workflow_dispatch` rebuild of the old tag from main.

### Verification (not in the binary)

- The Rocq proofs compile under Rocq 9 and gate CI (#482); both `Admitted`
  are closed and the `True` placeholder axiom is gone (#483).
- Adapter devirtualization (#484) and trivial-call elimination (#485) are
  proven against a concrete call semantics with no axioms, replacing two
  axioms and the statements that restated them.
- The nightly fuzz gate executes and compares the optimized module (#476).

## [1.5.0] - 2026-11-05

The certificate-checked engine starts deciding obligations, and the first thing
it buys back is what the #347 bound gave away.

Every figure below was measured on this tree unless it names the PR it comes
from.

### Fixed

- **The #347 memory-op bound refused transforms the new engine can prove
  (#448, #477).** The bound refuses any transform of a body with more than two
  array-modelled memory operations, because Z3's array theory is quadratic in
  them. On a reported five-component fused module, 1.4.1 refused 96 provable
  transforms, kept four calls to empty functions that 1.4.0 had inlined away,
  and grew the output with no change in behaviour. Over the bound, the
  validator now offers the obligation to the new engine first: a proof
  accepts; a counterexample, an undecided result or a deferral refuses as
  before, and none of them reaches Z3. Loops go through K-induction as below
  the bound; float memory access and void bodies stay refused.

  | module | build | `(#347)` refusals | output | proven | time |
  |---|---|---|---|---|---|
  | #448 report | 1.4.0 | 0 | 65,352 B | — | <1 s |
  | #448 report | 1.4.1 | 96 | 65,448 B | 66.0% | 1 s |
  | #448 report | 1.5.0 | 7 | 65,352 B | 92.2% | 1 s |
  | #347 module | 1.4.1 | 5,378 | 660,585 B | 49.8% | 48 s |
  | #347 module | 1.5.0 | 2,672 | 660,592 B | 72.6% | 53 s |

  On the #448 module the output is byte-identical to 1.4.0's. Raising the bound
  to 20 instead restores those bytes too, but did not finish the #347 module in
  900 s, so the bound stays and the new engine runs in front of it.

- **A query variable could be unified with the new engine's own memory read
  (#433, #435).** ordeal before 0.32.1 named the fresh variable for a concrete
  read `$sel:<array>:<index>` without checking the query's names, so
  `select(memory, 5) != $sel:memory:5` — satisfiable — came back `Proven` with
  a certificate that rechecked. loom's own variable names never start with `$`,
  so loom's output was not exposed; the test that drives the counterexample now
  pins the fix. Memory and pure-call obligations are now decided through
  `Solver::from_sliver`, which runs ordeal's Lean-proven `check_sliver_lowering`
  before answering.

- **The verification gate wrote to the wrong repository, and the required check
  could pass without testing anything (#420, #422).** Six weeks of `403`s were
  read as a permissions problem behind `continue-on-error`.

- **Four more CI checks could not fail on what they test (#426, #427, #428,
  #432).** The integration job swallowed optimizer errors; Differential Testing
  passed without `wasm-tools` installed; `Check API Stability` printed a
  breaking-change warning on every run and could not fail, so it is removed.

- **Two stats tests raced on a shared global (#431).** 1 failure in 400 runs
  before, 0 in 2,000 after (measured on that PR).

- **wasmtime and tokio advisories (#456).** wasmtime 49.0.4 closes
  RUSTSEC-2026-0353 to -0364, -0378 and -0379; tokio 1.54.1 closes
  RUSTSEC-2026-0386. loom never configures a module cache, so wasmtime's
  `cache` feature is off.

### Added

- **The new engine decides memory and pure-call obligations (#313 slices 3
  and 4: #415, #424, #425).** Linear memory is eliminated by read-over-write
  (slice 4), and calls to provably pure functions become uninterpreted
  functions with congruence (slice 3). Together with the pure bit-vector
  obligations of slice 1, which shipped in 1.4.1 and is verified in this
  release's scope, they are routed to ordeal, a certificate-checked solver,
  under `LOOM_VERIFY_BACKEND=ordeal`, and to both engines under
  `LOOM_VERIFY_BACKEND=both`, where any disagreement panics.
  **The default backend is still Z3**, except over the #347 bound (#448 above).

- **aarch64-unknown-linux-gnu binaries (#364).** Built natively on an arm64
  runner; 1.4.1 shipped x86_64 Linux, both macOS architectures and Windows.

- **One rule for when div/rem traps (#434).** The validator and the
  constant-fold backstop used two hand-written copies of the div/rem trap
  condition that had to agree on the div_s/rem_s asymmetry with nothing forcing
  them to. There is now one, `trap_gate::div_trap_condition`, and a test proves
  the two instantiations equivalent for all four operators at widths 1, 8,
  32, 64 and 128.

### Changed

- **Z3 comes from upstream `z3` 0.22, vendored (#462)**, not a fork. The
  wasm32-wasip2 build no longer includes the `verification` feature.
- **wasmtime 50.0 (#458). Building loom from source now needs rustc 1.97 or
  newer** (cranelift 0.137). Release binaries are unaffected.
- **ordeal 0.34.0 (#458).**
- **Dependency updates arrive grouped (#458).** 41 single-dependency PRs were
  merged between 1.4.1 and 1.5.0. dependabot now opens one PR per ecosystem per
  week, across all cargo directories.
- **CI:** every action is pinned to a commit SHA (#459); fork PRs run on hosted
  runners (#451); docs-only PRs skip the compile and test suite (#455).

### Not in this release

#313 slice 2 (trap equivalence for div/rem) is merged and verified, but scoped
to 1.6.0 together with slices 5 (symbolic memory) and 6 (floats), so that this
release carries only what was verified when its scope was cut.

### Known issues

The `Rocq Formal Proofs` CI job fails on this tree, as it did on main before
it: `proofs/stack/StackSignature.v` no longer compiles under the current Rocq,
and `//proofs:all_proofs_test` lists two targets that are not tests. No proof
here is checked by CI until that is fixed.

### Dependencies

These shipped in 1.5.0 but were listed under Unreleased until 1.5.1. The 1.5.0
lockfile has z3 0.22.0 (z3-src 503.2.2) and wasmtime 50.0.1.

- **Back on the upstream `z3` crate (0.22.0, `vendored`), off the pulseengine/z3.rs
  fork.** The fork existed only for a wasi-sdk build of Z3 that is no longer
  needed. Removed the `[patch.crates-io]` git override; `z3` 0.19 -> 0.22.0
  (z3-sys 0.14.0, z3-src 503.2.2), still built from source via the `vendored`
  feature. `DeclKind` variants in `verify_solver.rs` are renamed upstream
  (`DeclKind::BSDIV_I` -> `DeclKind::BsdivI`, etc.); no logic changed. The
  `wasm32-wasip2` CI job now builds without the `verification` feature (upstream
  z3 does not target wasm), and no longer installs wasi-sdk.
  This closes the zip 4.6 / zstd 0.13 advisories that reached the lock only
  through the fork's `z3-sys` build-dependency (the "Still open" note in the
  next item).

- **wasmtime advisories, and the wasmtime path to zstd.** wasmtime 49.0.2 ->
  49.0.4 (`cargo update`, within the existing `49.0` requirement) closes
  RUSTSEC-2026-0353 through -0364, -0378 and -0379. wasmtime's default `cache`
  feature pulled `wasmtime-internal-cache` -> zstd 0.13; loom never configures a
  module cache, so both wasmtime declarations (loom-core dev-dependency,
  loom-testing optional) take `default-features = false` with wasmtime 49's full
  default set minus `cache`. tokio 1.53.1 -> 1.54.1 (RUSTSEC-2026-0386) and
  chacha20 0.10.1 -> 0.10.2 (yanked). Still open: zstd 0.13 and zip 4.6
  (RUSTSEC-2026-0367/-0368/-0369/-0391/-0398/-0403/-0410) also reach the lock
  through the `z3-sys` fork's build-dependency `zip = "4.3"`, which needs a
  change in pulseengine/z3.rs.

## [1.4.1] - 2026-08-25

Say only what you checked. Four defects of one shape: the tool reporting more
than it had established. One of them was firing in production.

Every figure below was measured on this tree.

### Fixed

- **`loom optimize` emitted structurally invalid wasm and reported success
  (#346).** The encoder never wrote a **data count section** — there was no
  reference to it anywhere in `loom-core` — while preserving the `memory.init`
  and `data.drop` instructions that make it mandatory. The result was rejected
  by any validator, after `✅ Optimization complete!` and exit 0. Reproduces
  from a 79-byte hand-written module. Silent invalid output is the worst shape
  this can take: the next tool in the chain reports the failure against its own
  input, so the blame lands downstream of the tool that broke the module.

- **The CLI validated nothing before writing (#346, #345).** The `#257`
  output-validation backstop — documented as *the systemic guarantee that loom
  can never emit structurally invalid wasm* — lives inside
  `optimize::optimize_module`. The CLI drives the passes directly and never
  called it; grepping `loom-cli` for `validate` returned three hits, all
  comments. All three write paths (serial, islands, component) now pass through
  that gate. On failure the original input is written instead — but only after
  the original is itself proven valid — and the exit code is non-zero, so the
  worst case is unoptimized-but-valid output.

- **`loom verify` printed `✓` and exited 0 for anything, including a file that
  did not exist (#332).** A command named `verify`, in a tool titled *Formally
  Verified WebAssembly Optimizer*, leading its output with a checkmark over
  nothing. Wired into CI it would have been green forever. There is now no
  exit-0 path: input is validated, everything goes to stderr, stdout stays
  empty, and exit code `2` is distinct from the `1` an ordinary failure
  produces. A **well-formed** ISLE file also fails — anything else would be the
  same vacuous gate wearing a coat.

- **The public `verify_function_equivalence` propagated solver panics (#331).**
  `TranslationValidator::verify` caught them and reverted cleanly; the free
  function did not, so two public entry points behaved differently with nothing
  in either signature saying which. Now reported as `Err` — never `Ok(false)`,
  because a counterexample is a positive finding of inequivalence and a panic is
  not that.

- **Verification bypasses were reported as reverts (#331).** The solver
  size-threshold path recorded itself through the revert counter and then
  returned acceptance, so `--stats` printed *"N function(s) reverted"* for
  transforms that shipped unverified. A stat naming the wrong outcome is worse
  than no stat.

### Added

- **Verification coverage in `--stats` (#331).** Every attempt now lands in
  exactly one of proven / kept-without-proof (with the reason) / reverted,
  against a denominator. The tracker had existed in `verify.rs` for a long time,
  documented with the exact summary line it was meant to produce, with **zero
  non-test callers**:

  ```
  🔍 Verification Coverage
    Proven:  7283/7575 attempts (96.1%)
    Kept WITHOUT proof: 18 attempt(s)
      body over the solver size threshold  18
    Rejected (reverted): 274
    ⚠️  Not every transform in this output carries a proof.
  ```

  A run that attempted nothing reports no percentage rather than 100%, and a
  build compiled without the `verification` feature now reports functions as
  *not attempted* rather than as verified.

### Changed

- **The translation validator bounds array-modelled memory operations (#347).**
  97 of 100 real-world components exceeded a 60 s budget; one 463 KB meld-fused
  module ran past **455 s** and was killed, while a structurally denser 1.13 MB
  ordinary module finished in 39 s. Profiling put 97% of wall clock inside the
  solver and **40% of the whole process** inside its array theory instantiating
  store axioms pairwise — a cost quadratic in memory accesses per body, which
  inlining multiplies by concatenating callees into their caller.
  `LOOM_Z3_MAX_INSTRUCTIONS` bounds a quantity that does not track it.

  That module now completes in **45 s**. Tunable via `LOOM_Z3_MAX_MEMORY_OPS`.

  Two decisions worth knowing: exceeding this bound **reverts** rather than
  keeps, so it costs optimization and never safety; and tiny bodies are exempt,
  because without that exemption the bound must be ≤2 for the module to finish
  while #219's seam dissolution requires ≥4.

  **This is a bound, not a solution.** It buys termination by declining the
  hardest obligations; those are discharged when the memory model stops being
  the incumbent's array theory (#313). Measured cost on an ordinary module:
  0.47% larger output, 21% of the optimization gain foregone.

### Compatibility

`loom verify` changes from exit 0 to exit 2. This is a breaking CLI change on a
subcommand that has never done anything — it is a pre-Phase-5 placeholder and is
wired into no workflow in the organisation. Stated here rather than left
implicit.

## [1.4.0] - 2026-08-13

A correctness fix that should not have waited, the second half of proof-carrying
facts, component dead-code removal, and the end of the floating-dependency class.

Every figure below was measured on this tree, not quoted from a prior report.

### Fixed

- **The dead-function sweep could silently re-point a funcref global (#326).** A
  latent miscompile of the #196 class, present in v1.3.0 as shipped and reachable
  by default: `optimize_fused_module` runs `eliminate_dead_functions` on every
  core module. Two facts combined — `ref.func` is not in the pass's liveness
  closure (`collect_function_refs_recursive` matches `Call` only), and the
  encoder re-emits `global_section_bytes` **verbatim**, so a `ref.func N` frozen
  there is never renumbered. A function referenced only by a funcref global was
  therefore swept while the frozen index kept designating whichever function
  inherited it: valid wasm, wrong behaviour, invisible to structural validation.
  The sweep now **declines** such modules (unparseable global section counts as
  hazard-present) until `ref.func` is a real root and the section is remapped.
  Found while building #239 Phase B, and fixed before anything exercised it.

  Worth recording: this is #196 with one variable changed. After that bug
  scrambled a function-pointer table through the *element* section, the element
  section was remapped — the identical hazard in the *global* section was never
  covered. The lesson had been applied to the instance, not the class. The doc
  comment had also claimed `ref.func` was a liveness root all along; the
  documentation asserted a property the code never implemented, and nothing
  compared the two.

### Added

- **`wsc.facts` now carries facts (#231).** v1.3.0 shipped the emitter and wire
  format but nothing populated it. Three structurally-justified sources are
  wired: constants, masks (`x & K` ⇒ `[0, K]` for any `x`, non-negative `K`),
  and booleans (relops/`eqz` ⇒ `[0, 1]`). Facts remain value-keyed and
  drop-safe; the default output is byte-identical (verified with `cmp` against a
  binary built from the previous tag).

  Point ranges on operators that **are** literal constants are deliberately not
  emitted — they restate what the consumer reads off the instruction the fact is
  keyed to. On a real component core that is 314 of 322 facts, in a section that
  ships into images measured in kilobytes. Derived point ranges survive: `x & 0`
  is `[0,0]` on an `i32.and`, which cannot be read off the operator.

- **Component-level reachability GC (#239 Phase B).** Mark-and-sweep over
  exports → instances → aliases → canon → core funcs; function exports the
  component never references are removed and their bodies swept. Motivated by
  #303: `cabi_realloc` surviving into a Cortex-M3 image on an all-scalar
  interface, where it is provably uncallable — measured downstream as unreachable
  branches that no test can ever close, i.e. permanently open rows in an MC/DC
  argument. Removal only; no adapter or canon behaviour is altered. Refuses
  element-table modules and reference-typed globals, and no-ops rather than
  guessing on anything it cannot resolve.

### Changed

- **`Cargo.lock` is committed (#320).** loom ships binaries, so the lock belongs
  in the repository: builds become reproducible and dependency changes arrive as
  reviewable diffs instead of resolving ambiently at CI time. This does not
  freeze upgrades — it gates them.

  The bill that motivated it: four red-main incidents this cycle caused by
  resolution rather than by any code change (`rand` 0.9→0.10, nightly fuzz deps,
  an auto-merged `ordeal` bump that flipped a pin test, and `cranelift-isle`
  re-floated **three times** past a comment in `Cargo.toml` explaining precisely
  why not to). The third re-float arrived through a different Dependabot
  ecosystem than the ignore meant to stop it. Per-pin ignores are whack-a-mole
  against an automated player.

  It also matters for the claims: this project publishes "N/N rules proven, N
  tests pass, these are the trusted axioms". Those numbers are only meaningful
  against a known dependency set.

- Dependabot `ignore` for `cranelift-isle` now covers **every** cargo ecosystem,
  not just the root one.

### Traceability

Release scope closed in rivet: `TEST-326-FUNCREF-GLOBAL-GUARD` (new),
`TEST-239B-COMPONENT-REACHABILITY-GC`, `TEST-WSC-FACTS-SOURCE`.

`TEST-239B-COMPONENT-REACHABILITY-GC` was corrected from `release: v1.3.0` to
`v1.4.0` — Phase B merged after the v1.3.0 tag, so the artifact had been
claiming membership in a release whose tree contains none of its code.

### Not done — stated so it is not implied

- Phase B prunes core funcs only. Unreachable canon lifts, aliases and component
  types are not pruned; that needs component index-space rewriting, which would
  reopen the #196 index-scrambling class.
- Phase B's evidence is structural (validation, export names, function counts).
  No behavioral differential; that rides #238.
- The fact source covers the straight-line prefix of a function only — the walk
  stops at the first structured control flow, because past that an
  `instructions` index is no longer the emitted operator ordinal.
- The core validator still proves value equivalence over a **total** operation
  model. Trap preservation remains a gate beside it plus static guards, not the
  encoding. Refinement (#300) and the solver migration (#313) are v1.5.0.
- `#240`'s premise hook is inert (#323): `assume_max`/`assume_range` have no
  non-test callers, so `fits_below_bit` cannot fire on real input.

## [1.3.0] - 2026-08-04

Proof-carrying output, a trap gate that is actually on the runtime path, and the
first tier of the solver migration.

Every figure below was measured on this tree, not quoted from a prior report.

### Added

- **Proof-carrying `wsc.facts` output (#231, P1).** loom no longer discards the
  invariants its validator discharges — it emits them as a custom section for the
  downstream ahead-of-time compiler, which re-proves its own specialization
  *under* the fact rather than trusting it. Two properties are load-bearing and
  both are asserted by tests: facts are attached to **values** (an index-keyed
  fact is silently re-pointed by the next renumbering pass, which is a
  correctness bug — a dropped fact only costs performance), and the schema-v1
  wire format is asserted **byte-for-byte** against the consumer's frozen
  encoding so producer and consumer cannot drift. With no facts present the
  output is byte-identical to the previous encoder.
- **`wsc.*` namespace trust boundary (#231).** loom now strips the loom-owned
  `wsc.*` namespace from input on re-emit, **unconditionally** — including on the
  facts-off default path. Previously an inherited, stale or forged `wsc.facts`
  in the input survived re-encode and, under the consumer's first-wins rule,
  could preempt or masquerade as facts loom had actually proved. A tool that
  emits trusted metadata into a namespace has to own that namespace on input.

### Changed

- **Trap-equivalence gate wired onto the runtime path (#288, closing #279).**
  The systemic gate added in 1.2.x shipped with passing unit tests, green CI and
  **zero callers** — it provided no runtime protection, while the per-pass static
  guards it was described as superseding were still the only thing standing.
  `trap_backstop::accept_div_const_folds` is now invoked by the `constant_folding`
  pass and reverts any div/rem constant-fold whose trap-freedom cannot be proven.
  The regression test bypasses the static guard in-test and asserts that the
  **gate** blocks a trapping fold, so it fails if the gate ever leaves the runtime
  path again.
- **All four integer div/rem forms are now gated (#290).** `div_s`, `div_u`,
  `rem_u` and — once the upstream solver stopped over-approximating its overflow
  trap — `rem_s`. The static guards are retained as a feature-independent floor;
  the gate is additive, so behaviour with the `verification` feature off is
  unchanged.
- **Algebraic rule verifier migrated to a certificate-checked solver (#277,
  Tier-1).** The rule verifier now runs behind a swappable backend
  (`LOOM_VERIFY_BACKEND=z3|ordeal|both`) on a pure-Rust QF_BV engine that
  re-checks each `Unsat` certificate before the verdict is believed. Measured:
  **38/38 rules proven (100.0%)**, reported identically by both engines; in
  `both` mode the harness runs both per obligation and panics on any divergence
  — it did not.

### Fixed

- **Linux release binary loads on ubuntu-22.04 again (#311).** v1.2.0's
  `x86_64-unknown-linux-gnu` artifact required **GLIBC 2.38** and **GLIBCXX
  3.4.31** and died in the dynamic linker on ubuntu-22.04 (GLIBC 2.35) — an
  unresolved-symbol dump for a binary the consumer had just downloaded and
  checksummed, with nothing pointing at the real cause. The build ran on
  `ubuntu-latest`, so the floor silently tracked GitHub's newest image. Pinned
  to `ubuntu-22.04`, and the floor is now **asserted after the build** (the
  release fails rather than shipping an unloadable binary) because a pin plus a
  comment is exactly what a later "modernize the runners" edit undoes. The
  libstdc++ coupling comes from linking Z3; it goes away with the solver
  migration.
- **`wasm32-wasip2` build restored (#304).** A dependency bump had re-floated the
  `cranelift-isle` constraint past the pin documented directly above it, pulling a
  version whose MSRV exceeds the toolchain CI runs; the wasm build had been red
  since. Re-pinned to the known-good line.

### Not done — stated so it is not implied

- The core translation validator still proves **value equivalence over a total
  operation model**; trap preservation is a gate beside it plus static guards,
  not the encoding. Refinement with traps as first-class state (#300) is
  specified, not implemented — until it lands, a newly added rewrite is
  trap-unsafe by default.
- The trap gate covers division and remainder. The memory-discard and
  select-arm-discard fold sites remain on their static guards.
- The `wsc.facts` **emitter** is complete and byte-verified; the fact *source*
  that would populate it at volume is not yet wired.
- Only the rule verifier has been migrated. The core verifier is still on the
  incumbent solver.

## [1.2.0] - 2026-07-14

Correctness backstop + trap preservation + algebraic mid-end.

### Fixed / Hardened

- **Mandatory authoritative output-validation backstop (#257).** `loom optimize`
  runs the authoritative `wasmparser::validate` on the fully-optimized module
  before emit and reverts to the (valid) original on any rejection — loom
  **cannot emit structurally invalid wasm, by construction**. Also hardens
  `constant_folding`/`simplify_locals` (the lenient skipped-proof path).
- **Trap preservation (#273, #274, #278, #281).** Optimizations no longer drop
  mandatory WASM traps: constant-folding keeps `div_s(INT_MIN,-1)` and
  divide-by-zero trapping; div/rem are not dead-eliminated; operand-discarding
  folds (`x*0`, `x&0`) and constant-condition `select` preserve a trapping
  discarded operand/arm. (The systemic trap-equivalence gate — loom#279 on
  ordeal — supersedes these per-identity guards in a follow-up.)

### Added

- **Z3-verified algebraic mid-end (#240)** — strength-reduction folds in the term
  simplifier (`(x<<k)>>u k → x&mask`, shift/mask fusions), each proven by the
  translation validator, plus a value-range premise hook (the mask-dropping
  parity win is gated on the deferred #231 fact contract).

### Optimized

- **Component custom-section GC (#239 Phase A)** — strips inert component-level
  `producers`/`name`/`.debug_*` sections (opt-in `--strip-component-type`) + a
  CLI size breakdown.

### Build / CI

- Migrate `loom-testing` to the `rand` 0.10 API; unblocks CI (Refs #142 — commit
  the lockfile to stop dep-float breakage).

## [1.1.18] - 2026-07-03

Critical correctness fix: `loom optimize` could emit structurally invalid wasm.

### Fixed

- **`loom optimize` emitted structurally invalid wasm (stack underflow) via the
  `inline` and `vacuum` passes (#254).** A skipped Z3 verification was treated as
  "verified" instead of "revert", so an inline/vacuum result that Z3 could not
  certify was accepted unchecked and could reach the encoder stack-invalid. Every
  inline/vacuum result is now gated by the authoritative `wasmparser::validate`
  and reverted on rejection — Z3-independent, so a skipped proof can never be
  mistaken for a passing one. Follow-up hardening tracked in #257.

## [1.1.17] - 2026-07-01

Debug-info correctness and a behavioral-differential safety gate, plus a
dependency pin to keep the toolchain buildable on stable.

### Added

- **Behavioral differential gate (#238).** `loom optimize --differential`
  (opt-in `differential` cargo feature; pulls wasmtime, off by default) executes
  the original and optimized modules through wasmtime and compares outputs.
  **Hard fail**: on any output divergence — or if execution is inconclusive
  (could not instantiate, no runnable exports) — the optimization is rejected,
  the original is written to the output path, and the process exits non-zero.
  This makes instruction-level transforms that Z3 translation validation cannot
  certify (e.g. the #219 seam carrier-forward) self-certifying against observed
  behavior instead of relying on external silicon. A new CI job runs it over the
  core-module corpus (all fixtures certify).

### Fixed

- **Stale debug info after function renumbering (#242).** `dce-functions`
  removes/renumbers functions but the `name` and `.debug_*` custom sections were
  emitted byte-identical over the changed index space, misattributing surviving
  functions (e.g. labeling `gamma` as `dead`) and leaving dangling indices —
  silent debug-info corruption that Z3 and `wasm-tools validate` do not catch.
  The `name` section's function/local/label subsections are now remapped through
  the function-index remap (dead entries dropped, survivors renumbered; the
  section is dropped if it cannot be parsed). `.debug_*` (DWARF) sections are
  dropped whenever loom transforms the code, since their line tables reference
  instruction offsets optimization has changed and cannot be safely remapped.

### Changed

- **Pinned `cranelift-isle` to 0.132 (#236 follow-up).** 0.133.x raised its MSRV
  to rustc 1.94.0, which is not yet stable (1.93.1), breaking the wasm32-wasip2
  build and main CI. Pinned back to the 0.132 line that v1.1.13–v1.1.16 shipped
  on; revisit when rustc 1.94 is stable or the lockfile is committed (#142).

## [1.1.16] - 2026-06-22

Inliner code-quality release (the #228 secondary finding). Z3-gated, no behavior
change beyond cleaner inlined code.

### Changed

- **Inline argument forwarding (#228).** Inlining spilled every callee parameter
  to a fresh temp, so a bare `local.get K` argument became a `local.set TEMP; …;
  local.get TEMP` round-trip. `simplify_locals` cleans that in straight-line
  callers but bails on any control flow, so in control-flow callers (the gust hot
  path) the copy survived. The inliner now forwards a trailing `local.get K`
  argument directly into the inlined body when the callee does **not** write that
  parameter — no spill, no reload. Sound (K is not rewritten before the inlined
  body, and the body never writes K); the Z3 translation validator remains the
  backstop. Forwardable arguments form a value-stack top-suffix; a written
  parameter (`callee_param_writes`) is never forwarded.

## [1.1.15] - 2026-06-22

Inliner release: the dissolve pipeline now inlines two real seam shapes it
previously left as opaque `call`s, both gated by the Z3 translation validator
(verify-or-revert). Found by gale's `gust` codegen bench. The #219 seam-teardown
(carrier forwarding) is intentionally NOT in this release — it stays on its branch
until the G474RE silicon dual-flash confirms it.

### Added

- **Acyclic control-flow inlining (#226).** The inline-modelability gate was
  straight-line only, so a `#[inline]` leaf whose body is `if oob { call
  panic_bounds_check; unreachable }` + a load + arithmetic (gale's `mix`) stayed
  an opaque `call`. A precise acyclic-CF symbolic executor (PR-C) + a matching
  candidate gate (Regime B) now admit acyclic CF + by-body calls + divergent
  (no-return) calls, all proven by the validator. `mix` now inlines.
- **Whole-function dead-code elimination in `loom optimize` (#228).** New
  `dce-functions` CLI pass (default-on, after `inline`) exposes
  `eliminate_dead_functions`: multi-site inlining duplicates a body and orphans
  the original, which the intra-function `dce` could never remove. Keeps exports,
  the start function, and element-table (indirect-call) targets live —
  conservative on a parse failure (#196-safe).

### Fixed

- **Small multi-call-site leaves are inlined again (#228).** The candidate
  predicate `(call_count == 1 || size < 10) && size < limit` made
  `MULTI_CALL_SITE_LIMIT` (50) dead code — a multi-site callee only passed when
  `size < 10`, so nothing in `[10, 50)` ever inlined (gale's 23-instruction,
  2-site `gust_mix`). Now governed purely by the site-count-dependent budget
  (`size < limit`); the per-inline Z3 verify-or-revert stays the correctness gate.

## [1.1.14] - 2026-06-15

Correctness + release-engineering release. One optimizer correctness fix (#220);
the rest is release/build-health. The falcon behavioral gate is restored to its
reference value by #220.

### Fixed

- **Dead-store elimination no longer miscompiles float-memory functions (#220,
  #221).** The `dead-stores` pass dropped a LIVE float store in the meld-fused
  falcon core — valid-but-wrong, `run-stabilization` 0.023399856 → 0.32916. The
  Z3 translation validator silently skips functions with float load/store
  (`Ok(true)` without a proof), so the pass's liveness analysis shipped an
  unsound elimination with no safety net. Fix: a `contains_unverifiable_float_
  memory` guard makes the pass skip any function the verifier cannot prove —
  never eliminate under uncertainty (the #196 stance). Restores 0.023399856.
- **Release binaries ship again (#142, #216).** The release job was gated on the
  fragile `wasm32-wasip2` build; any wasm link failure skipped all binary
  uploads. Decoupled: `create-release` now `needs: [build-binaries]` only (4
  native targets, `fail-fast: false`). Verified by retroactively shipping
  v1.1.13's full asset set.
- **`main` un-redded after floated-dependency breaks (#202).** `wasmtime` 45.0.1
  dropped anyhow's `.context()` bound (`E0599`); `criterion` deprecated
  `black_box`. Migrated the call sites.
- **WASM Build CI pinned to a real toolchain.** Dependabot (#206) bumped
  `dtolnay/rust-toolchain` to `@1.100.0` — which pins the *action* tag, not Rust,
  and that revision derives a not-yet-released Rust 1.100.0, breaking the job.
  Switched to `@stable` + explicit `toolchain: "1.93.1"`.

### Changed

- **Unified release-artifact standard (#216).** Per release: per-OS archives, a
  CycloneDX SBOM, `SHA256SUMS.txt` with a keyless cosign signature, a SLSA
  build-provenance attestation, and `build-env.txt` (matches pulseengine/synth).
- **Removed the vestigial Sphinx scaffold (#201).** It never built; rivet owns
  requirements traceability and the `docs/` Markdown renders on GitHub.

### Note

A committed `Cargo.lock` (CI `--locked`) would prevent the floated-dep breaks
(#202, #206); still tracked separately.

## [1.1.13] - 2026-06-11

**Build fix: the tag builds from a clean checkout again (#198).** v1.1.12's
committed dependency set (`cranelift-isle 0.132.1`, `wasmparser 0.251`, pulled
by the wasmtime-45 bump) had landed without the corresponding source migration,
so `cargo install` from the tag failed. Migrated the code to the new APIs.

### Fixed

- **cranelift-isle 0.132.1:** `loom-shared/build.rs` `CodegenOptions` literal now
  uses `..Default::default()` (it grew fields); removed the duplicate `(type u32
  …)` from `types.isle` (the prelude now provides it); added `extern crate
  alloc` so the generated code's `alloc::` paths resolve.
- **wasmparser 0.251:** migrated import parsing to the new `Imports` enum
  (`Single(usize, Import)`; the compact-import encodings `Compact1`/`Compact2`
  are *not* modeled — loom refuses to parse such a module rather than mis-record
  its import table, falling back to original bytes); `ComponentExternName` is now
  a struct (`.name`, was tuple `.0`); dropped the removed `cm_async_builtins`
  feature flag.

### Validation

- Builds clean against the committed deps (isle codegen + workspace). 395 lib +
  85 integration tests pass. Behavioral falcon gate unchanged from v1.1.12 —
  `run-stabilization` 0.023399856, `run-position-hold` 0.1317415 (matches the
  original; the #196 fail-safe and the import-parse migration are both correct).

### Note

A committed `Cargo.lock` (or pinned deps) would prevent the from-tag
non-reproducibility this exposed; tracked separately.

## [1.1.12] - 2026-06-10

**CRITICAL bug fix: stop silently miscompiling modules with indirect-call
tables (#196).** v1.1.11's #172 encoding fix made falcon's core module 0
*encode* validly — which unmasked a worse, pre-existing defect: loom's
optimization of a module with a function-referencing element segment produces
**valid-but-wrong** code (a scrambled / stale `call_indirect` table, and
further parse→re-encode corruption). It passes `wasm-tools validate` AND loom
`--verify` (both structural) but flies wrong — falcon's SIL gate went
`run-position-hold` 0.13 m → **593.8 m**. v1.1.10 was *accidentally* safe (it
fell back to original bytes); v1.1.11 removed that accident.

### Fixed (correctness — flight-critical)

- **Skip optimization of any core module with a function-referencing element
  segment**, keeping the original bytes, in both the component path
  (`optimize_core_module`) and the standalone path (`optimize_module`). loom
  cannot currently verify such a module is optimized *behaviorally* correctly —
  the fused pass does not remap the indirect-call table consistently across its
  sub-passes, and structural verification cannot detect a wrong-but-valid table.
  This restores v1.1.10's safe behavior *deliberately*. (#172's element
  segment-count fix is retained; it was real, just insufficient.)

### Validation (behavioral, not just structural)

- gale's exact artifact (`falcon-flight-v1.34.wasm`): optimized output now
  matches the original bit-for-bit on `run-stabilization` (0.023399856) and
  `run-position-hold` (0.1317415) under wasmtime, and validates. Was 0.329 /
  593.79 on v1.1.11.
- New regression tests: `element_section_references_functions` detection +
  per-slot element-remap identity (#196). 395 lib + 85 integration pass.

### Known limitation / next step

- Modules with indirect-call tables are now *unoptimized* (safe). Re-enabling
  them is gated on a **behavioral differential** in loom (run exports before/
  after and compare) — structural `--verify` is insufficient, as #196 proved.

## [1.1.11] - 2026-06-10

**Bug fix: fused pass no longer invalidates core modules with element segments (#172).**
The fused component-optimization pass produced an invalid core module after
removing a dead function, so loom fail-safe-fell-back to the original bytes —
leaving the largest module of a real Component Model artifact (falcon-flight)
at ~0% optimization. Fixed; that component now goes 0.2% → 3.9% (its hot core
module 0: 96.5 KB → 92.6 KB), output validates.

### Fixed

- **Element-section segment-count prefix stripped during function-index remap**
  (`fused_optimizer::remap_element_section_refs`). After dead-function removal,
  the pass rebuilds the element section with `wasm_encoder` and extracts the
  raw payload to store in `element_section_bytes`. `wasm_encoder`'s
  `Encode::encode` writes a **length-prefixed body** (`<LEB128 len><payload>`),
  with no section-id byte — but the extraction assumed `id + len + payload` and
  skipped a phantom id byte, stripping the leading `<segment-count>` off the
  payload. The count-less segment then re-validated as `section size mismatch:
  unexpected data at the end of the section`. Fix: strip only the leading
  LEB128 length, from offset 0.

### Validation

- New `test_remap_element_section_preserves_segment_count` (asserts the
  rebuilt payload still parses as exactly one segment with the original func
  indices, consuming every byte). 393 lib + 85 integration tests pass.
- gale's exact artifact (`falcon-flight-v1.34.wasm`, sha256 `3213a135…`) now
  optimizes all 4 core modules (was 3/4); `wasm-tools validate` passes.

## [1.1.10] - 2026-06-02

**Optimization release: inline callees with integer division (#163) — full
flight_algo dissolution.** By-body inline modeling now handles integer
division/remainder (`i32`/`i64` `div_s`/`div_u`/`rem_s`/`rem_u`), so a callee
that divides (e.g. `filter_step`'s EWMA `/1000`) inlines and verifies. With
this, gale's real `flight_algo` seam collapses to a single function: every
co-inlined callee (reads, writes, partial-width, division) now dissolves.

### Added

- **Integer division/remainder modeling** in by-body inlining. `div_s`→`bvsdiv`,
  `div_u`→`bvudiv`, `rem_s`→`bvsrem`, `rem_u`→`bvurem` — the same encoding the
  main encoder already used, added to `encode_simple_instruction` so the by-body
  modeler and the inlined body produce identical expressions. Added to the
  by-body whitelist (`is_inline_modelable_instr`) and the inline candidate
  filter (`function_inline_modelable`).
- **Soundness for inlining:** `bvsdiv` truncates toward zero, matching WASM
  `div_s`. Z3's div is *total* (defined at divide-by-zero), whereas WASM traps
  on `b==0` and on `INT_MIN / -1`; this is sound for the inline transformation
  because the *same* division appears in both the original modeled call and the
  inlined body, so any real trap occurs identically on both sides — the
  transformation preserves trap behavior regardless of the model. (The whitelist
  governs inlining only.)

### Validation

- New `test_inline_division_seam_fully_dissolves` (a `/1000` reader seam → 0
  calls). 392 lib tests pass; integration unchanged (only the 7 #150 failures).
- gale's `divseam` fully dissolves (0 calls); wasmtime oracle matches native
  bit-for-bit incl. the sign/truncate-toward-zero vectors **-1500 → -3**,
  **499 → 0**, **-499 → 0**, **1000000 → 2000** (a floor-division or wrong-sign
  model would diverge there).
- **`flight_seam` now fully dissolves: 0 calls** — both `filter_step` and
  `controller_step` inline; gale's real `flight_algo` collapses to one function.
- The #159 regression guard's "un-modelable writer" moved to `f32.store`
  (float memory ops stay outside the integer model; `store16`/`div_s` are now
  modelable).

### Note

This completes through-memory inline verification for this class
(reads → writes → partial-width → division). The on-silicon composed-algo
measurement additionally needs the fp/linear-memory-vs-native-pointer ABI
trampoline on hardware (gale's side) and remains gated on synth#210; the
loom-level full dissolution and the wasmtime/unicorn proof stand on their own.

## [1.1.9] - 2026-06-02

**Optimization release: inline callees with partial-width loads/stores (#161).**
By-body inline modeling now handles partial-width i32 memory access
(`i32.load8_s/u`, `i32.load16_s/u`, `i32.store8/16` — `int8_t`/`int16_t`
fields), so a callee reading/writing those fields inlines+verifies. gale's
`seam16` (int16 seam) now fully dissolves and reproduces the native oracle
bit-for-bit, including the int16-wrap vector.

### Added

- **Partial-width load/store modeling** in by-body inlining, via shared
  helpers `encode_partial_load_from` (reads `bytes` LE then sign-/zero-extends
  to the result width) and `encode_partial_store_into` (stores the low bytes).
  They produce the same encoding the main encoder already used for these ops,
  so an inlined partial-width access and the original modeled call are
  bit-identical. The by-body whitelist (`is_inline_modelable_instr`) and the
  inline candidate filter gain `i32.load8_s/u`, `i32.load16_s/u`,
  `i32.store8/16`. (The skip gate already treated integer partial-width ops as
  verifiable; only the inline whitelist needed them.)

### Validation

- New `test_inline_partial_width_seam_fully_dissolves` (int16 writer+reader
  seam → 0 calls). The #159 guard now uses `i32.div_s` for its "un-modelable
  writer" (partial-width is modelable as of this release). 391 lib tests pass.
- gale's `seam16` fully dissolves (0 calls); wasmtime oracle matches native
  bit-for-bit incl. **v=70000 → -127** (exercises int16 truncation/sign-ext —
  a wrong width would diverge here). `flight_seam`'s `controller_step` still
  inlines; `filter_step` stays opaque — now because of `i32.div_s` (integer
  division, a separate limitation), not partial-width. Integration suite
  unchanged (only the 7 #150 failures).

### Note

Full `flight_algo` dissolution additionally needs integer-division (`div_s`)
modeling for `filter_step`; partial-width is no longer the blocker. (On-silicon
payoff remains separately gated on synth#210.)

## [1.1.8] - 2026-06-02

**Bug-fix release: restore the v1.1.6 reader-inline regressed by v1.1.7 (#159).**
On `flight_seam` (a full-width reader after a *partial-width* writer), v1.1.7
stopped inlining `controller_step` — a lost optimization (not a miscompile;
the oracle held). Restored, with the seam back to its v1.1.6 shape.

### Fixed

- **#159: `controller_step` reader-inline lost in v1.1.7.** v1.1.7's inline
  candidate filter checked only a callee's *writes* (`function_has_unmodelable_writes`).
  `filter_step` writes full-width `i32.store` (now modelable) but READS
  partial-width `i32.load16_s` (not modelable), so it was no longer excluded —
  it became a candidate, got inlined, and (being un-modelable) diverged from
  the original's havoc → false counterexample that reverted the *whole*
  `flight_algo`, taking the legitimate `controller_step` reader-inline down
  with it. Fix: gate inline candidates on **full** by-body modelability
  (`function_inline_modelable`, mirroring `verify::is_inline_modelable_instr`)
  — a callee is inlined only if the verifier can prove it; anything with
  partial-width access, floats, globals, `memory.*` bulk ops, calls, or
  control flow stays an opaque (havoc) call. This restores `controller_step`'s
  inline (full-width reader) while keeping `filter_step` opaque, and keeps
  every inline *proven*.

### Validation

- New regression guard `test_inline_reader_after_partial_width_writer`
  (full-width reader after an `i32.store16` writer: reader inlines, writer
  stays). 391 lib tests pass.
- `flight_seam`: `controller_step` re-inlined (142→228), `filter_step` opaque
  — back to the v1.1.6 result. `min_seam` still fully dissolves (0 calls),
  oracle bit-for-bit. Integration suite unchanged (only the 7 #150 failures).

## [1.1.7] - 2026-06-02

**Optimization release: verified inlining of memory-*writing* callees (#157).**
The writer half of the #155 seam — full-width stores are now modeled by-body,
so a memory-writing callee inlines+verifies (no longer forced to stay opaque).
On the gale `min_seam` repro the seam now **fully dissolves** (both writer and
reader inlined, 0 calls) and reproduces the native oracle bit-for-bit.

### Added / Changed

- **By-body store modeling.** `encode_inlinable_callee_result` applies a
  callee's full-width `i32`/`i64` **stores** to the shared memory `Array` (via
  new `encode_i32_store_into` / `encode_i64_store_into` helpers **shared with
  the main encoder**) and **threads the updated Array back** to the caller. So
  the original's modeled `call F` and the optimized's inlined body produce
  bit-identical loads *and* memory updates — the writer's call is modeled
  concretely on both sides, removing the havoc-vs-concrete divergence that
  previously forced writers to stay opaque (#155).
- **Void callees inline.** A zero-result callee (a pure writer `void wr(*s,v)`)
  now inlines: no value, but a possibly-updated memory Array.
- The by-body whitelist gains full-width `i32.store` / `i64.store`. **Unmodeled
  writes stay opaque:** partial-width stores, float stores, `global.set`, and
  `memory.*` bulk ops still disqualify a callee (conservative — they'd diverge
  from the original's havoc). Partial-width load/store modeling is future work.

### Validation

- New soundness guard `test_inline_verifier_proves_and_rejects_memory_store_inline`
  (proves a correct `*s=v; read *s` inline, rejects a wrong `*(s+4)=v` one) and
  `test_inline_memory_seam_fully_dissolves`. 389 lib tests pass.
- gale's `min_seam` inlines **both** `wr` and `rd` (0 calls), wasmtime oracle
  matches native bit-for-bit (`clamp(v + (v>>1), -127, 127)`).
- Integration suite unchanged: only the 7 pre-existing #150 failures.

## [1.1.6] - 2026-06-02

**Optimization release: verified inlining of memory-reading callees (#155).**
Delivers the gale `flight_control` seam — inlining `controller_step` (which
reads the `flight_state` a preceding `filter_step` call left in memory) into
its caller, *proven* by the Z3 translation validator. General, not
gale-specific; verified bit-for-bit against gale's native oracle.

### Added / Changed

- **Memory-through inline verification.** The by-body inline modeler now
  threads the caller's shared memory `Array` and encodes full-width
  `i32`/`i64` loads via helpers (`encode_i32_load_from` / `encode_i64_load_from`)
  **factored from and shared with the main encoder** — so the original's
  modeled `call F` and the optimized's inlined body produce bit-identical Z3
  expressions. Aliasing/read-sees-write is sound by construction in loom's
  single linear-memory `Array` model. The inline whitelist
  (`is_inline_modelable_instr`) gains full-width loads; stores, globals,
  partial-width loads, control flow and calls stay out (conservative).
- **Deterministic havoc naming.** Impure-call havoc now uses a per-encode
  counter instead of a global static, so the Nth impure call gets the same
  symbolic memory/global name in the original and optimized encodings (they
  unify in Z3). Required whenever a result depends on post-impure-call state —
  e.g. a reader inlined after an opaque (havoc'd) writer call.
- **Writer callees are not inlined.** A callee that writes memory/globals is
  excluded from inlining: the validator models a *remaining* call's effects as
  a havoc, which an *inlined* writer's concrete stores would not match once
  observed downstream — producing a false counterexample. Keeping writers as
  opaque calls (with deterministic havoc) lets a following reader's inline be
  proven against the same havoc'd state. By-body store modeling is future work.
- **Single-call-site inline budget** raised (200 vs 50 instructions): a
  single-call-site callee is not duplicated, so a larger budget is profitable;
  it stays well under the Z3 verify cap so inlines remain verified.

### Validation

- New soundness guard `test_inline_verifier_proves_and_rejects_memory_load_inline`
  (proves a correct `i32.load` inline, rejects a wrong-offset one) and
  `test_inline_memory_seam_reader_inlined_writer_kept` (reader inlined, writer
  kept). 389 lib tests pass.
- gale's minimal `min_seam` oracle matches the native reference bit-for-bit
  (`seam(_,v) = clamp(v + (v>>1), -127, 127)`); the drive-free `flight_seam`
  module inlines `controller_step` proven (no revert), valid output.
- The 7 pre-existing LICM/DCE integration failures (#155→#150) are unchanged.

## [1.1.5] - 2026-05-30

**Bug-fix release: inline a local callee even when the caller also calls
an imported function (#153).** Closes the v1.1.4 follow-up that blocked
the gale C↔Rust seam — `z_impl_k_sem_give` inlines `gale_k_sem_give_decide`
but also calls 5 `env::` kernel imports, and the inline was reverted.

### Fixed

- **#153: `inline_functions` reverted the inline whenever the *caller*
  also called an imported function.** Root cause was a
  **function-index-space confusion**, not a verifier gap. `Call(func_idx)`
  uses the *full* WebAssembly index space — imported functions occupy
  indices `0..num_imported_funcs`, local functions follow — but the
  inliner indexed `module.functions` (local functions only, from 0) and
  built its candidate set from `call_counts` (full space) against
  `function_sizes` (local space). With an import present the spaces
  diverge: the import's index collides with a local function's slot, so
  the inliner treated a *void imported call* as a call to local function
  0, emitted a `local.set` to bind its parameters with **no argument on
  the stack**, and produced a malformed body. The verifier correctly
  rejected the bad encoding (`Stack underflow in LocalSet`) — so the
  *whole* inline reverted. Fix: account for the import offset
  everywhere — key `function_sizes` and the candidate gate by the full
  index, exclude imported indices from candidates (they have no body to
  inline), and map full→local (`func_idx - num_imported_funcs`) when
  indexing the local-function table, keeping imported calls untouched.
  Modules with no imported functions are unaffected (offset 0). Regression
  test `test_inline_caller_with_imported_call` asserts the import call is
  preserved while the local callee is inlined and verified.

## [1.1.4] - 2026-05-30

**Bug-fix release: verified i64 (and all-type) inlining (#151).** Closes
the v1.1.3 follow-up where `inline_functions` *reverted every i64 inline*
— even a trivial `i64.add` callee — because the translation validator
could not prove i64 inline-equivalence. This unblocks the gale C↔Rust
seam (`z_impl_k_sem_give` inlining `gale_k_sem_give_decide -> i64`).

### Fixed

- **#151: the verified inliner was a no-op for i64 — and, it turned out,
  for *every* type.** Ground-truthing the report exposed a deeper cause
  than "i64-specific": the Z3 translation validator modeled a `call F`
  as an **opaque uninterpreted function** `pure_call_F(args)`. That
  encoding can prove two *identical* calls equal (which is what CSE /
  directize rely on) but can **never** prove a call equal to its own
  inlined body — so the original (with the call) and the optimized (with
  `F` inlined) never matched, and *every* inline was reverted as
  "unproven". i32 inlines happened to be no-ops for the same reason; the
  report only noticed i64 because that was the gale use case.

  Fix: when `F` is a **pure, no-trap, leaf, straight-line, single-result**
  callee, the validator now models `call F(args)` by **symbolically
  executing F's own body** on the argument bit-vectors — i.e. by F's
  definition — instead of an opaque symbol. The original and optimized
  then compute the identical expression and Z3 proves them equal, so the
  inline is *kept with a real proof*. Callees outside that whitelist fall
  back to the conservative opaque encoding (at worst a spurious revert,
  never an unsound accept). Both the direct `call F` and the
  resolved-`call_indirect` paths use the by-body model, keeping
  directize's `call_indirect ⇔ call F` equivalence intact.

  A **soundness guard** test
  (`test_inline_verifier_proves_correct_and_rejects_wrong_i64_inline`)
  locks in *both* directions: a correct `x+1` inline of `add1` is proven
  equivalent, and a deliberately wrong `x+2` "inline" is rejected
  (counterexample). The previously-`#[ignore]`'d
  `test_inline_pass_actually_inlines_i64_helper` (#147 follow-up) is now
  re-enabled and passing.

- **i64 arithmetic inside nested blocks is now modeled correctly.** The
  nested-block SMT interpreter (`encode_simple_instruction`) previously
  handled only i32 arithmetic — every i64 op inside a `block`/`loop`/`if`
  fell through to an opaque 32-bit symbolic, a latent verification gap
  beyond inlining. v1.1.4 adds the full i64 arithmetic / bitwise /
  comparison / `eqz` set plus the total width conversions
  (`i64.extend_i32_{s,u}`, `i32.wrap_i64`), mirroring the existing i32
  arms at width 64.

## [1.1.3] - 2026-05-30

**Bug-fix release: the gale-ffi i64 inline hang (#147).** Closes the
`loom optimize --passes inline` hang on i64-heavy modules that the
v1.1.2 #145 fix exposed.

### Fixed

- **#147: `inline_functions` livelock on i64 modules.** On v1.1.2,
  `loom optimize --passes inline` hung indefinitely on a small i64
  module (gale-ffi `z_impl_k_sem_give` u64-unpack + caller) — 0 panics,
  no completion. The cause was **not** a slow Z3 solve (verify returns
  in microseconds): the inline pass loops "until no candidate remains",
  but a candidate whose inline the verifier reverts (an i64 function
  whose inline-equivalence can't be proven) stays a candidate every
  iteration — its call site is restored on revert — so the pass
  live-locked (inline → revert → inline → …). It surfaced only because
  v1.1.2's #145 fix removed the `SortDiffers` panic that previously
  aborted the pass. Fix: the fixpoint now terminates when an iteration
  **keeps no inline** (made no net progress), with a 64-iteration hard
  cap as a backstop. Legitimate inlining is unchanged. The earlier
  "i64 Z3 is slow" diagnosis was wrong — it was this livelock; with it
  fixed, four of the five previously-`#[ignore]`'d i64 inline tests run
  again (in milliseconds). The one remaining `#[ignore]`
  (`test_inline_pass_actually_inlines_i64_helper`) asserts the i64
  helper is *inlined*, which the verifier soundly reverts as unprovable
  — real verified i64 inlining stays a #147 follow-up.

## [1.1.2] - 2026-05-30

**Bug-fix release: the gale-ffi i64 `SortDiffers` crash (#145).** Closes
the panic + 21 MB-stderr flood that made `loom optimize` unusable on
i64-heavy modules (gale-ffi / compiler_builtins), and width-corrects the
Z3 translation validator's i64 modeling.

### Known limitation (tracked: #147)

Verifying i64 inlining *for real* requires a Z3 bitvector solve per
function, which is **slow in aggregate** on large i64-heavy modules — so
`loom optimize` on such a module is bounded-but-slow (each query capped
by `LOOM_Z3_TIMEOUT_MS`, default 5000 ms → conservative revert on
timeout), and the i64 inline *unit tests* are `#[ignore]`'d (they hang
in SMT-formula construction, which the per-query timeout doesn't bound).
**What this release guarantees:** no crash, no stderr flood, sound output
(width-correct verification; conservative revert when a proof is slow or
unprovable). **What it does not yet guarantee:** fast, fully-verified i64
inlining on large modules. That — a cheaper i64 inline-equivalence check
and re-enabling the ignored tests — is tracked in #147. Tune with
`LOOM_Z3_TIMEOUT_MS` (lower = faster, more reverts) and
`LOOM_Z3_MAX_INSTRUCTIONS` for large i64 workloads.

### Fixed

- **#147: Z3 per-query timeout in the translation validator.** The #145
  width fix made the verifier run a real SMT solve on i64 functions
  (previously it panicked during eq-construction and fast-reverted);
  Z3 can hit a slow-solve cliff on i64 bitvector formulas, which made
  the verifier grind. A per-`check()` timeout (`LOOM_Z3_TIMEOUT_MS`,
  default 5000 ms; `0` disables) now bounds every query: a timed-out
  solve returns `Unknown`, which the verifier already treats as
  "cannot prove" → conservative revert (sound — the original function
  is kept). This keeps both the test suite and real i64-heavy modules
  (gale-ffi) fast. The four no-panic `test_inline_i64_*` regression
  tests are bounded by this and run again; the one test asserting
  *inlining* stays `#[ignore]` pending timeout tuning (a revert would
  flake the inlining assertion).

- **#145: i64 `SortDiffers` in `inline_functions` verifier (gale-ffi /
  compiler_builtins).** On i64-heavy modules the Z3 translation
  validator panicked with `SortDiffers { BitVec 64 vs 32 }` (and
  `unwrap()`-on-`None` through other z3 binding sites), reverting
  essentially every function so the inliner was a no-op, and emitting
  21 MB+ of stderr from per-function caught-panic backtraces. Root
  cause: the k-induction symbolic executor
  (`encode_loop_body_for_kinduction`, the loop path these modules hit)
  hardcoded `BitVec32` for uninitialized locals/stack/globals and applied
  **unmatched** binops, so a real i64 value meeting a 32-bit-modeled slot
  tripped a width mismatch deep in z3. Fixes:
  - The dormant `match_bv_widths` helper (added but never wired in by the
    #98/#99 fix) is now applied at **every binop and comparison operand
    site** in both symbolic executors. Sound because a valid wasm binop's
    operands are equal-width by construction — matching only repairs a
    model artifact and never changes a modeled value.
  - The **equivalence checks** (`orig.eq(opt)`, k-induction state
    compares) are *not* width-matched — that could approve a
    non-equivalent transform. Instead they bail to "cannot prove" (a
    conservative revert) on any width mismatch. This soundness boundary —
    match at binops, never at the equivalence — is documented at each
    site.
  - z3-internal panics (always caught and reverted) no longer print: a
    `Once`-installed, islands-race-safe panic filter suppresses
    z3-origin backtraces, and per-function revert logging moves behind
    `LOOM_VERBOSE_REVERTS` (the count still surfaces in `--stats`). This
    removes the 21 MB stderr flood; a reverted run now reports one
    aggregate count.
  - New `test_inline_i64_loop_kinduction_no_panic` regression test
    covering the i64 **loop** path (the prior #98 tests are loopless and
    never exercised k-induction).

## [1.1.1] - 2026-05-22

**Housekeeping + an ægraph commutativity bug fix.** A patch release
clearing the v1.1.0 Track-3 carry-forward and fixing a real
operand-ordering bug that blocked commutative identity folds.

### Fixed

- **ægraph commutativity normalization.** `EGraph::canonicalize_commutative`
  ordered operands purely by union-find class id, so when a constant
  operand happened to be inserted (and numbered) before its variable
  sibling, `Add(0, x)` stayed constant-left and the `(wild, Const)`
  identity rules could not match it. The sort key is now
  `(is_constant, uf-root id)` — constants always move to the right,
  matching every identity rule's LHS shape. The previously `#[ignore]`'d
  `test_commutativity_zero_plus_x_folds` is now a passing positive
  witness; `test_commutativity_idempotent` confirms the new order is
  still a fixpoint.

### Housekeeping (v1.1.0 Track D)

- `Instruction` and `BlockType` now derive `Eq + Hash` (previously
  `PartialEq` only). Lets downstream passes key hash sets/maps on
  instructions structurally instead of via `Debug`-formatted strings.
- `AdapterInfo` and its fields lifted from module-private to
  `pub(crate)` for cross-module reuse.
- `optimize_module` no longer discards `FusedOptimizationStats` or
  silently swallows fused-optimization outcomes: it now logs a
  one-line summary of what the fused passes did on success (positive
  signal they ran) and keeps the non-fatal warning on failure.

### Tests

379 loom-core lib tests pass (was 378 + 1 ignored; the commutativity
test is now un-ignored and green).

### Deferred

- **Track E** — real meld-fused multi-component fixture. `meld` v0.9.0
  is now installed and working, but a fixture that exercises the
  cross-memory adapter passes needs a memory-sharing component pair
  that does not exist ready-made in either repo.
- **Rocq CI** — `Rocq Formal Proofs` stays red pending upstream
  `rules_rocq_rust` PR #34 (`rules_rust` toolchain migration, still
  draft). When it merges, bump the `MODULE.bazel` pin.

## [1.1.0] - 2026-05-20

**ægraph substrate goes production + first mechanized roundtrip
proof.** A minor-version bump: the v1.0.4 ægraph substrate is now a
default-on pipeline pass with cost-driven extraction and a widened
rule set, and the parser/encoder roundtrip proof (#48) gains a real
Rocq scaffold. Byte-neutral on the current corpus — this is an
infrastructure and correctness release, not a size-win release.

### Optimization

- **Track B (#134, re-applied in this release commit): cost-driven
  ægraph extraction.** `egraph::extract()` now finds the union-find
  root of the requested class, scans every class id whose `find()`
  resolves to that root, and emits the representative with the
  lowest *total* encoded-byte cost. New `Op::encoded_byte_cost()`
  returns 1 for opcodes and `1 + LEB128(immediate)` for
  `const` / `local.get`, mirroring wasm-encoder exactly. Subtree
  cost is a HashMap-memoized DP keyed on UF root (the acyclic
  invariant — child id < parent id — is the termination guarantee).
  This closes the v1.0.5 Track 1 substrate gap: the manual UF-root
  scan in `egraph_optimize_body` is deleted, and the call site is
  now just `egraph.extract(root_class)`.

  Process note: PR #134 merged but its `egraph.rs` / `lib.rs` diff
  was silently clobbered when PR #137's rebase resolved conflicts by
  whole-file copy from a pre-#134 branch. The content is re-applied
  in this release commit; 25 egraph tests green.

- **Track C (#137): ægraph rule-set widening.** 11 new `Op`
  variants for i64 (`Add`/`Sub`/`Mul`/`And`/`Or`/`Xor`/`Shl`/
  `ShrS`/`ShrU`/`Eq`/`Eqz`) and 8 new identity rules — i64
  `+0` / `|0` / `&-1` / `*1` plus three shift-by-zero folds. New
  `Op::is_commutative()` + `EGraph::canonicalize_commutative()`
  normalize operand order for the commutative i32/i64 ops so each
  identity rule only needs the `(wild, Const)` form. One test
  (`test_commutativity_zero_plus_x_folds`) is `#[ignore]`'d pending
  insertion-time normalization — a v1.1.1 follow-up.

- **Track F: ægraph pass is default-on.** The pass already ran by
  default mechanically (`should_run` is permissive without
  `--passes`); the stale "opt-in via --passes egraph" comment is
  corrected. Default-on is revert-safe by construction:
  `egraph_optimize_body` splices extraction back only when it is
  strictly shorter than the original tree, so a function is either
  improved or left byte-identical — never regressed.

### Proofs

- **Track A (#135): Path A for #48 — parser/encoder roundtrip
  identity.** Total `Admitted.` count in `proofs/` drops 4 → 2.
  `TermBijection.v` is rewritten from a 42-line placeholder into a
  272-line self-contained file; both `term_conversion_bijection`
  and `term_conversion_bijection_rev` close with `Qed`.
  `StackSignature.v` adds `combined_kind` + `combined_kind_assoc` +
  `compose_kind` + `compose_assoc_kind`, all `Qed` — the kind
  component of composition associativity is closed. `Roundtrip.v`
  lands the `ScopedModule` + LEB128 + section-codec scaffold. The
  two remaining `Admitted.` are the `leb128_roundtrip` general-nat
  induction step and the `StackSignature` dataflow component, both
  documented with proof sketches.

### Measurement

- New `docs/measurements/v1.1.0-corpus-baseline.md`. LOOM produces
  no regression on any corpus fixture (every LOOM Δ% ≤ 0). Per-file
  deltas are unchanged from v1.0.5 — the ægraph pass is byte-neutral
  on the current corpus because these fixtures lack the foldable
  identity patterns the rule set targets; the substrate is wired and
  will produce wins once such patterns appear.
- `measure_corpus.sh` `pct_delta` no longer coerces sentinel
  strings (`error` / `invalid` / `timeout`) to `0`, which had
  fabricated a `-100%` "win" on a failed or timed-out run. Such rows
  now correctly read `n/a`.

### Deferred to v1.1.1

- **Track D — Track-3 housekeeping** (`Instruction` `Eq`/`Hash`,
  `pub(crate)` `AdapterInfo`, surfaced `FusedOptimizationStats`,
  no-silent-swallow in `optimize_fused_module`). Touches every
  fused-optimizer call site; held back to keep the v1.1.0 review
  surface bounded.
- **Track E — real meld-fused multi-component fixture.** Blocked on
  a `meld`-binary permission wall and the absence of a component
  pair with a shared cross-memory shape. Shipped as a documented
  placeholder (`tests/corpus/MELD_FUSED_README.md`); the harness
  carries a `meld_fused` workload slot that stays `n/a` until the
  fixture lands.

## [1.0.5] - 2026-05-19

**Four-track v1.0.4 follow-through.** Each v1.0.4 infrastructure
piece grew a real consumer this release. All four tracks shipped
clean.

### Optimization

- **Track 1 (me): ægraph pipeline integration.** New
  `pub fn egraph_optimize` consumer for the v1.0.4 Track C
  substrate. Walks each function's straight-line maximal
  `(0→1)`-net-stack-effect expression trees, runs them through the
  egraph with `identity_rules()`, picks the smallest representative
  via union-find scan. Opt-in via `--passes egraph`. 4 new tests.
  Works around a substrate gap (extract picks the originally-stored
  node, ignoring union-find merges) by scanning all class ids in
  the same UF root for the shortest extraction; v1.0.6 should move
  this into `egraph::extract` as proper cost-driven extraction.

- **Track 2 (agent, PR #131): #70 six-pass chain composition.**
  Composes the v1.0.4 async-callback adapter detector with `inline_functions`
  + `directize` + `constant_folding` + `eliminate_dead_code` + new
  `forward_global_shim` peephole + `eliminate_dead_stores`. Each
  pass uses its own `verify_or_revert` Z3 gate. ~600 LOC across
  `component_optimizer.rs` and `lib.rs`. 8 new tests. Hand-built P3
  adapter fixture shrinks strictly under the composed chain.

  New peephole `forward_global_shim`: recognizes
  `GlobalSet(idx); GlobalGet(idx)` pairs and removes both when the
  global has exactly one writer in the function.

- **Track 3 (agent, PR #132): #68 Tier-1.1 + Tier-2.2.** Two new
  passes in `fused_optimizer.rs`:
  - `inline_scalar_adapters` slots between `devirtualize_adapters`
    and `eliminate_dead_functions`. Filters `AdapterInfo` to adapters
    with all-scalar params + results and canonical cross-memory-copy
    body shape; replaces body with a direct stack-passing call.
  - `dedupe_function_bodies` groups functions by `(signature, body)`
    hash and redirects calls to the lowest-index representative.
    Conservative: skips exported / imported / start-function bodies.
  ~510 LOC. 6 new tests. Byte-neutral on current corpus (no real
  meld-fused multi-component fixture yet); infrastructure for #68's
  cross-component story.

### Documentation

- **Track 4 (me): #48 prep survey.** New
  `docs/research/v1.0.5/rocq-roundtrip-prep.md` (~700 words).
  Surveys the proofs/ tree's `Admitted` state. Recommends **Path A**
  for v1.1.0 (close #48 properly, ~1400 LOC Rocq + ~150 LOC Rust
  subset-extraction tooling) or **Path B** for v1.0.5 cleanup
  (delete the 3 placeholder Admitteds, signal-noise reduction only).
  Both paths documented with concrete file-by-file steps.

### Tests

+18 new tests (4 Track 1 + 8 Track 2 + 6 Track 3). All 400+
loom-core lib tests pass.

### Strategic moat unchanged

| Workload | LOOM Δ% | wasm-opt Δ% |
|---|---:|---:|
| simple_component | **−18.8%** | wasm-opt errors |
| calc_component | **−11.3%** | wasm-opt errors |
| gale | −4.9% file / −2.0% code | −0.8% file / −2.0% code |

### Honest measurement note

Per-fixture byte deltas re-measured by Track 3 agent: gale −4.9%,
httparse −2.1%, json_lite −3.8%, state_machine −5.9%, calc_component
−11.3%. All deltas come from the existing pipeline; the new passes
are byte-neutral on these non-fused fixtures. They will produce wins
once a real meld-fused multi-component fixture lands (PR-Q extension,
deferred).

### Suspicious observations from Track 3

The Track 3 agent flagged 4 pre-existing issues worth recording (no
fixes attempted):

1. `Instruction` derives `PartialEq` but not `Eq` / `Hash`. Forces
   the dedup pass to hash a Debug-formatted representation rather
   than a structural hash. Adding `Eq + Hash` would let downstream
   passes use proper hash sets keyed on instructions directly.
2. `AdapterInfo` is module-private but `inline_scalar_adapters`
   needs to share the type with the caller. Both should be
   `pub(crate)`-lifted together for future cross-module use.
3. Fused-side stats (`FusedOptimizationStats`) aren't surfaced in
   the CLI `--stats` output.
4. `optimize_fused_module` is invoked unconditionally from
   `optimize_module` and silently swallows errors with `eprintln!`.
   Intentional best-effort model but combined with #3 means no
   positive signal that fused-side passes ran on a given input.

### Deferred to v1.0.6+

- Cost-driven ægraph extraction (move the UF-root scan into
  `egraph::extract()`).
- ægraph rule set widening (i64 ops, commutativity normalization).
- Default-on ægraph pass once corpus measurements show wins.
- Path A for #48 (~1400 LOC Rocq, v1.1.0).
- Real meld-fused multi-component corpus fixture (will surface
  Track 3 byte wins).
- Suspicious observations 1-4 above.

## [1.0.4] - 2026-05-18

**Four-track parallel release with full success.** All four tracks
shipped real work this time (vs v1.0.3 where Track 3 died). Two
tracks by me (#70 async-adapter, verifier table-resolver retry),
two by agents (ægraph rewrite engine, island-model parallel
optimization). Plus a new-issues triage sweep that found zero new
issues since v1.0.3 (the bar to close).

### Optimization

- **#70 / Track A — async-callback adapter pass** (PR #125). New
  Phase 4 in the component pipeline. Detects the meld P3 async-callback
  adapter shape and folds the discriminant test + slow-path branch
  when EXIT_OK is statically true. Three safety guards: no `Unknown`
  in module, local-read-count = 1, `I32Const == 0`. Per-fold
  encode + wasm-tools validate with revert on mismatch. 4 new tests.
  ~460 LOC. First piece of the six-pass chain from the v1.0.3 roadmap
  (detect + fold the discriminant pattern). Steps 2-6 — inline,
  directize, constant-fold, forward task.return shim, DCE start_task
  init — are infrastructure that already exists in the pipeline.
  Composing them on the post-detection IR is v1.0.5+ work.

- **#71 / Track D — island-model parallel optimization** (PR #128).
  New `loom-core/src/islands.rs` (~580 LOC) + CLI `--islands N` flag.
  Runs N IslandConfigs concurrently via rayon. Each independently
  passes the existing Z3 + stack validation gates. Picks
  `min_by_key(encoded_size)` with deterministic name lex tie-break.
  Parallelism confirmed by timing: N=4 takes 1.4× wall time for 4×
  serial work. On gale all 4 default configs converge to 1846 bytes
  (a fixed-point after v0.7.0+ pipeline hardening — the safety net
  is in place for future passes that might re-introduce
  ordering-dependent regressions). 6 new tests.

### Verifier

- **Track B — element-section table resolver in Z3** (PR #126).
  Drops directize's Z3 bypass from v1.0.2. The verifier now resolves
  `i32.const N; call_indirect (type T)` to the same
  `pure_call_<F>(args)` Z3 expression PR-K3 uses for direct
  `call F` — so `call_indirect → call F` proves equivalent under
  congruence closure. Changes:
  - `VerificationSignatureContext` gains a `table_resolver: HashMap<(u32, u32), u32>`
    field, populated via `crate::optimize::build_table_resolver`.
  - New `resolve_indirect_call(table_idx, slot, expected_type)` helper.
  - The CallIndirect encoder checks `BV::as_u64()` for concreteness;
    if concrete AND resolved AND signature matches, encodes the result
    as `pure_call_<F>(args)` and skips the global/memory havoc.
  - `directize()` reconstructs `TranslationValidator::new_with_context`
    with the populated sig context. Z3 verification is BACK; the
    structural guards remain as defense-in-depth.

  All 3 existing directize tests pass with Z3 ACTIVE.

### ægraph

- **Track C — rewrite engine + 3 identity rules** (PR #127). Builds
  on the v1.0.3 substrate. Adds:
  - `EGraph::union(a, b)` + `rebuild()` for congruence-closure
    propagation. Fixpoint bounded by equivalence-class count.
  - `Pattern` enum + `Rule` struct describing the LHS pattern and
    the RHS instantiation. Wildcards via `Pattern::Wild`.
  - `apply_rules` + `saturate_with_rules` driving the iterative
    pattern-match-and-union.
  - Three hand-proven rules: `x + 0 == x`, `x * 1 == x`,
    `x & -1 == x`.
  - 7 new tests (14 total egraph tests, all pass).

  Still library-only — no pipeline integration. v1.0.5 next: cost-model
  extraction, more rules (commutativity normalization, i64 set, power-of-2
  shifts), then pipeline gating behind a CLI flag once corpus measurements
  confirm wins.

### Issue triage

- **Subagent sweep**: zero new GitHub issues since the v1.0.3 triage.
  Open set is still `{#48, #68, #70, #71, #72, #73, #74}`. The only
  post-cutoff filing (#98 Z3 SortDiffers panic on i64-heavy wasm) was
  already shipped fixed in v0.6.0 via PRs #99/#100.

### Tests

+20 new tests across the four tracks. All loom-core lib tests pass
(380+ total).

### Strategic moat unchanged

| Workload | LOOM Δ% | wasm-opt Δ% |
|---|---:|---:|
| simple_component | **−18.8%** | wasm-opt errors |
| calc_component | **−11.3%** | wasm-opt errors |
| gale | −4.9% file / −2.0% code | −0.8% file / −2.0% code |

### Honest measurement note

Code-section bytes UNCHANGED on the current corpus. The four tracks
ship infrastructure (async-adapter, verifier teaching, ægraph engine,
island parallelism) — none of which surface byte deltas on the existing
fixtures. v1.0.5+ will ship the consumers: ægraph pipeline integration,
the async-adapter six-pass chain, and corpus extensions targeting the
specific shapes #70/#71 are designed for.

### Still deferred to v1.0.5+

- ægraph pipeline integration + cost-driven extraction + more rules.
- The full six-pass chain composition from #70 (inline, directize,
  const-fold, forward, DCE on the post-detection IR).
- KEEP issues from the roadmap: #48, #68 (Tier-1.1 + 2.2).
- 9 pre-existing rivet schema-fit errors (SG decomposition, CP link
  types).

## [1.0.3] - 2026-05-17

**Five parallel tracks release.** Four agent worktrees + one
direct-work track addressing the v1.0.2 deferred-list. Three
tracks shipped real work; one track's agent died and was deferred
to v1.0.4.

### Tracks landed

- **Track 1 (PR-Q): real corpus fixtures.** Third attempt after
  two prior agent stalls. This attempt used NO external crate
  dependencies — locally-authored 749 LOC of Rust source across
  three fixtures (httparse / json_lite / state_machine), each
  built to wasm32-unknown-unknown and committed as 4.7 KB / 3.5
  KB / 1.7 KB `.wasm` files under `tests/corpus/`. Each validates
  via `wasm-tools validate`. Three of the previously-`n/a` rows
  in the measurement harness now have real numbers.

- **Track 2 (PR-egraph): ægraph MVP.** Acyclic Cranelift-style
  e-graph substrate at `loom-core/src/egraph.rs` (~432 LOC + 7
  tests). Hash-consing, acyclic invariant, basic extraction. No
  rewrite engine yet — the substrate is in place for future PRs
  to add union-find driven rewrites with per-rule Z3 proofs.

- **Track 4 (safety-goals): close all 4 remaining lifecycle gaps.**
  Added 4 safety-context artifacts (SC-CTXT-2..5) and 3 new
  safety-solution artifacts (SOL-6..8). `rivet validate` no
  longer reports a "Lifecycle coverage gaps" section. The 9
  remaining errors are pre-existing schema-fit issues (SG
  decomposition + CP link types) unrelated to this PR.

- **Track 5 (issue triage + roadmap): 11 open issues classified.**
  4 CLOSE (already shipped: #45 Rocq foundation, #47 compose
  associativity proof, #50 ISLE rule verification; duplicate:
  #75); 4 KEEP with roadmap entries (#48, #68, #70, #71); 3
  DEFER (#72, #73, #74). Roadmap at
  `docs/research/v1.0.3/issue-roadmap.md` (~2200 words).

### Track deferred to v1.0.4

- **Track 3 (verifier table-resolver teaching).** Agent died with
  no work product. The directize Z3 bypass stays in place for
  v1.0.3 (structural guards still imply soundness).

### Issues closed via this release

- #45 (Rocq foundation) — proofs/ tree complete; TEST-ROCQ-PROOFS
  runs them in CI.
- #47 (StackSignature::compose associativity) — 23 Qed's, 0
  Admitted's in proofs/rust_verified/stack_signature_proofs.v.
- #50 (Crocus-style ISLE rule verification) — loom-core/src/verify_rules.rs
  has been Crocus-shaped since day 1.
- #75 (P3 async callback trampolines) — duplicate of #70.

### Lifecycle coverage progress across the v1.x arc

| Release | Gaps |
|---|---:|
| v1.0.0 | 12 |
| v1.0.1 | 9 |
| v1.0.2 | 4 |
| **v1.0.3** | **0 gaps** (9 pre-existing schema errors remain) |

### Tests

ægraph MVP adds 7 tests. Track 1 adds 3 corpus fixtures the harness
can measure. All 335+ existing loom-core lib tests continue to pass.

### Strategic moat unchanged

| Workload | LOOM Δ% | wasm-opt Δ% |
|---|---:|---:|
| simple_component | **−18.8%** | wasm-opt errors |
| calc_component | **−11.3%** | wasm-opt errors |
| gale | −4.9% file / −2.0% code | −0.8% file / −2.0% code |

### Still deferred to v1.0.4+

- Track 3: verifier table-resolver teaching (lets directize use Z3).
- ægraph rewrite engine (Track 2 shipped only the substrate).
- KEEP issues from the roadmap: #48, #68 (Tier-1.1 + 2.2), #70, #71.
- Schema-fit cleanup for the 9 pre-existing `rivet validate` errors
  (SG decomposition link types, CP link-type declarations).

## [1.0.2] - 2026-05-16

**Infrastructure-completion release.** Three tracks of focused
direct work to close the v1.0.0 deferred-list gaps. No agents
(prior session ran into too many stalls). Honest measurement note:
new passes don't fire on the current corpus — wins are coverage
and soundness, not bytes. Real byte gains will surface once PR-Q
(real corpus fixtures) lands.

### Optimization

- **PR-C (Track A): directize MVP — `call_indirect` → `Call`.**
  The directize implementation existed in `loom-core/src/lib.rs`
  since v1.0.0 (silently merged with PR-K3) but was never wired
  into the CLI pipeline. v1.0.2 wires it as a CLI pass between
  `precompute` and `inline`. The pass folds
  `i32.const N; call_indirect (type T)` → `Call(F)` when:
  - No function in the module contains an `Unknown` instruction
    (rules out table.set/.fill/.copy/.init/.grow which all parse
    to `Unknown` today). Conservative module-wide gate.
  - The element section assigns slot N of the table to function F
    via a constant `i32.const` offset (the resolver in
    `build_table_resolver` covers active segments only).
  - F's signature is byte-identical to the call_indirect's
    declared `type_idx`.

  **Z3 verification intentionally bypassed.** The verifier encodes
  `call_indirect(N)` and `call F` as INDEPENDENT uninterpreted
  functions; congruence cannot prove them equal without teaching
  the verifier about the table resolver. Directize's three
  structural guards above imply soundness without Z3 (table is
  immutable + slot resolves to a unique F + signature matches).
  The stack validator runs as defense-in-depth. This is the
  cleanest way to ship directize today; a future PR can wire the
  resolver into the verifier for full Z3 coverage.

- **PR-L3 (Track B): 4 power-of-2 mul → shl rules in peephole_synth.**
  - `x * 128 → x << 7`  (saves 1 byte: LEB128(128)=2 vs LEB128(7)=1)
  - `x * 1024 → x << 10` (1 byte)
  - `x * 65536 → x << 16` (2 bytes)
  - `x * 2^20 → x << 20` (2 bytes)

  We only ship rules where the shift-amount LEB128 is shorter than
  the power-of-two's LEB128 — i.e., for `k >= 7`. Below that the
  rewrite is byte-neutral (both LEB128 encodings are 1 byte) and
  shipping it would just be canonicalization noise.

### Traceability

- **Track C: rivet design-decision gap cleanup.** Authored 5 new
  `DD-*` artifacts in `safety/requirements/design-decisions.yaml`:
  - DD-13 — Explicit error handling (REQ-3, REQ-5)
  - DD-14 — Validator-driven output correctness (REQ-12, REQ-13)
  - DD-15 — Fuzzing via cargo-fuzz (REQ-16)
  - DD-16 — Meld/Kiln ABI compatibility (REQ-17)
  - DD-17 — wasm32-wasip2 as canonical build target (REQ-18)

  **Lifecycle coverage gaps: 9 → 4** (per `rivet validate`). The
  remaining 4 are safety-goal gaps (`SG-3..6` needing
  `safety-context` / `safety-solution`), orthogonal to the
  design-decision cleanup.

### Lifecycle coverage progress across the v1.x arc

| Release | Gaps |
|---|---|
| v1.0.0 | 12 |
| v1.0.1 (verification.yaml) | 9 |
| **v1.0.2 (5 new DDs)** | **4** |

Closing the remaining 4 safety-goal gaps is a v1.0.3+ project that
needs to author `safety-context` and `safety-solution` artifacts
(different artifact types).

### Tests

- **+7 new tests**: 3 directize (positive + non-const + out-of-range)
  + 4 power-of-2 (3 positive shifts + 1 negative non-power-of-2).
- All 8 (+ existing 1) peephole_synth tests pass. All 3 directize
  tests pass.

### Honest measurement note

Re-ran `scripts/measure_corpus.sh` on the corpus. **Code-section
bytes are unchanged from v1.0.1 / v1.0.0.** Directize gates off the
calculator components because they contain `Unknown` instructions
(table mutation in the source); the gale corpus is too small to
have power-of-2 multipliers in our shipped range. The new
infrastructure is correct and tested; byte wins compound once the
corpus grows (PR-Q deferred). The strategic moat on small
adapter-heavy components (PR-M, v0.8.0) — `-18.8%` and `-11.3%` —
is unchanged.

### Still deferred

- **PR-Q: real corpus fixtures** (httparse, nom_numbers, etc.).
  Both prior agent attempts stalled. Defer to v1.0.3.
- Cranelift-style acyclic ægraph mid-end.
- Verifier-side teaching of the table resolver (would let directize
  use Z3 instead of structural guards).
- Pure-arithmetic-expression arms in canonicalize.
- 4 remaining safety-goal lifecycle gaps (SG-3..6).

## [1.0.1] - 2026-05-16

**Verification gate release.** Imports spar's pattern
(commit ba329f3d) of making rivet artifacts EXECUTABLE rather
than purely descriptive. Every requirement REQ-1 through REQ-18
now has at least one `TEST-*` feature artifact with
`fields.method: automated-test` and `fields.steps[].run` shell
commands, linked via `satisfies`.

### Added

- **`safety/requirements/verification.yaml`** (16 TEST-* artifacts).
  Each is `type: feature` with executable steps that the
  Verification Gate CI job runs. Coverage:
  - TEST-Z3-VERIFICATION-CORE → REQ-1, REQ-6
  - TEST-IPA-FUNCTION-SUMMARIES → REQ-1, REQ-4
  - TEST-CSE-SAFETY-GUARDS → REQ-2, REQ-3, REQ-4, REQ-5
  - TEST-CSE-CROSS-CALL-DEDUP → REQ-1, REQ-3
  - TEST-ROCQ-PROOFS → REQ-7
  - TEST-SELF-OPTIMIZATION → REQ-8
  - TEST-WASM-SPEC-COVERAGE → REQ-9
  - TEST-CLI-PIPELINE → REQ-10
  - TEST-COMPONENT-OPTIMIZER → REQ-11
  - TEST-VALID-WASM-OUTPUT → REQ-12, REQ-13
  - TEST-STACK-VALIDATION → REQ-13
  - TEST-DETERMINISTIC-OUTPUT → REQ-14
  - TEST-CORPUS-HARNESS → REQ-15
  - TEST-FUZZING-SMOKE → REQ-16
  - TEST-ABI-COMPATIBILITY → REQ-17
  - TEST-WASM-BUILD-TARGET → REQ-18

- **`tools/run_verification.py`** — ported from spar. Executes every
  `type: feature` artifact's `fields.steps[].run` commands. Reads
  artifacts via `rivet list --filter <sexp>` + `rivet get`, runs
  each step under `bash -c`, writes a `verification-results.json`
  summary with passed/failed/skipped lists.

- **`tools/post_verification_comment.py`** — ported from spar.
  Upserts a single marker-tagged PR comment showing N/M passed,
  per-artifact pass/fail table, and a `<details>` block of failed
  IDs. Finds the marker via `gh api` and PATCHes the body; creates
  a new comment only on first run.

- **`.github/workflows/verification-gate.yml`** — new CI job on PRs.
  Installs rivet at the pinned `b7a17bef` commit (v0.7.0 — first
  release that ships `rivet list --filter <sexp>`). Default filter:
  `(and (= type "feature") (matches id "^TEST-"))`. Per-PR override
  via `Verify-Filter:` line in the PR body. 30-minute timeout.

### Coverage improvement

- **Lifecycle coverage gaps: 12 → 9** (per `rivet validate`).
  Closes all "missing: feature" gaps for REQ-2, REQ-3, REQ-12,
  REQ-13, REQ-14, REQ-17. Remaining 9 are pre-existing
  `design-decision` / `safety-context` / `safety-solution` gaps
  (separate cleanup).

### Cross-project pattern

This is the second pulseengine project (after spar) to adopt the
executable-rivet-artifacts pattern. The same tooling will work
for kiln, meld, witness, and gale once their requirement sets
are similarly mapped.

## [1.0.0] - 2026-05-15

**v1.0.0 — verifier-completion release.** Lifts the verifier-side
blocker that kept cross-call CSE dedup dormant for two releases,
adds the size-threshold fallback that unblocks LOOM on large
bodies, ships a corpus-wide cargo bench, and pins the wasm-opt
comparison version. Three of the five planned tracks landed
(A: verifier, B: size-threshold, E: bench). Track C (directize)
and Track D (real corpus fixtures) were deferred when their
agents stalled.

### Verifier (unblocks dormant infrastructure)

- **PR-K3 (#115, Track A): model pure+no-trap `Call` as
  uninterpreted function for Z3 congruence.** The Z3 translation
  validator modeled every `Instruction::Call` as a fresh
  `BV::new_const`, so two identical pure helper calls produced
  INDEPENDENT symbolic constants — Z3 found counter-examples for
  every CSE dedup attempt, which `verify_or_revert` dutifully
  reverted. PR-K3 encodes pure+no-trap+single-result callees as
  `pure_call_<idx>(args)` via `FuncDecl::apply`; Z3's congruence
  closure proves two identical such expressions equal. Combined
  with passing the sig context through CSE's `TranslationValidator`,
  the v0.8.0 PR-K + v0.9.0 PR-K2 cross-call dedup feature now
  actually fires.

- **PR-K3.2 (#115, Track B): size-threshold fallback on Z3
  invocation.** The per-function Z3 validator scales poorly on
  large bodies (>60 min on the meld-fused 2.3 MB calculator
  core). Bodies above `LOOM_Z3_MAX_INSTRUCTIONS` (default 2000,
  env-overridable) skip Z3 and rely on the stack validator that
  every pass already runs. Conservative-over-fast in the opposite
  direction: we ship a result we couldn't deeply verify rather
  than fail to ship at all on real workloads. Per-pass
  `<pass>/z3-size-skipped` stat records when the gate fires.

### Measurement (closing the loop)

- **PR-bench (#116, Track E): criterion-based corpus baseline +
  wasm-opt version pinning.** New `loom-testing/benches/corpus_baseline.rs`
  (~870 LOC) replicates `scripts/measure_corpus.sh` as a cargo
  bench. Output to stdout + versioned report file. wasm-opt
  version pin at `scripts/wasm-opt.pinned` (currently
  `version_116`); bench startup compares installed vs pinned,
  prints non-fatal warning on mismatch, marks columns `n/a` if
  wasm-opt absent.

### Tests

- Five CSE tests now pass (was 3 pass + 2 ignored since v0.9.0):
  - `test_cse_dedupes_repeated_pure_calls`
  - `test_cse_dedupes_pure_clamp_calls_via_span_replacement`
  - plus the three safety tests (impure / may-trap / different-args)
- All 10 `summary::` IPA tests continue to pass.
- 330+ loom-core lib tests pass.

### Deferred from v1.0.0 sprint

- **PR-C (Track C): `directize` MVP.** Agent stalled. Defer to v1.0.1.
- **PR-Q (Track D): real corpus fixtures.** Agent stalled (couldn't
  build httparse / nom_numbers / etc. in time budget). Defer to v1.0.1.
  The harness honest-marks them `n/a` today.

### Deferred to future (still tracked)

- PR-L3: power-of-2 mul/div → shift rules.
- Pure-arithmetic-expression arms in canonicalize (broader
  `if/else → select`).
- Cranelift-style acyclic ægraph mid-end.
- Z3 verifier completeness (full exit-state equivalence,
  BrTable path predicates, float `rustc_apfloat`).

### What v1.0.0 means

v1.0.0 marks the point where LOOM's cross-call optimization
infrastructure is **end-to-end functional**: recognition (PR-K),
replacement (PR-K2), and verification (PR-K3) all in place.
Combined with the measurement harness (PR-P, PR-R, PR-bench),
LOOM ships its first release where the optimization-vs-baseline
story is fully measurable and the strategic moat (Component-Model
adapter specialization) is empirically validated against
wasm-opt -O3 on multiple workloads.

## [0.9.0] - 2026-05-14

**Measurement and harvest release.** First objective measurements of
LOOM against wasm-opt -O3 across multiple workloads, plus harvesting
of v0.8.0's infrastructure into concrete wins on component-shaped
fixtures. Three PRs landed in parallel via worktree-isolated agents
(K2 = CSE span-replacement infrastructure + verifier-gap finding,
L2 = peephole rule set growth + missing pipeline wiring, P = corpus
harness + measurement report).

### Measurement (finally)

The first corpus-wide measurement harness (PR-P) reveals where
v0.8.0's infrastructure actually pays off:

| Workload | Baseline | LOOM | wasm-opt -O3 | LOOM Δ% | wasm-opt Δ% |
|---|---:|---:|---:|---:|---:|
| gale | 1,941 | 1,846 | 1,925 | **−4.9%** | −0.8% |
| calculator_root | 2,337,724 | 2,327,794 | (errors) | −0.4% | n/a |
| simple_component | 261 | 212 | (errors) | **−18.8%** | n/a |
| calc_component | 442 | 392 | (errors) | **−11.3%** | n/a |

**Two strategic facts established:**
1. LOOM beats wasm-opt -O3 on gale by 4.1 points at total-file
   level. First measured workload where LOOM dominates.
2. PR-M (v0.8.0 component adapter specialization) delivers −11% to
   −19% on small adapter-heavy components. The percentage dilutes
   on large components because most bytes are core code. The
   strategic moat is real: wasm-opt cannot process Component-Model
   components at all (errors out on every one).

### Optimization

- **PR-L2 (#112): grow Souper rule set to 12 identities + wire into
  pipeline.** PR-L (v0.8.0) shipped the module but DID NOT register
  the pass with the CLI optimizer — discovered during measurement
  via the new `--stats` per-pass breakdown. PR-L2 fixes the wiring
  and adds 9 new rules (i32.mul·1, i32.sub-0, three shift-by-zero
  variants, four i64 identities), each with documented one-line
  algebraic proof. 24 tests pass (was 6).

- **PR-K2 (#111): span-based CSE replacement infrastructure +
  verifier-gap finding.** PR-K (v0.8.0) recognized pure+no-trap
  Call expressions in CSE but couldn't replace them because the
  existing replacement loop only handled single-instruction Const
  exprs. PR-K2 implements `CSEAction::ReplaceSpanWithLoad` with
  five defense-in-depth gates (single-instruction args, span-length
  invariant, occupied-bitmap overlap rejection, no-set-between-calls
  hazard check, cost gate). **Critical finding**: the Z3
  translation validator models every `Instruction::Call` as a fresh
  symbolic constant, so it rejects every CSE dedup with a
  counterexample. Per LOOM's proof-first policy, the tests stay
  `#[ignore]`'d until PR-K3 fixes the verifier to model pure+no-trap
  calls as uninterpreted-function applications `f(args)`.

### Infrastructure

- **PR-P (#110): corpus-wide measurement harness.** New
  `scripts/measure_corpus.sh` + `docs/measurements/v0.9.0-corpus-baseline.md`.
  Runs LOOM and wasm-opt -O3 across configured fixtures, validates
  every output via wasm-tools, hard-errors on invalid wasm, emits
  a markdown delta table per release. The harness flagged a +45.6%
  regression on gale during initial validation — investigation
  showed the cause was the `--attestation true` default embedding
  a ~980-byte security custom section. The harness now passes
  `--attestation false` for measurement runs so the byte-delta
  column reflects optimization quality, not security overhead.

### Tests

- **+42 tests** across the three PRs: PR-L2 (+18 fire/negative
  pairs), PR-K2 (+1 ignored, +1 reframed), PR-P (harness produces
  validation-or-fail results per workload).

### Deferred to v1.0.0

- **PR-K3 (verifier-side)**: model pure+no-trap `Call` in
  `verify.rs` as uninterpreted-function applications. Unblocks
  PR-K2's tests and the entire cross-call dedup feature.
- **PR-L3**: power-of-2 mul/div → shift rules (needs overflow-guard
  reasoning for signed div).
- **PR-Q**: land a real corpus (httparse, nom_numbers, state_machine,
  json_lite, loom-self-build) under `tests/corpus/`. The harness
  is ready; it just marks them `n/a` today.
- Pure-arithmetic-expression arms in canonicalize (broader
  `if/else → select`).
- Cranelift-style acyclic ægraph mid-end.

## [0.8.0] - 2026-05-14

Cross-call optimization release. Four PRs landed in parallel via
worktree-isolated agents — three completed by agents, one rescued
from an agent timeout. Two PRs build directly on PR-F's function-
summary IPA (PR-J extends the pure-call-drop fold to N args; PR-K
wires Call recognition into CSE), one ships the harness for
algorithmic-solver-driven optimization (PR-L), and one delivers
LOOM's first concrete win on post-meld component output (PR-M).

### Optimization

- **PR-J (#105): arg-aware pure-call-drop fold.** Extends PR-F
  (v0.7.0). v0.7.0's vacuum peephole only folded ZERO-arg
  \`Call f; Drop\` pairs because removing a Call without removing
  its arg-pushers would leave dangling values on the stack. PR-J
  lifts that restriction when the N preceding instructions are
  themselves all pure pushers — N pure pushers contribute exactly
  N values and nothing observable; removing them alongside the
  Call+Drop preserves stack balance and observable behavior. A
  pure pusher's signature is (consumes 0, produces 1), so this
  is sound by stack-effect arithmetic.

- **PR-K (#106): CSE cross-call dedup recognition (INFRASTRUCTURE).**
  Adds \`Expr::Call { func_idx, args }\` to the CSE expression
  model. The CSE scan loop now recognizes pure + no-trap +
  single-result calls as deterministic values of their args,
  hashing and cost-gating them alongside arithmetic subtrees.
  The REPLACEMENT side (turning a duplicate call site into a
  \`local.get\`) requires span-based substitution and is deferred
  to a follow-up PR-K2. This PR ships the recognition + the
  three safety guarantees (impure / may-trap / different-args
  must NOT dedupe).

- **PR-L (#107): Souper-shaped peephole synthesis MVP.** Minimal
  first cut of the algorithmic-solver direction from
  \`docs/research/v0.7.0/algorithmic-solver-feasibility.md\`. New
  module \`loom-core/src/peephole_synth.rs\` with the harness +
  three hand-curated right-identity rules with documented
  algebraic proofs: x+0=x, x|0=x, x&(-1)=x. Iterate-to-fixpoint
  linear scan with stack-validation safety net. A follow-up
  PR-L2 adds the startup-time Z3 candidate-admission gate once
  the rule set grows past hand-audit size.

- **PR-M (#108): Component-Model adapter specialization.** LOOM's
  first concrete win on post-\`meld\`-fusion output. wasm-opt
  operates on core wasm and cannot see adapter residue at all;
  this is LOOM's strategic moat. New \`specialize_adapters\` pass
  (Phase 3 of the component pipeline) folds canon lift/lower
  trampolines: empty blocks with identity signatures get
  unwrapped. Two-layer revert safety net (encoder+validator
  check after fold; \`is_block_safe_to_eliminate\` requires
  byte-identical types).

### Tests

- New tests across the four PRs: PR-J (+4), PR-K (+3 pass + 1
  ignored for PR-K2), PR-L (+6), PR-M (+8). 308+ loom-core lib
  tests pass.

### Infrastructure

- **Worktree-isolated agent parallelism**. The v0.8.0 sprint
  validated parallel PR development using \`git worktree\` —
  each agent in its own working directory + target/ cache. PR-M
  recovered from an agent stream timeout (497 LOC + 8 tests
  intact in worktree); rescue time was under 10 minutes. Without
  worktrees, concurrent \`cargo build\` runs would have clobbered
  each other's target/ caches.

### Soundness reasoning

Every PR explicitly enumerates the safety conditions it relies
on:
- PR-J: stack-effect arithmetic (pure pusher = consumes 0,
  produces 1).
- PR-K: IPA correctness (pure ∧ no-trap ∧ args-determinate).
- PR-L: algebraic identity proofs documented per-candidate.
- PR-M: byte-identical block type, empty body, two-layer
  revert.

### Measurement

No measurable change on gale_in_baseline (still 795 B / -1.97%
from v0.7.0). Gale's wasm doesn't have the patterns these passes
target (no pure-call-drop chains, no duplicated pure calls, no
trivial arithmetic identities, no component adapters). This
release is INFRASTRUCTURE — the wins compound when applied to
component-shaped workloads (calculator-class) and to hand-written
wasm that hasn't already been folded by an upstream compiler.

### Deferred to v0.9.0

- **PR-K2**: span-based CSE replacement (the replacement half
  of cross-call dedup).
- **PR-L2**: Z3 startup-time candidate admission gate for
  peephole synthesis.
- **PR-N**: Verus-clause ingestion MVP per the gale deep-scan
  shortlist (10 ranked clauses with file:line citations).
- **PR-O**: Cranelift-style acyclic ægraph mid-end (from the
  optimization-methods survey).

## [0.7.0] - 2026-05-13

Infrastructure-and-cleanup release. Closes the trivial pipeline-order
gap in v0.6.0's vacuum, lands function-summary interprocedural
analysis (IPA) as the foundation for cross-call optimization, and
adds verification-aware canonicalization as the IR-normalization
substrate that downstream passes (and the Z3 verifier) compose
better against.

### Optimization

- **Pipeline order fix: `vacuum-final` step** (PR-E, #101). v0.6.0's
  PR #99 added a `pure_push;Drop` peephole to `vacuum`, but vacuum
  ran BEFORE `dead-stores`/`dead-locals` in the pipeline — so the
  const+drop pairs those passes create were never folded. Added a
  second `vacuum-final` sweep after the dead-* passes. **Measured on
  gale_in_baseline (1.9 KB Verus-verified kernel FFI): code section
  811 B (baseline) → 795 B (v0.7.0), -1.97% net.** Compared to v0.5.0's
  +6.3% regression, that's a 6.7-point swing on real kernel-scheduler
  code, with a 30-LOC change.

- **Function-summary interprocedural analysis (IPA)** (PR-F, #102).
  New module `loom-core/src/summary.rs` (~250 LOC). Computes
  per-function `is_pure` / `is_no_trap` summaries via
  optimistic-then-demote fixpoint over the call graph. `CallIndirect`
  and unsupported instructions conservatively mark caller impure +
  may-trap. Mutual recursion converges naturally. Vacuum's
  `peephole_const_drop` extended to fold `Call f; Drop` for pure +
  no-trap + zero-arg + single-result helpers — the safe minimum. No
  measurable change on gale (no zero-arg drops there); infrastructure
  for future CSE cross-call dedup and DCE-on-pure-calls.

- **Verification-aware canonicalization pass** (PR-G, #103). Two
  rewrites:
  - `if/else → select` for single-value if/else whose both arms are
    each one pure pusher. Wasm's `select` is path-INSENSITIVE, which
    makes every downstream pass and the Z3 verifier reason about it
    without branch analysis. Restricted to pure-pusher arms (constants,
    `local.get`, `global.get`) because `select` evaluates both arms
    eagerly — a trapping or side-effecting arm would change behavior.
  - `local.set X; local.get X → local.tee X` peephole. Equivalent
    stack effect, saves 2 bytes per occurrence. Index must match
    exactly. Safe regardless of context.
  Wired in early (right after `constant-folding`, before `cse`) so
  the rest of the pipeline sees canonical forms.

### Tests

- New tests across PR-E, PR-F, PR-G (288+ loom-core lib tests pass).
- Soundness regression test pinning the v0.4.0-era store-hoist
  invariant (`test_null_check_before_store_preserved_through_optimization`):
  runs the full v0.7.0 pipeline on the gale `sem_count_take` shape
  and asserts `i32.eqz` precedes `i32.store`.

### Research

Four v0.7.0-planning research documents land alongside the code:

- `docs/research/v0.7.0/issue-triage-68-75.md` — verdicts on #68-#75
  (notably: #69 is a merged PR not an issue; #68 is ~40% already
  shipped in `fused_optimizer.rs`; #75 duplicates #70).
- `docs/research/v0.7.0/optimization-methods-survey.md` — 13-family
  compiler-optimization survey with verdicts for v0.7.0/v0.8.0.
  Recommended order: function-summary IPA (this release), verification-
  aware canonicalization (this release), Souper-style verified peephole
  synthesis, Component-Model adapter specialization, ægraph mid-end
  (deferred to v0.8.0).
- `docs/research/v0.7.0/gale-deep-scan.md` — gale-specific opportunity
  catalog with file:line citations and a 10-clause Verus axiom
  ingestion shortlist.
- `docs/research/v0.7.0/algorithmic-solver-feasibility.md` — Souper-
  shaped SMT-driven peephole synthesis recommended for v0.7.0+,
  4-5 weeks, ~1500 LOC.

### Deferred to v0.8.0

- Souper-shaped SMT-driven peephole synthesis.
- Arg-aware extension of the pure-call-drop fold (pop N preceding
  pure pushers when arg-count is N).
- Pure-arithmetic-expression arms in canonicalize (broader if/select).
- CSE cross-call dedup using summaries.
- DCE on pure calls with unused results.
- Cranelift-style acyclic ægraph mid-end.

## [0.6.0] - 2026-05-11

This release is driven entirely by real-world findings on production
gale code (Verus-verified kernel-scheduler FFI wasm): closing v0.5.0's
+6.3% CSE size regression, lifting two early-exit guards that made
LOOM a no-op on kernel-style code, and fixing a Z3 panic that blocked
the inline pass on i64-heavy modules. Net effect on the gale_ffi
fixture: code section -0.86% (was +6.3% in v0.5.0). Net effect on
a 2.3 MB calculator.wasm component: -0.4% from the new dead-store
pass alone.

### Optimizer correctness (Z3 / inline)

- **Closed `inline_functions` Z3 SortDiffers panic on i64-heavy wasm**
  (PR-D, closes #98). The verifier's symbolic-locals initialization
  defaulted to 32-bit width regardless of declared type at three
  sites; the gale-ffi crate (u64-packed FFI returns) crashed every
  inline attempt with `SortDiffers { left: BitVec(64), right: BitVec(32) }`.
  Fix: new helpers `local_type_at` + `bv_width_for_value_type`
  resolve param/local types correctly at each extension site.
  Defensive `match_bv_widths` zero-extend helper added for future
  binop-site backstop.

### Optimizer code size on real workloads

- **CSE cost gate eliminates the gale +6.3% regression** (PR-A).
  v0.5.0's enhanced CSE deduplicated every duplicate expression
  including 1-2 byte constants. Replacing `i32.const -EINVAL`
  (2 bytes) with `local.tee N / local.get N` (4 bytes) plus a new
  local declaration was unconditionally a size regression.
  New `Expr::worth_dedup(occurrences)` predicate estimates net byte
  savings via the formula `net = (N-1)·(cost-2) - 4` and skips when
  non-positive. Gale code section: 862 → 808 bytes.

- **`eliminate_dead_locals` pass** (PR-B): drops locals declared by
  a function but never read by any `LocalGet` anywhere in the
  function body. Targets the gale "default-then-override" pattern
  (rustc materializes an EINVAL default that every reachable path
  overwrites). The rule is path-INSENSITIVE — sound regardless of
  BrIf/BrTable/early-Return control flow — so the pass DOES NOT
  need the `has_dataflow_unsafe_control_flow` guard that previously
  made `simplify_locals` and `coalesce_locals` no-ops on every
  kernel-style function. Gale code section: 808 → 804 bytes.
  Asymmetric write neutralization: `LocalSet → Drop` preserves
  `[T] → []`; `LocalTee → removed` lets `[T] → [T]` pass through.

- **`eliminate_dead_stores` pass with full backward liveness** (PR-C):
  per-position dead-store elimination via backward liveness walk
  over the structured wasm instruction tree. Handles Block/If
  precisely (`live-before-if = live-in-then ∪ live-in-else`), Br/
  BrIf/BrTable via label-stack indexing, Return/Unreachable as
  no-continuation. Loop bodies use a conservative approximation
  (everything read anywhere in the body is live throughout) — sound
  but imprecise inside loops; loop fixpoint precision is a follow-up.
  Net effect on calculator.wasm: -0.4% from this pass alone (~10 KB
  on a 2.3 MB component).

### Cleanup follow-ups

- **`vacuum` const+drop peephole** (PR-D). PR-B/PR-C neutralize
  dead `LocalSet idx` to `Drop`, leaving the value-pusher
  immediately followed by Drop. New `peephole_const_drop` folds
  `pure_push;Drop` pairs (constants, LocalGet, GlobalGet), recursing
  into Block/Loop/If bodies. NOT folded: memory loads, calls,
  anything that can trap — discarding the result does not discard
  the trap.

### Research outputs

- `docs/research/gale-v0.5.0/source-pattern-analysis.md` — eight
  optimization-relevant patterns found in gale source with
  file:line citations (FSM dispatch, default-then-override, Verus
  `decreases` bounded loops, tail-call dispatch, leaf-inline +
  const-prop candidates, bit-mask axioms, 2D `match (state, event)`,
  Verus annotations as trusted axioms).
- `docs/research/gale-v0.5.0/wasm-opt-gap-analysis.md` — ranked top
  7 wasm-opt passes by expected payoff on kernel-style code, with
  per-pick LOC and complexity estimates. Picks #1, #2 (narrowed),
  and #3 are shipped in this release.

### Test count

303 → 317 tests passing (+14 across all v0.6.0 PRs).

## [0.5.0] - 2026-05-02

This release closes a real soundness bug discovered on production
gale code (kernel-scheduler FFI, Verus-verified Rust), gives passes
a way to opt into strict verification semantics, expands the test
corpus to post-MVP wasm features, wires `FusedOptimization.v` into
the Bazel proof build, and ships CI concurrency hardening.

### Soundness

- **Closed CSE hoist hole on early-exit patterns** (PR-B). v0.4.0's
  `has_dataflow_unsafe_control_flow` only flagged `BrIf`/`BrTable`,
  letting the canonical Rust `if (cond) return; end` early-exit
  guard slip through. Per-pass tracing on `gale_sem_count_take`
  showed the reordering happens in `constant_folding`'s
  `instructions_to_terms` → rewrite → `terms_to_instructions`
  round-trip — once a function with `If { then_body: [..., Return] }`
  is converted to terms and back, the if-block can land at the
  function tail with the straight-line code (load/sub/store)
  hoisted to the function head, so a store now runs even when
  the guard would have returned early.
- The fix extends the guard to flag any *nested* `Return`/`Br` as
  an early-exit pattern (top-level Return at the function tail is
  still allowed — that's the function terminator). New helper
  `has_unsafe_in_nested` recurses into `Block`/`Loop`/`If` bodies.
- `constant_folding` and `optimize_advanced_instructions` now skip
  the function entirely when this guard fires (previously they
  fell back to `rewrite_pure`, which still went through the unsound
  round-trip). Defense-in-depth guards added to `simplify_locals`,
  `remove_unused_branches`, `optimize_added_constants`. DCE
  intentionally NOT guarded — it only deletes unreachable code,
  never reorders.
- New regression test `test_early_return_guard_prevents_store_hoist`
  mirrors `gale_sem_count_take` and pins the fix.

### Verification API

- **`VerificationResult::is_skip()` and `skip_reason()`** (PR-A).
  Lets callers distinguish "Z3 proved equivalence" from "verifier
  silently bailed because input was unverifiable." Closes audit S5.
- **`TranslationValidator::verify_or_revert_strict()`** (PR-A).
  Strict counterpart to `verify_or_revert`: only `Verified` is
  accepted; `Skipped*`, `Failed`, and `Error` all revert. Reverts
  recorded under `<pass>:strict-skip` for separability. Stub for
  non-verification builds returns false (REQ-5: when Z3 isn't
  available we don't hoist).
- Existing `is_equivalent()` and `is_verified()` doc comments now
  name the lenient/strict semantics explicitly.

### Research

- `docs/research/gale-v0.4.0/measurement-report.md` (PR-A) — LOOM
  v0.4.0 vs `wasm-opt -O3` on a Verus-verified kernel-scheduler FFI
  (`gale_ffi`: sem + timer + spinlock + ring_buf + bitarray + rbtree).
  Headline: LOOM regresses code-section size by +6.3% on this
  workload while wasm-opt reduces by -2.0%, primarily because LOOM's
  CSE deduplicates trivially-cheap small constants into
  `local.tee/local.get` pairs that grow function headers. The CSE
  soundness bug discovered in this report motivated PR-B.

### Test corpus

- 8 minimal post-MVP wasm fixtures (PR-C): SIMD/v128, ref types,
  bulk memory, tail calls, exception handling, multi-memory,
  sign-extension, saturating-trunc.
- New `loom-core/tests/spec_features.rs` runs each through one of
  three buckets: clean rejection (unsupported), clean rejection or
  round-trip (partial), or full optimize+roundtrip (supported).
  Pins the contract that no post-MVP feature crashes the parser.

### Proofs

- `proofs/simplify/FusedOptimization.v` is now in `BUILD.bazel`
  (PR-D). Closes audit D1: the file backs the fused/meld pipeline
  with 7 axioms + 8+ theorems and was previously orphaned from
  the build, so CI never compiled or checked it. Axioms remain
  unchanged in this PR; discharging them is future work.

### CI

- **Top-level `concurrency:` block on every workflow** (PR
  `chore/ci-concurrency-control`). Closes the queue-backlog issue
  identified org-wide: superseded PR runs are now cancelled within
  ~30 seconds; runs on `main`, tags, releases, and scheduled events
  are never cancelled. `release.yml` and `fuzz.yml` use the
  release/scheduled variants per the cross-repo brief. Expected
  effect: 30–40% reduction in CI compute on PR-heavy days.

### Deferred

The following audit findings remain out of scope for v0.5.0 and
will be picked up later:

- Full exit-state Z3 equivalence (return + locals + globals + memory).
  v0.5.0 only changes the API surface (`VerificationResult` predicates
  + strict-mode revert helper); the encoder still asserts only on
  top-of-stack at function exit.
- BrTable arm encoding with path predicates and per-arm state merge.
- Switch float fold to `rustc_apfloat` for bit-exact wasm semantics.
- Discharge the 7 axioms in `FusedOptimization.v`.
- Wire or remove the 5 implemented passes never called from
  `optimize_module`.

## [0.4.0] - 2026-05-01

This release closes the path-sensitivity hoist hole at the pass level,
adds verification observability, aligns docs and safety artifacts with
code, and removes vestigial scaffolding identified by the v0.4.0 audit.

### Soundness

- **Hoist guards on path-sensitive passes** (PR-B). Until the Z3
  verifier becomes path-sensitive across `Br`/`BrIf`/`BrTable`, the
  following passes now skip functions containing `BrIf`/`BrTable`:
  `loop_invariant_code_motion`, `code_folding` (tail-merging),
  `coalesce_locals`, `eliminate_common_subexpressions`,
  `eliminate_common_subexpressions_enhanced`. The verifier today
  asserts equivalence only on top-of-stack at function exit, so
  hoisting code across these branches could pass verification while
  being unsound on the branch-out arm. Conservative-over-fast (REQ-5).
- **Encoder error-path robustness** (PR-B). `lib.rs:1891` panic
  replaced with a clear `anyhow!` error. `lib.rs:2868` multi-value
  block-type panic replaced with `unreachable!()` and an invariant
  comment.

### Observability

- **Per-pass revert counter** (PR-D). Every silent revert via
  `verify_or_revert` and the manual revert sites in
  `constant_folding`, `simplify_locals`, `coalesce_locals`,
  `optimize_advanced_instructions`, and the component pipeline now
  records to `loom_core::stats::record_revert(pass_name)`. The
  CLI `--stats` output gains a "🔁 Verification Reverts" section
  with per-pass counts and a total.
- **Visible verifier-skip diagnostics** (PR-C). When the verifier
  silently auto-passed unverifiable inputs (float load/store,
  unknown opcodes), it now emits a one-line diagnostic with pass
  name + skip reason.
- **Regression test for the default-then-override br_table pattern**
  (PR-C) — `test_default_then_override_across_br_table_preserved`
  asserts the WAKE-default `i32.const 1; local.set` survives
  optimization. Passes today because PR-B's hoist guards skip the
  hoist-prone passes on these functions.

### Documentation

- **Pipeline phase counts removed from docs** (PR-A). README,
  usage.md, quick-reference.md, architecture.md, REQ-10, DD-4 no
  longer state "12-phase" / "10-phase" / "11-phase" pipelines —
  numbers go stale, descriptions don't.
- **Z3 verification framing corrected** (PR-A). README no longer
  describes Z3 as opt-in; `default = ["verification", "attestation"]`
  is on by default per `loom-core/Cargo.toml`. Document
  `--no-default-features` as the disable path.
- **WASM build command corrected** (PR-A). The README's broken
  `bazel build //loom-cli:loom_wasm --platforms=...` replaced with
  the cargo invocation CI actually uses
  (`rustup target add wasm32-wasip2 && cargo build --release
  --target wasm32-wasip2 --package loom-cli`).
- **Inline heuristics corrected** (PR-A). architecture.md now
  reflects code (`call_count == 1 || size < 10`, hard cap `< 50`)
  rather than the prior `body_size < 20 && call_count > 2`.
- **z3-status.md updated** (PR-A). Integer memory ops are
  Z3-verified via Array theory; document known model limitations
  (top-of-stack-only equivalence, `Br`/`BrIf`/`BrTable` break-
  semantics, `contains_unverifiable_instructions` silent auto-pass).

### Safety artifacts

- **H-17, H-18, H-19, H-20 marked MITIGATED** (PR-A) with the
  resolving commits / PRs cited.
- **DD-4 ↔ REQ-10 aligned** (PR-A). Both now describe the canonical
  pass list without phase numbers.
- **Float helper extraction landed** (PR-A). The merged Wave 3 PR
  description claimed `F32_CANONICAL_NAN`, `F64_CANONICAL_NAN`,
  `is_f32/f64_subnormal`, `canonicalize_f32/f64` — but the actual
  helper-extraction commit had been left on an unmerged branch.
  PR-A cherry-picks `1ea0d43` so they actually exist on main.
- **AGENTS.md / .rivet/agent-context.md regenerated** (PR-A) via
  `rivet init --agents --migrate` and `rivet context`. Stale
  duplicate "Project Overview" content removed (was claiming 144
  artifacts / 55 errors / 3 UCAs; reality is 207 / 9 errors / 25 UCAs).

### Cleanup

- **Vestigial ISLE files removed** (PR-E):
  `loom-shared/isle/wasm_terms.isle` (323 lines of parallel term
  declarations) and `loom-shared/isle/rules/constant_folding_v2.isle`
  (alternative rules never compiled). Neither was in `build.rs`'s
  compiled list. `build.rs` now carries a top-of-file note
  explaining the live ISLE codegen is retained only for its
  immediate-value constructors used by the Rust rewriters.
- **Path-sensitivity scaffolding documented** (PR-E).
  `ExecutionState`/`BlockResult`/`merge_states` in `verify.rs`
  remain `#[allow(dead_code)]` but now carry doc comments
  identifying them as the intended target for the verifier-model
  upgrade tracked in PR-C deferred work.
- **`.gitignore`** (PR-A): `bazel-*` artifacts and
  `.claude/worktrees/` to keep `git status` clean.

### Deferred to a future release

The following were investigated by the v0.4.0 audit and are not
addressed in this release:

- Compare full exit state (return + locals + globals + memory) in
  the Z3 verifier rather than top-of-stack only.
- Encode `BrTable` arms with path predicates and per-arm state merge.
- Replace `contains_unverifiable_instructions` silent `Ok(true)`
  with a structured "verification skipped" return type so callers
  can decide per-pass policy.
- Switch float fold to `rustc_apfloat` for bit-exact wasm semantics
  (host-FPU and sNaN canonicalization concerns).
- Wire `proofs/simplify/FusedOptimization.v` into BUILD.bazel and
  discharge its 7 unverified axioms.
- Wire or remove the 5 implemented passes never called from
  `optimize_module`: `branch_simplification`, `block_merging`,
  `vacuum_cleanup`, `precompute`, `eliminate_common_subexpressions_enhanced`.
- Add corpus fixtures for SIMD, reference types, GC, tail calls,
  exception handling, threads/atomics, multi-memory.

### Dependency / toolchain

- Verified compatibility with rustc 1.95 (clippy 0.1.95
  `collapsible_match` lint).
