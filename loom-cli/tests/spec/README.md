# WebAssembly core test suite

The `.wast` files are copied unchanged from <https://github.com/WebAssembly/testsuite>
at commit `c345367358f065375524498749470720d9cdd1418`, without the vector
instruction tests and the proposals. License: see `LICENSE`.

`../spec_suite.rs` runs every program through loom and compares it before and
after.

To update, check out the new commit of that repository, replace the `.wast`
files here with its top-level ones except `simd_*` and the relaxed vector
tests (`*relaxed*`, `i8x16_*`, `i16x8_*`, `i32x4_*`), change the commit above,
and raise the two minimum counts in `../spec_suite.rs` to what the run prints.
The published crate leaves out the suite and its test.
