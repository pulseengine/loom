//! Custom page sizes (issue #457): `(pagesize 1)` memories parse, keep their
//! page size through optimization and encoding, and the translation validator
//! sizes memory by the declared page, not by 64 KiB.
//!
//! The validator pairs each hold under 64 KiB pages and fail under one-byte
//! pages. Each test checks both, so a validator that ignores the page size
//! fails one of the two assertions.

use loom_core::{
    encode, optimize, parse,
    verify::{TranslationValidator, VerificationSignatureContext, verify_optimization},
};

fn with_page(body: &str, pagesize: Option<u32>) -> String {
    let mem = match pagesize {
        Some(p) => format!("(memory 100 (pagesize {p}))"),
        None => "(memory 1)".to_string(),
    };
    format!("(module {mem} (func (export \"f\") {body}))")
}

fn accepted(orig: &str, new: &str) -> bool {
    let a = parse::parse_wat(orig).expect("parse original");
    let b = parse::parse_wat(new).expect("parse rewrite");
    let ctx = VerificationSignatureContext::from_module(&a);
    let by_validator = TranslationValidator::new_with_context(&a.functions[0], "test", ctx)
        .verify(&b.functions[0])
        .is_ok();
    let by_module = matches!(verify_optimization(&a, &b), Ok(true));
    assert_eq!(
        by_validator, by_module,
        "the pass validator and the module check disagree"
    );
    by_validator
}

/// A one-byte load at 65535 traps exactly when memory has fewer than 65536
/// bytes. With 64 KiB pages that is `memory.size == 0`; with one-byte pages it
/// is any size up to 65535.
const LOAD_AT_65535: &str = "i32.const 65535 i32.load8_u drop";
const TRAP_IF_NO_PAGES: &str = "memory.size i32.eqz if unreachable end";

#[test]
fn load_bound_follows_the_page_size() {
    assert!(
        accepted(
            &with_page(LOAD_AT_65535, None),
            &with_page(TRAP_IF_NO_PAGES, None)
        ),
        "control: with 64 KiB pages the rewrite is equivalent"
    );
    assert!(
        !accepted(
            &with_page(LOAD_AT_65535, Some(1)),
            &with_page(TRAP_IF_NO_PAGES, Some(1))
        ),
        "with one-byte pages a 100-byte memory traps on the load but not on the rewrite"
    );
}

/// Growing by 70000 pages never succeeds with 64 KiB pages (65536 at most),
/// so the result is always -1. With one-byte pages 70000 more bytes can fit.
const GROW_70000: &str = "(result i32) i32.const 70000 memory.grow";
const MINUS_ONE: &str = "(result i32) i32.const -1";

#[test]
fn grow_limit_follows_the_page_size() {
    assert!(
        accepted(&with_page(GROW_70000, None), &with_page(MINUS_ONE, None)),
        "control: 70000 more 64 KiB pages never fit"
    );
    assert!(
        !accepted(
            &with_page(GROW_70000, Some(1)),
            &with_page(MINUS_ONE, Some(1))
        ),
        "70000 more one-byte pages can fit"
    );
}

fn page_sizes(wasm: &[u8]) -> Vec<Option<u32>> {
    let mut out = Vec::new();
    for payload in wasmparser::Parser::new(0).parse_all(wasm) {
        if let wasmparser::Payload::MemorySection(r) = payload.expect("payload") {
            for m in r {
                out.push(m.expect("memory").page_size_log2);
            }
        }
    }
    out
}

fn validate(wasm: &[u8]) {
    let mut features = wasmparser::WasmFeatures::default();
    features.set(wasmparser::WasmFeatures::CUSTOM_PAGE_SIZES, true);
    wasmparser::Validator::new_with_features(features)
        .validate_all(wasm)
        .expect("output validates");
}

/// The meld output shape: one memory of exactly 27,232 one-byte pages.
const FUSED_SHAPE: &str = r#"
(module
  (memory (export "memory") 27232 27232 (pagesize 1))
  (func (export "f") (param i32) (result i32)
    local.get 0
    i32.load offset=16
    i32.const 2
    i32.const 3
    i32.add
    i32.add))
"#;

#[test]
fn page_size_survives_optimize_and_encode() {
    let mut module = parse::parse_wat(FUSED_SHAPE).expect("parse");
    assert_eq!(module.memories[0].page_size_log2, Some(0));
    optimize::optimize_module(&mut module).expect("optimize");
    // The passes ran: their output validation accepts one-byte pages, so the
    // fold is kept rather than reverted.
    assert!(
        module.functions[0]
            .instructions
            .contains(&loom_core::Instruction::I32Const(5)),
        "2 + 3 is folded: {:?}",
        module.functions[0].instructions
    );
    let wasm = encode::encode_wasm(&module).expect("encode");
    validate(&wasm);
    assert_eq!(page_sizes(&wasm), vec![Some(0)]);
    let back = parse::parse_wasm(&wasm).expect("re-parse");
    assert_eq!(back.memories[0].min, 27232);
    assert_eq!(back.memories[0].max, Some(27232));
}

#[test]
fn default_pages_are_written_without_a_page_size() {
    let module = parse::parse_wat("(module (memory 1))").expect("parse");
    assert_eq!(module.memories[0].page_size_log2, None);
    let wasm = encode::encode_wasm(&module).expect("encode");
    assert_eq!(page_sizes(&wasm), vec![None]);
}
