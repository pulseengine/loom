//! The parser refuses a module with a part the IR cannot hold.
//!
//! Each case has a control: the same module without the part parses.

use loom_core::parse::parse_wat;

fn refused(what: &str, wat: &str, control: &str) {
    parse_wat(control).unwrap_or_else(|e| panic!("control for {what} must parse: {e:#}"));
    let err = parse_wat(wat).expect_err(what);
    assert!(
        format!("{err:#}").contains("unsupported"),
        "{what}: {err:#}"
    );
}

#[test]
fn table_with_a_start_value() {
    let module = |table: &str| {
        format!(
            "(module (type $t (func (result i32))) (func $f (type $t) i32.const 7)
               (table 2 2 {table}) (elem declare func $f)
               (func (export \"run\") (result i32) i32.const 1 call_indirect (type $t)))"
        )
    };
    refused(
        "start value",
        &module("funcref (ref.func $f)"),
        &module("funcref"),
    );
    refused("typed table", &module("(ref null $t)"), &module("funcref"));
}

#[test]
fn table_with_64_bit_limits() {
    let module = |ty: &str| format!("(module (table {ty} 3 3 funcref))");
    refused("table64", &module("i64"), &module(""));
    let import = |ty: &str| format!("(module (import \"m\" \"t\" (table {ty} 3 3 funcref)))");
    refused("imported table64", &import("i64"), &import(""));
}

#[test]
fn memory_offset_over_32_bits() {
    let module = |offset: u64| {
        format!(
            "(module (memory i64 1) (func (export \"run\") (result i32)
               i64.const 8 i32.load offset={offset}))"
        )
    };
    refused("offset", &module(1 << 32), &module(u64::from(u32::MAX)));
}

#[test]
fn exception_tags() {
    let func = "(func (export \"run\") (result i32) i32.const 7)";
    let control = format!("(module {func})");
    for tag in [
        "(tag $e)",
        "(tag $e (export \"e\"))",
        "(import \"m\" \"e\" (tag $e))",
    ] {
        refused(tag, &format!("(module {tag} {func})"), &control);
    }
}

#[test]
fn a_shared_library() {
    let module = |section: &str| format!("(module {section} (func (export \"run\")))");
    for name in ["dylink.0", "dylink"] {
        refused(
            name,
            &module(&format!("(@custom \"{name}\" (before first) \"\")")),
            &module("(@custom \"other\" (before first) \"\")"),
        );
    }
}
