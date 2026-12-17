//! Two shapes a WebAssembly analyzer got wrong in its own model of execution
//! (arXiv 2612.13519, Section 4), as accept/reject pairs for loom's
//! translation validator:
//!
//! - a branch that discards operands above its label: `br 0` out of an
//!   empty-result block leaves only the label's arity on the stack;
//! - a global written by a callee and read after the call.
//!
//! Each case asserts both directions: the wrong rewrite is rejected and the
//! correct one is accepted. The accepted direction is what catches a model
//! that mishandles label arity: such a model rejects every candidate (it
//! fails closed), which only an accept assertion notices.
#![cfg(feature = "verification")]

use loom_core::parse::parse_wat;
use loom_core::verify::{VerificationSignatureContext, verify_function_equivalence_with_context};

/// `Some(true)` accepted, `Some(false)` counterexample, `None` refused.
fn verdict(original: &str, rewritten: &str, func: usize) -> Option<bool> {
    let mo = parse_wat(original).expect("original parses");
    let mr = parse_wat(rewritten).expect("rewrite parses");
    let ctx = VerificationSignatureContext::from_module(&mo);
    verify_function_equivalence_with_context(
        &mo.functions[func],
        &mr.functions[func],
        "discard_and_call_globals",
        &ctx,
    )
    .ok()
}

fn assert_pair(name: &str, original: &str, wrong: &str, right: &str, func: usize) {
    assert_eq!(
        verdict(original, wrong, func),
        Some(false),
        "{name}: the wrong rewrite must be rejected with a counterexample"
    );
    assert_eq!(
        verdict(original, right, func),
        Some(true),
        "{name}: the correct rewrite must be accepted"
    );
}

/// `br 0` out of an empty-result block discards the `1`; the function
/// returns 5.
#[test]
fn branch_discarding_an_operand() {
    assert_pair(
        "br",
        r#"(module (func (result i32) (local i32)
          i32.const 5
          block
            i32.const 1
            br 0
          end
          local.set 0
          local.get 0))"#,
        r#"(module (func (result i32) (local i32) i32.const 1))"#,
        r#"(module (func (result i32) (local i32) i32.const 5))"#,
        0,
    );
}

/// The same discard through `br_table`.
#[test]
fn br_table_discarding_an_operand() {
    assert_pair(
        "br_table",
        r#"(module (func (param i32) (result i32) (local i32)
          i32.const 5
          block
            i32.const 1
            local.get 0
            br_table 0 0
          end
          local.set 1
          local.get 1))"#,
        r#"(module (func (param i32) (result i32) (local i32) i32.const 1))"#,
        r#"(module (func (param i32) (result i32) (local i32) i32.const 5))"#,
        0,
    );
}

/// The discard followed by an explicit `return`, which takes only the top
/// result.
#[test]
fn branch_discarding_an_operand_then_return() {
    assert_pair(
        "br+return",
        r#"(module (func (result i32) (local i32)
          i32.const 5
          block
            i32.const 1
            br 0
          end
          local.set 0
          local.get 0
          return))"#,
        r#"(module (func (result i32) (local i32) i32.const 1))"#,
        r#"(module (func (result i32) (local i32) i32.const 5))"#,
        0,
    );
}

/// A callee sets the global to 5; the caller's earlier `g = 0` must not be
/// forwarded past the call.
#[test]
fn global_written_by_a_defined_callee() {
    const SET5: &str = r#"(global $g (mut i32) (i32.const 0))
      (func $set5 (global.set $g (i32.const 5)))"#;
    assert_pair(
        "defined callee",
        &format!(
            r#"(module {SET5}
          (func (result i32) (local i32)
            i32.const 0
            global.set $g
            call $set5
            global.get $g
            local.set 0
            local.get 0))"#
        ),
        &format!(
            r#"(module {SET5}
          (func (result i32) (local i32)
            i32.const 0
            global.set $g
            call $set5
            i32.const 0))"#
        ),
        &format!(
            r#"(module {SET5}
          (func (result i32) (local i32)
            i32.const 0
            global.set $g
            call $set5
            global.get $g))"#
        ),
        1,
    );
}

/// The same through an imported callee, whose body is unknown.
#[test]
fn global_across_an_imported_callee() {
    const HEAD: &str = r#"(import "env" "f" (func $f))
      (global $g (mut i32) (i32.const 0))"#;
    assert_pair(
        "imported callee",
        &format!(
            r#"(module {HEAD}
          (func (result i32)
            i32.const 0
            global.set $g
            call $f
            global.get $g))"#
        ),
        &format!(
            r#"(module {HEAD}
          (func (result i32)
            i32.const 0
            global.set $g
            call $f
            i32.const 0))"#
        ),
        &format!(
            r#"(module {HEAD}
          (func (result i32)
            i32.const 0
            global.set $g
            call $f
            global.get $g))"#
        ),
        0,
    );
}
