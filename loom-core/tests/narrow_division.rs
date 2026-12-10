//! Narrowing `i64.div_u`/`i64.rem_u` of zero-extended 32-bit values to the
//! 32-bit operation (`optimize::narrow_division`).
//!
//! Three things are pinned here:
//!
//! 1. the pass narrows a division by a constant below 2^32 whose dividend is
//!    zero-extended, including a dividend carried in a local across a loop
//!    header (the shape of the benchmark's function);
//! 2. it leaves alone every shape where narrowing is wrong (signed division,
//!    a sign-extended operand, a parameter, a local with one other write, a
//!    divisor constant of 2^32 or more) and the one it cannot prove (a
//!    variable divisor);
//! 3. the translation validator accepts a narrowing only for locals it can
//!    itself show to be zero-extended, and rejects the same rewrite otherwise.
//!
//! Original and narrowed modules are also run side by side in wasmtime.

use loom_core::{
    Instruction, encode, optimize, parse, verify::TranslationValidator,
    verify::VerificationSignatureContext,
};
use wasmtime::{Engine, Instance, Module as WtModule, Store};

fn count(body: &[Instruction], want: &dyn Fn(&Instruction) -> bool) -> usize {
    body.iter()
        .map(|i| {
            let nested = match i {
                Instruction::Block { body, .. } | Instruction::Loop { body, .. } => {
                    count(body, want)
                }
                Instruction::If {
                    then_body,
                    else_body,
                    ..
                } => count(then_body, want) + count(else_body, want),
                _ => 0,
            };
            nested + usize::from(want(i))
        })
        .sum()
}

/// (64-bit unsigned div/rem, 32-bit unsigned div/rem, signed 64-bit div/rem)
/// left in function 0 after the pass.
fn divisions_after(wat: &str) -> (usize, usize, usize) {
    let mut module = parse::parse_wat(wat).expect("parse");
    optimize::narrow_division(&mut module).expect("narrow_division");
    let body = &module.functions[0].instructions;
    (
        count(body, &|i| {
            matches!(i, Instruction::I64DivU | Instruction::I64RemU)
        }),
        count(body, &|i| {
            matches!(i, Instruction::I32DivU | Instruction::I32RemU)
        }),
        count(body, &|i| {
            matches!(i, Instruction::I64DivS | Instruction::I64RemS)
        }),
    )
}

fn narrowed_bytes(wat: &str) -> (Vec<u8>, Vec<u8>) {
    let original = parse::parse_wat(wat).expect("parse");
    let mut narrowed = original.clone();
    optimize::narrow_division(&mut narrowed).expect("narrow_division");
    (
        encode::encode_wasm(&original).expect("encode original"),
        encode::encode_wasm(&narrowed).expect("encode narrowed"),
    )
}

/// `f(a, b)` as `Ok(result)` or `Err(())` for a trap.
fn run2(wasm: &[u8], a: i32, b: i32) -> Result<i64, ()> {
    let engine = Engine::default();
    let module = WtModule::new(&engine, wasm).expect("load");
    let mut store = Store::new(&engine, ());
    let instance = Instance::new(&mut store, &module, &[]).expect("instantiate");
    let f = instance
        .get_typed_func::<(i32, i32), i64>(&mut store, "f")
        .expect("export f");
    f.call(&mut store, (a, b)).map_err(|_| ())
}

const EDGE: [i32; 9] = [0, 1, 2, 59, 60, 61, i32::MAX, i32::MIN, -1];

fn same_on_edges(wat: &str) {
    let (original, narrowed) = narrowed_bytes(wat);
    for a in EDGE {
        for b in EDGE {
            assert_eq!(
                run2(&original, a, b),
                run2(&narrowed, a, b),
                "f({a}, {b}) differs after narrowing"
            );
        }
    }
}

const VARIABLE_DIVISOR: &str = r#"
(module
  (func (export "f") (param i32 i32) (result i64)
    local.get 0
    i64.extend_i32_u
    local.get 1
    i64.extend_i32_u
    i64.div_u
    local.get 0
    i64.extend_i32_u
    local.get 1
    i64.extend_i32_u
    i64.rem_u
    i64.add))
"#;

#[test]
fn leaves_a_variable_divisor_alone() {
    // Narrowing this would be correct, but the solver does not prove a
    // 64-bit division equal to a 32-bit one for every divisor, so the pass
    // does not attempt it.
    assert_eq!(divisions_after(VARIABLE_DIVISOR), (2, 0, 0));
}

const CONSTANT_DIVISOR: &str = r#"
(module
  (func (export "f") (param i32 i32) (result i64)
    local.get 0
    i64.extend_i32_u
    i64.const 60
    i64.div_u
    local.get 1
    i64.extend_i32_u
    i64.const 4294967295
    i64.rem_u
    i64.add))
"#;

#[test]
fn narrows_a_constant_divisor_below_two_to_the_32() {
    assert_eq!(divisions_after(CONSTANT_DIVISOR), (0, 2, 0));
    same_on_edges(CONSTANT_DIVISOR);
}

/// The benchmark function's shape: the zero-extended value is stored in a
/// local before a loop and divided inside it, behind a `br_if`; the quotient
/// goes to a second local whose remainder is taken later in the iteration.
const LOCAL_ACROSS_LOOP: &str = r#"
(module
  (func (export "f") (param i32 i32) (result i64)
    (local $wide i64) (local $q i64) (local $acc i64)
    local.get 0
    i64.extend_i32_u
    local.set $wide
    block $out
      loop $l
        local.get 1
        i32.eqz
        br_if $out
        local.get $wide
        i64.const 60
        i64.div_u
        local.set $q
        local.get $acc
        local.get $q
        i64.const 11
        i64.rem_u
        i64.add
        local.set $acc
        local.get 1
        i32.const 1
        i32.shr_u
        local.set 1
        br $l
      end
    end
    local.get $acc
    local.get $q
    i64.add))
"#;

#[test]
fn narrows_a_local_that_only_holds_zero_extended_values_across_a_loop() {
    // The second division needs the first one narrowed: `$q` only becomes
    // zero-extended once its definition is `i64.extend_i32_u`.
    assert_eq!(divisions_after(LOCAL_ACROSS_LOOP), (0, 2, 0));
    same_on_edges(LOCAL_ACROSS_LOOP);
}

#[test]
fn leaves_signed_division_alone() {
    let wat = r#"
(module
  (func (export "f") (param i32 i32) (result i64)
    local.get 0
    i64.extend_i32_u
    local.get 1
    i64.extend_i32_u
    i64.div_s
    local.get 0
    i64.extend_i32_u
    i64.const 60
    i64.rem_s
    i64.add))
"#;
    assert_eq!(divisions_after(wat), (0, 0, 2));
}

#[test]
fn leaves_a_sign_extended_operand_alone() {
    let wat = r#"
(module
  (func (export "f") (param i32 i32) (result i64)
    local.get 0
    i64.extend_i32_s
    i64.const 60
    i64.div_u
    local.get 1
    i64.extend_i32_s
    i64.const 11
    i64.rem_u
    i64.add))
"#;
    assert_eq!(divisions_after(wat), (2, 0, 0));
}

#[test]
fn leaves_a_divisor_constant_of_two_to_the_32_or_more_alone() {
    let wat = r#"
(module
  (func (export "f") (param i32 i32) (result i64)
    local.get 0
    i64.extend_i32_u
    i64.const 4294967296
    i64.div_u))
"#;
    assert_eq!(divisions_after(wat), (1, 0, 0));
}

#[test]
fn leaves_an_i64_parameter_alone() {
    // A parameter's first value is the caller's, whatever is written later.
    let wat = r#"
(module
  (func (export "f") (param i64 i32) (result i64)
    local.get 1
    if
      local.get 1
      i64.extend_i32_u
      local.set 0
    end
    local.get 0
    i64.const 60
    i64.div_u))
"#;
    assert_eq!(divisions_after(wat), (1, 0, 0));
}

#[test]
fn leaves_a_local_with_one_wider_write_alone() {
    let wat = r#"
(module
  (func (export "f") (param i32 i32) (result i64)
    (local $wide i64)
    local.get 0
    i64.extend_i32_u
    local.set $wide
    local.get 1
    if
      local.get $wide
      i64.const 32
      i64.shl
      local.set $wide
    end
    local.get $wide
    i64.const 60
    i64.div_u))
"#;
    assert_eq!(divisions_after(wat), (1, 0, 0));
}

// ---------------------------------------------------------------------------
// The validator, on rewrites written by hand
// ---------------------------------------------------------------------------

fn accepted(orig: &str, new: &str) -> bool {
    let a = parse::parse_wat(orig).expect("parse original");
    let b = parse::parse_wat(new).expect("parse rewrite");
    let ctx = VerificationSignatureContext::from_module(&a);
    let mut candidate = b.functions[0].clone();
    TranslationValidator::new_with_context(&a.functions[0], "test", ctx)
        .verify_or_revert_strict(&mut candidate)
}

/// `$wide` is set once before the loop; the division is inside it. `init`
/// is how `$wide` is written, `div` the division of `$wide` by 60.
fn loop_dividing_a_local(init: &str, div: &str) -> String {
    format!(
        r#"
(module
  (func (export "f") (param i32 i32) (result i64)
    (local $wide i64) (local $acc i64)
    local.get 0
    {init}
    local.set $wide
    block $out
      loop $l
        local.get 1
        i32.eqz
        br_if $out
        local.get $acc
        local.get $wide
        {div}
        i64.add
        local.set $acc
        local.get 1
        i32.const 1
        i32.shr_u
        local.set 1
        br $l
      end
    end
    local.get $acc))
"#
    )
}

const WIDE_DIV: &str = "i64.const 60\n i64.div_u";
const NARROW_DIV: &str = "i32.wrap_i64\n i32.const 60\n i32.div_u\n i64.extend_i32_u";

#[test]
fn validator_accepts_narrowing_a_zero_extended_local_inside_a_loop() {
    // One loop iteration is proven from an arbitrary header state. Without
    // the fact that `$wide` is below 2^32 there, the two bodies differ.
    assert!(accepted(
        &loop_dividing_a_local("i64.extend_i32_u", WIDE_DIV),
        &loop_dividing_a_local("i64.extend_i32_u", NARROW_DIV),
    ));
}

#[test]
fn validator_rejects_narrowing_a_sign_extended_local_inside_a_loop() {
    // Same rewrite, but `$wide` can be 2^32 or more: f(-1, 1) differs.
    assert!(!accepted(
        &loop_dividing_a_local("i64.extend_i32_s", WIDE_DIV),
        &loop_dividing_a_local("i64.extend_i32_s", NARROW_DIV),
    ));
}

#[test]
fn validator_rejects_a_rewrite_that_stops_zero_extending_the_local() {
    // The original keeps `$wide` below 2^32 and the rewrite sign-extends it.
    // The two functions already differ before the loop, so this pins that
    // the changed write is seen; it does not single out the intersection in
    // `shared_zero_extended_locals`.
    assert!(!accepted(
        &loop_dividing_a_local("i64.extend_i32_u", WIDE_DIV),
        &loop_dividing_a_local("i64.extend_i32_s", WIDE_DIV),
    ));
}

#[test]
fn validator_rejects_narrowing_signed_division() {
    let wide = r#"
(module
  (func (export "f") (param i32 i32) (result i64)
    local.get 0
    i64.extend_i32_u
    i64.const 60
    i64.div_s))
"#;
    let narrow = r#"
(module
  (func (export "f") (param i32 i32) (result i64)
    local.get 0
    i32.const 60
    i32.div_s
    i64.extend_i32_u))
"#;
    assert!(!accepted(wide, narrow));
}
