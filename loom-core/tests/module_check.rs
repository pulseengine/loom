//! `loom optimize --verify`'s module check accounts for every function and
//! fails closed (#573).
//!
//! On 1.5.4 the check returned at the first function it could not decide and
//! the CLI exited 0, so later functions were never checked. A changed function
//! count was reported as a counterexample. These tests pin the new contract:
//! the check continues past an undecided function, a planted miscompile after
//! it is still refuted, and functions removed by function DCE are accounted
//! for through its index map.

use loom_core::{
    fused_optimizer::eliminate_dead_functions_kept,
    parse,
    verify::{MODULE_LEVEL, check_module},
};

/// Seven functions. Function 5 returns two values, which the exact executor
/// does not model; function 6 is an ordinary exported function.
fn seven(f5: &str, f6: &str) -> String {
    let filler = "(func (result i32) i32.const 0)".repeat(5);
    format!(
        "(module {filler}
           (func (result i32 i32) {f5})
           (func (export \"g\") (result i32) {f6}))"
    )
}

#[test]
fn a_miscompile_after_an_undecided_function_is_refuted() {
    let original = parse::parse_wat(&seven("i32.const 1 i32.const 2", "i32.const 3")).unwrap();
    let planted = parse::parse_wat(&seven("i32.const 2 i32.const 1", "i32.const 4")).unwrap();
    let check = check_module(&original, &planted, None);
    assert!(!check.verified());
    assert_eq!(check.refuted, vec![6], "{check:?}");
    assert!(
        check.unverified.iter().any(|(i, _)| *i == 5),
        "function 5 is reported as not verified: {check:?}"
    );
    assert_eq!(check.proven, 5);
}

#[test]
fn an_undecided_function_alone_still_fails() {
    let original = parse::parse_wat(&seven("i32.const 1 i32.const 2", "i32.const 3")).unwrap();
    let changed = parse::parse_wat(&seven(
        "i32.const 1 i32.const 1 i32.add i32.const 2",
        "i32.const 3",
    ))
    .unwrap();
    let check = check_module(&original, &changed, None);
    assert!(!check.verified(), "{check:?}");
    assert!(check.refuted.is_empty());
    assert_eq!(check.unverified.len(), 1);
}

#[test]
fn an_unchanged_module_is_verified() {
    let original = parse::parse_wat(&seven("i32.const 1 i32.const 2", "i32.const 3")).unwrap();
    let check = check_module(&original, &original.clone(), None);
    assert!(check.verified(), "{check:?}");
    assert_eq!(check.proven, 7);
}

/// f0 is exported and calls f2; f1 is dead.
const WITH_DEAD: &str = r#"
(module
  (func (export "f") (result i32) call 2 i32.const 1 i32.add)
  (func (result i32) i32.const 7)
  (func (result i32) i32.const 41))
"#;

#[test]
fn functions_removed_by_dce_are_accounted_for() {
    let original = parse::parse_wat(WITH_DEAD).unwrap();
    let mut optimized = original.clone();
    let kept = eliminate_dead_functions_kept(&mut optimized)
        .unwrap()
        .expect("f1 is removed");
    assert_eq!(kept, vec![0, 2]);
    let check = check_module(&original, &optimized, Some(&kept));
    assert!(check.verified(), "{check:?}");
    assert_eq!((check.proven, check.removed), (2, 1));
}

#[test]
fn a_count_change_without_a_map_is_unverified_not_refuted() {
    let original = parse::parse_wat(WITH_DEAD).unwrap();
    let mut optimized = original.clone();
    eliminate_dead_functions_kept(&mut optimized).unwrap();
    let check = check_module(&original, &optimized, None);
    assert!(!check.verified());
    assert!(check.refuted.is_empty(), "{check:?}");
    assert_eq!(check.unverified[0].0, MODULE_LEVEL);
}

#[test]
fn a_wrong_renumbering_is_caught() {
    let original = parse::parse_wat(WITH_DEAD).unwrap();
    let mut optimized = original.clone();
    let kept = eliminate_dead_functions_kept(&mut optimized)
        .unwrap()
        .unwrap();
    // Control: the map DCE reported is verified.
    assert!(check_module(&original, &optimized, Some(&kept)).verified());
    // Planted: the call in f0 now names the dead function's original slot.
    optimized.functions[0].instructions[0] = loom_core::Instruction::Call(0);
    let check = check_module(&original, &optimized, Some(&kept));
    assert!(!check.verified(), "{check:?}");
    // Planted: a map that claims f1 was kept.
    let mut optimized = original.clone();
    eliminate_dead_functions_kept(&mut optimized).unwrap();
    let check = check_module(&original, &optimized, Some(&[0, 1]));
    assert!(!check.verified(), "{check:?}");
}

/// Two levels of inlining: f0 calls f1, f1 calls f2, and both calls are
/// inlined into f0. f2's call count is unchanged in f0 (zero before and
/// after), so it must still be modelled by body when f1's body is.
const TWO_LEVELS: &str = r#"
(module
  (func (export "f") (result i32) call 1)
  (func (result i32) call 2 i32.const 1 i32.add)
  (func (result i32) i32.const 41))
"#;
const TWO_LEVELS_INLINED: &str = r#"
(module
  (func (export "f") (result i32) i32.const 41 i32.const 1 i32.add)
  (func (result i32) call 2 i32.const 1 i32.add)
  (func (result i32) i32.const 41))
"#;

#[test]
fn inlining_two_levels_deep_is_proven() {
    let original = parse::parse_wat(TWO_LEVELS).unwrap();
    let inlined = parse::parse_wat(TWO_LEVELS_INLINED).unwrap();
    let check = check_module(&original, &inlined, None);
    assert!(check.verified(), "{check:?}");
    // Control: a wrong constant in the inlined body is still refuted.
    let wrong =
        parse::parse_wat(&TWO_LEVELS_INLINED.replacen("i32.const 41", "i32.const 40", 1)).unwrap();
    assert_eq!(check_module(&original, &wrong, None).refuted, vec![0]);
}

/// A module that exercises every module-level part the check maps back:
/// an import, a table with an element segment, a start function, a memory,
/// a global, and a dead function between live ones.
const MODULE_PARTS: &str = r#"
(module
  (import "env" "h" (func $h (result i32)))
  (memory 1)
  (global $g (mut i32) (i32.const 1))
  (table 2 funcref)
  (elem (i32.const 0) $a $b)
  (func $s global.get $g drop)
  (func $dead (result i32) i32.const 9)
  (func $a (result i32) call $h)
  (func $b (result i32) i32.const 2)
  (start $s)
  (export "a" (func $a)))
"#;

fn parts_with_dce() -> (loom_core::Module, loom_core::Module, Vec<u32>) {
    let original = parse::parse_wat(MODULE_PARTS).unwrap();
    let mut optimized = original.clone();
    let kept = eliminate_dead_functions_kept(&mut optimized)
        .unwrap()
        .expect("$dead is removed");
    (original, optimized, kept)
}

#[test]
fn module_parts_map_back_through_dce() {
    let (original, optimized, kept) = parts_with_dce();
    assert_eq!(kept, vec![0, 2, 3]);
    let check = check_module(&original, &optimized, Some(&kept));
    assert!(check.verified(), "{check:?}");
    assert_eq!((check.proven, check.removed), (3, 1));
}

fn module_level_failure(check: &loom_core::verify::ModuleCheck, what: &str) {
    assert!(!check.verified(), "{what}: {check:?}");
    assert!(
        check
            .unverified
            .iter()
            .any(|(i, r)| *i == MODULE_LEVEL && r.contains(what)),
        "expected a module-level '{what}' finding: {check:?}"
    );
}

#[test]
fn a_changed_export_is_caught() {
    let (original, mut optimized, kept) = parts_with_dce();
    optimized.exports[0].name = "renamed".to_string();
    module_level_failure(&check_module(&original, &optimized, Some(&kept)), "exports");
}

#[test]
fn a_changed_start_function_is_caught() {
    let (original, mut optimized, kept) = parts_with_dce();
    optimized.start_function = Some(2);
    module_level_failure(&check_module(&original, &optimized, Some(&kept)), "start");
}

#[test]
fn a_changed_element_segment_is_caught() {
    let (original, mut optimized, kept) = parts_with_dce();
    // The element section of the same module with the two entries swapped.
    let swapped = parse::parse_wat(&MODULE_PARTS.replace("$a $b)", "$b $a)")).unwrap();
    let mut swapped_dce = swapped.clone();
    eliminate_dead_functions_kept(&mut swapped_dce).unwrap();
    optimized.element_section_bytes = swapped_dce.element_section_bytes.clone();
    module_level_failure(&check_module(&original, &optimized, Some(&kept)), "element");
    optimized.element_section_bytes = None;
    module_level_failure(&check_module(&original, &optimized, Some(&kept)), "element");
}

#[test]
fn changed_imports_types_memories_and_globals_are_caught() {
    let (original, optimized, kept) = parts_with_dce();

    let mut m = optimized.clone();
    m.imports.clear();
    module_level_failure(&check_module(&original, &m, Some(&kept)), "imports");

    let mut m = optimized.clone();
    m.types.push(loom_core::FunctionSignature {
        params: vec![loom_core::ValueType::I64],
        results: vec![],
    });
    module_level_failure(&check_module(&original, &m, Some(&kept)), "type section");

    let mut m = optimized.clone();
    m.memories[0].min = 2;
    module_level_failure(&check_module(&original, &m, Some(&kept)), "memories");

    let mut m = optimized.clone();
    m.global_section_bytes = Some(vec![0]);
    module_level_failure(&check_module(&original, &m, Some(&kept)), "global section");
}

#[test]
fn a_map_that_does_not_fit_is_rejected() {
    let (original, optimized, _) = parts_with_dce();
    for bad in [vec![0u32, 2], vec![0, 3, 2], vec![0, 2, 9]] {
        module_level_failure(
            &check_module(&original, &optimized, Some(&bad)),
            "index map",
        );
    }
}

#[test]
fn a_changed_signature_is_refuted() {
    let original = parse::parse_wat(WITH_DEAD).unwrap();
    let mut changed = original.clone();
    changed.functions[1].signature.results.clear();
    changed.functions[1].instructions = vec![];
    let check = check_module(&original, &changed, None);
    assert_eq!(check.refuted, vec![1], "{check:?}");
}
