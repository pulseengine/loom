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
    verify::{MODULE_LEVEL, check_module, check_written_module},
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

const WITH_DATA: &str = r#"
(module
  (memory (export "m") 1)
  (global (export "g") (mut i32) (i32.const 5))
  (data (i32.const 8) "abcd")
  (func (export "f") (result i32) i32.const 8 i32.load))
"#;

/// `WITH_DATA` with one text replaced, as wasm bytes.
fn with_data(from: &str, to: &str) -> Vec<u8> {
    assert!(WITH_DATA.contains(from));
    wat::parse_str(WITH_DATA.replace(from, to)).unwrap()
}

#[test]
fn a_written_module_equal_to_its_input_is_verified() {
    let original = with_data("abcd", "abcd");
    let check = check_written_module(&original, &original, None).unwrap();
    assert!(check.verified(), "{check:?}");
    assert_eq!((check.proven, check.output_functions), (1, 1));
}

#[test]
fn changed_constant_data_is_caught() {
    let original = with_data("abcd", "abcd");
    for written in [
        with_data("abcd", "abce"),
        with_data("i32.const 8) \"", "i32.const 9) \""),
    ] {
        let check = check_written_module(&original, &written, None).unwrap();
        module_level_failure(&check, "constant data");
    }
}

#[test]
fn a_changed_global_start_value_is_caught_without_removed_functions() {
    let original = with_data("abcd", "abcd");
    let written = with_data("(i32.const 5)", "(i32.const 6)");
    let check = check_written_module(&original, &written, None).unwrap();
    assert_eq!(check.removed, 0);
    module_level_failure(&check, "start values");
}

#[test]
fn a_count_below_the_output_is_not_verified() {
    let original = parse::parse_wat(WITH_DEAD).unwrap();
    let mut check = check_module(&original, &original.clone(), None);
    assert!(check.verified(), "{check:?}");
    check.proven -= 1;
    assert!(!check.verified());
}

/// Changes loom's own parser cannot represent or refuses: the check compares
/// these parts as wasmparser reads them.
#[test]
fn a_changed_declaration_fails() {
    let module = |decl: &str| {
        wat::parse_str(format!(
            "(module {decl} (func (export \"f\") (result i32) i32.const 1))"
        ))
        .unwrap()
    };
    for (before, after) in [
        ("(memory 1)", "(memory 2)"),
        ("(memory 1 3)", "(memory 1 4)"),
        ("(table 1 funcref)", "(table 2 funcref)"),
        ("(table 1 funcref)", "(table 1 externref)"),
        (
            "(import \"m\" \"g\" (global i32))",
            "(import \"m\" \"h\" (global i32))",
        ),
    ] {
        let (a, b) = (module(before), module(after));
        assert!(check_written_module(&a, &a, None).unwrap().verified());
        let check = check_written_module(&a, &b, None).unwrap();
        assert!(!check.verified(), "{before} -> {after}: {check:?}");
        assert!(
            check
                .unverified
                .iter()
                .any(|(_, why)| why.contains("types, imports, tables, memories, tags or exports")),
            "{before} -> {after}: {check:?}"
        );
    }
}

/// An exported function declared with a related type of the same shape: another
/// module importing it checks which type it is.
#[test]
fn a_function_with_another_type_fails() {
    let module = |f: &str| {
        wat::parse_str(format!(
            "(module (type $a (sub (func))) (type $b (func)) (type $c (func))
               (func (export \"f\") (type {f})))"
        ))
        .unwrap()
    };
    let (a, b, c) = (module("$a"), module("$b"), module("$c"));
    assert!(!check_written_module(&a, &b, None).unwrap().verified());
    // $b and $c are two numbers for one type.
    let check = check_written_module(&b, &c, None).unwrap();
    assert!(
        !check
            .unverified
            .iter()
            .any(|(_, why)| why.contains("another type")),
        "{check:?}"
    );
}

/// Without functions, declarations and constant data are still compared.
#[test]
fn a_change_is_caught_in_a_module_without_functions() {
    let text = r#"(module (memory (export "m") 1) (table (export "t") 2 funcref)
        (global (export "g") i32 (i32.const 5)) (data (i32.const 8) "abcd"))"#;
    let original = wat::parse_str(text).unwrap();
    let check = check_written_module(&original, &original, None).unwrap();
    assert!(check.verified(), "{check:?}");
    assert_eq!(check.output_functions, 0);
    for (from, to, what) in [
        ("\"m\") 1", "\"m\") 2", "memories"),
        ("\"t\") 2", "\"t\") 3", "tables"),
        ("export \"g\"", "export \"h\"", "exports"),
        ("i32.const 5", "i32.const 6", "start values"),
        ("abcd", "abce", "constant data"),
        ("i32.const 8", "i32.const 9", "constant data"),
    ] {
        let written = wat::parse_str(text.replacen(from, to, 1)).unwrap();
        assert_ne!(original, written);
        let check = check_written_module(&original, &written, None).unwrap();
        module_level_failure(&check, what);
    }
}

/// Data at another address is not the same data.
#[test]
fn a_moved_data_segment_fails() {
    let module = |address: &str| {
        wat::parse_str(format!(
            "(module (global $b i32 (i32.const 16)) (memory 1) (data (offset {address}) \"*\"))"
        ))
        .unwrap()
    };
    let (kept, moved) = (module("global.get $b"), module("i32.const 0"));
    assert!(check_written_module(&kept, &kept, None).unwrap().verified());
    assert!(
        !check_written_module(&kept, &moved, None)
            .unwrap()
            .verified()
    );
}

/// An empty `else` and a data section without segments mean nothing, and loom
/// does not write them.
#[test]
fn an_empty_else_and_an_empty_data_section_pass() {
    let module = |body: &str| {
        wat::parse_str(format!(
            "(module (global $g (mut i32) (i32.const 0)) (func (export \"f\") (param i32)
               local.get 0 if i32.const 1 global.set $g {body} end))"
        ))
        .unwrap()
    };
    let (none, empty) = (module(""), module("else"));
    assert_ne!(none, empty);
    assert!(
        check_written_module(&empty, &none, None)
            .unwrap()
            .verified()
    );
    let full = module("else i32.const 2 global.set $g");
    assert!(!check_written_module(&full, &none, None).unwrap().verified());

    // The same address and size, written in more bytes than needed.
    let data = |segment: &[u8]| {
        let mut wasm = wat::parse_str("(module (memory 1))").unwrap();
        wasm.extend([11, segment.len() as u8 + 1, 1]);
        wasm.extend(segment);
        wasmparser::validate(&wasm).unwrap();
        wasm
    };
    let short = data(&[0, 0x41, 7, 0x0b, 1, 42]);
    let long = data(&[2, 0, 0x41, 0x87, 0, 0x0b, 0x81, 0, 42]);
    assert!(
        check_written_module(&long, &short, None)
            .unwrap()
            .verified()
    );
    let other_byte = data(&[0, 0x41, 7, 0x0b, 1, 43]);
    assert!(
        !check_written_module(&long, &other_byte, None)
            .unwrap()
            .verified()
    );

    let mut no_segments = none.clone();
    no_segments.extend([11, 1, 0]);
    wasmparser::validate(&no_segments).unwrap();
    assert!(
        check_written_module(&no_segments, &none, None)
            .unwrap()
            .verified()
    );
}

#[test]
fn an_element_segment_of_another_type_fails() {
    let module = |ty: &str| {
        wat::parse_str(format!(
            "(module (elem {ty}ref (ref.null {ty})) (func (export \"f\")))"
        ))
        .unwrap()
    };
    let (func, external) = (module("func"), module("extern"));
    assert!(check_written_module(&func, &func, None).unwrap().verified());
    assert!(
        !check_written_module(&external, &func, None)
            .unwrap()
            .verified()
    );
}
