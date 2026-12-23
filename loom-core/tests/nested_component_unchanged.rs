//! A component inside a component is copied byte for byte; the modules beside it
//! are optimized.

use loom_core::component_optimizer::optimize_component;
use wasmparser::{Parser, Payload};

const MODULE: &str =
    "(core module (func (export \"a\") (result i32) i32.const 1 i32.const 2 i32.add)
    (func i32.const 1 drop i32.const 2 drop i32.const 3 drop))";

/// The bytes of the nested components, the bytes of the outer modules and the
/// names of the outer exports.
fn outer_parts(wasm: &[u8]) -> (Vec<Vec<u8>>, Vec<Vec<u8>>, Vec<String>) {
    let (mut nested, mut modules, mut exports) = (Vec::new(), Vec::new(), Vec::new());
    let mut end = 0;
    for payload in Parser::new(0).parse_all(wasm) {
        let bytes = |r: &std::ops::Range<u64>| wasm[r.start as usize..r.end as usize].to_vec();
        match payload.unwrap() {
            Payload::ComponentSection {
                unchecked_range: r, ..
            } if r.start >= end => {
                end = r.end;
                nested.push(bytes(&r));
            }
            Payload::ModuleSection {
                unchecked_range: r, ..
            } if r.start >= end => {
                end = r.end;
                modules.push(bytes(&r));
            }
            Payload::ComponentExportSection(r) if r.range().start >= end => {
                exports.extend(r.into_iter().map(|e| e.unwrap().name.name.to_string()));
            }
            _ => {}
        }
    }
    (nested, modules, exports)
}

/// The export behind the nested component has every length in turn, so one of
/// them equals the bytes a change inside would save.
#[test]
fn a_nested_component_and_what_follows_it_stay_the_same() {
    for length in 1..60 {
        let name = "e".repeat(length);
        let wasm = wat::parse_str(format!(
            "(component (import \"f\" (func)) {MODULE}
               (component (import \"f\" (func)) {MODULE}) (export \"{name}\" (func 0)))"
        ))
        .unwrap();
        let (out, _) = optimize_component(&wasm).unwrap();
        let (before, after) = (outer_parts(&wasm), outer_parts(&out));
        assert_eq!(before.0.len(), 1);
        assert_eq!(before.0, after.0, "nested component, {length}");
        assert_eq!(after.2, [name], "export");
        assert!(
            after.1[0].len() < before.1[0].len(),
            "the outer module shrinks"
        );
    }
}

/// With modules only inside nested components there is nothing to optimize.
#[test]
fn only_nested_modules_is_an_error() {
    let wasm = wat::parse_str(format!(
        "(component (import \"f\" (func)) (component {MODULE}) (export \"eeeeeeee\" (func 0)))"
    ))
    .unwrap();
    let error = format!("{:#}", optimize_component(&wasm).unwrap_err());
    assert!(error.contains("no core modules outside"), "{error}");
}

/// `linking` and `reloc.*` hold offsets into the input's code.
#[test]
fn linker_sections_are_left_out_of_an_optimized_module() {
    let names = |wasm: &[u8]| -> Vec<String> {
        Parser::new(0)
            .parse_all(wasm)
            .filter_map(|p| match p.unwrap() {
                Payload::CustomSection(r) => Some(r.name().to_string()),
                _ => None,
            })
            .collect()
    };
    let sections =
        r#"(@custom "linking" "\02") (@custom "reloc.CODE" "\00\00") (@custom "kept" "")"#;
    let module = MODULE.replacen("(core module", &format!("(core module {sections}"), 1);
    let wasm = wat::parse_str(format!("(component {module})")).unwrap();
    assert_eq!(names(&wasm), ["linking", "reloc.CODE", "kept"]);
    let (out, _) = optimize_component(&wasm).unwrap();
    assert!(outer_parts(&out).1[0].len() < outer_parts(&wasm).1[0].len());
    let left: Vec<_> = names(&out)
        .into_iter()
        .filter(|n| n != "producers")
        .collect();
    assert_eq!(left, ["kept"]);
}
