//! A data segment keeps its address, whatever constant expression it is.

use loom_core::{encode::encode_wasm, parse::parse_wasm};

/// The address of every active data segment, as wasmparser reads it.
fn addresses(wasm: &[u8]) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    for payload in wasmparser::Parser::new(0).parse_all(wasm) {
        if let wasmparser::Payload::DataSection(segments) = payload.unwrap() {
            for segment in segments {
                if let wasmparser::DataKind::Active { offset_expr, .. } = segment.unwrap().kind {
                    out.push(
                        offset_expr
                            .get_operators_reader()
                            .into_iter()
                            .map(|op| format!("{:?}", op.unwrap()))
                            .collect(),
                    );
                }
            }
        }
    }
    out
}

#[test]
fn every_address_expression_is_kept() {
    for (memory, address) in [
        ("1", "i32.const 16"),
        ("1", "global.get $b"),
        ("1", "i32.const 8 i32.const 8 i32.add"),
        ("1", "global.get $b i32.const 8 i32.sub"),
        ("1", "global.get $b i32.const 2 i32.mul"),
        ("i64 1", "global.get $c i64.const 8 i64.add"),
        ("i64 1", "global.get $c i64.const 8 i64.sub"),
        ("i64 1", "global.get $c i64.const 2 i64.mul"),
    ] {
        let wasm = wat::parse_str(format!(
            "(module (global $b i32 (i32.const 16)) (global $c i64 (i64.const 16))
               (memory {memory}) (data (offset {address}) \"*\"))"
        ))
        .unwrap();
        let before = addresses(&wasm);
        assert_eq!(before.len(), 1);
        let written = encode_wasm(&parse_wasm(&wasm).unwrap()).unwrap();
        assert_eq!(addresses(&written), before, "{address}");
    }
}

/// Without the copied section loom writes the globals itself: start values are
/// kept in full, and one it cannot write is an error, not 0.
#[test]
fn global_start_values_are_kept_or_refused() {
    use loom_core::Instruction;
    let wasm = wat::parse_str(
        "(module (global $b i32 (i32.const 16)) (global i32 (i32.add (global.get $b) (i32.const 8))))",
    )
    .unwrap();
    let mut module = parse_wasm(&wasm).unwrap();
    module.global_section_bytes = None;
    let again = parse_wasm(&encode_wasm(&module).unwrap()).unwrap();
    assert_eq!(again.globals[1].init, module.globals[1].init);
    for bad in [vec![], vec![Instruction::I32Const(1), Instruction::Drop]] {
        module.globals[1].init = bad;
        assert!(encode_wasm(&module).is_err());
    }
}
