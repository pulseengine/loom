//! `loom optimize --proven-safe FILE` (#581) lists the literal-address
//! accesses of the written module that lie within the declared minimum memory,
//! keyed to the written bytes, and leaves out an access past the end.

use std::process::Command;

#[test]
fn lists_in_bounds_literal_accesses_of_the_written_module() {
    let dir = std::env::temp_dir().join(format!("loom-581-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("lit.wat");
    let output = dir.join("lit.out.wasm");
    let list = dir.join("lit.safe.json");
    std::fs::write(
        &input,
        r#"(module
  (memory (export "memory") 64 64 (pagesize 1))
  (func (export "inside") (result i32)
    i32.const 60
    i32.load)
  (func (export "past_end") (result i32)
    i32.const 61
    i32.load)
  (func (export "put") (param i32)
    i32.const 8
    local.get 0
    i32.store16))"#,
    )
    .unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_loom"))
        .arg("optimize")
        .arg(&input)
        .arg("-o")
        .arg(&output)
        .arg("--proven-safe")
        .arg(&list)
        .args(["--attestation", "false"])
        .output()
        .expect("run loom");
    assert!(
        out.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&list).unwrap()).unwrap();
    assert_eq!(doc["schema"], "scry/safe-accesses/v1");
    assert_eq!(doc["memory_min_bytes"], 64);

    // The hash names the bytes on disk.
    let wasm = std::fs::read(&output).unwrap();
    let hash = sha256_hex(&wasm);
    assert_eq!(doc["module_sha256"], hash.as_str());

    // Each entry names a load or store of the stated width in the written
    // module; the access at 61..65 of a 64-byte memory is not listed.
    let bodies = operator_names(&wasm);
    let entries = doc["proven_safe"].as_array().unwrap();
    let mut got: Vec<(u64, String, u64)> = entries
        .iter()
        .map(|e| {
            let func = e["func"].as_u64().unwrap();
            let pc = e["pc"].as_u64().unwrap() as usize;
            assert_eq!(bodies[func as usize][pc], e["op"].as_str().unwrap());
            (
                func,
                e["op"].as_str().unwrap().to_string(),
                e["width"].as_u64().unwrap(),
            )
        })
        .collect();
    got.sort();
    assert_eq!(
        got,
        vec![
            (0, "i32.load".to_string(), 4),
            (2, "i32.store16".to_string(), 2)
        ]
    );
}

#[test]
fn refuses_text_output() {
    let out = Command::new(env!("CARGO_BIN_EXE_loom"))
        .args([
            "optimize",
            "unused.wat",
            "--wat",
            "--proven-safe",
            "unused.json",
        ])
        .output()
        .expect("run loom");
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--proven-safe describes binary output"));
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Operator mnemonics per defined function, for the loads and stores the test
/// uses; every other operator maps to "other".
fn operator_names(wasm: &[u8]) -> Vec<Vec<&'static str>> {
    let mut bodies = Vec::new();
    for payload in wasmparser::Parser::new(0).parse_all(wasm) {
        if let wasmparser::Payload::CodeSectionEntry(body) = payload.unwrap() {
            let names = body
                .get_operators_reader()
                .unwrap()
                .into_iter()
                .map(|op| match op.unwrap() {
                    wasmparser::Operator::I32Load { .. } => "i32.load",
                    wasmparser::Operator::I32Store16 { .. } => "i32.store16",
                    _ => "other",
                })
                .collect();
            bodies.push(names);
        }
    }
    bodies
}
