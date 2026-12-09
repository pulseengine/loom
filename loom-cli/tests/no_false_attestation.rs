//! `loom optimize` must not claim an attestation it does not write (#576).
//!
//! Until 1.5.4 it printed "✓ Attestation added to custom section", but the
//! encoder strips every `wsc.*` custom section, so the output never carried
//! one. Until a reproducible attestation is written, the command neither
//! prints the claim nor emits a `wsc.*` section.

use std::process::Command;

#[test]
fn no_attestation_is_claimed_or_written() {
    let dir = std::env::temp_dir().join(format!("loom-576-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("a.wat");
    let output = dir.join("a.wasm");
    std::fs::write(
        &input,
        r#"(module (func (export "f") (result i32) i32.const 2 i32.const 3 i32.add))"#,
    )
    .unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_loom"))
        .arg("optimize")
        .arg(&input)
        .arg("-o")
        .arg(&output)
        .output()
        .expect("run loom");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{stdout}");
    assert!(!stdout.to_lowercase().contains("attestation"), "{stdout}");
    let wasm = std::fs::read(&output).unwrap();
    for payload in wasmparser::Parser::new(0).parse_all(&wasm) {
        if let wasmparser::Payload::CustomSection(s) = payload.unwrap() {
            assert!(
                !s.name().starts_with("wsc."),
                "unexpected section {}",
                s.name()
            );
        }
    }
}
