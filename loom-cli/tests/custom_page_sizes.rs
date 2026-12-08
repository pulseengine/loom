//! `loom optimize` reads, optimizes and writes a module with one-byte pages
//! (#457), the shape `meld fuse --memory-page-size 1` produces. The CLI's
//! final validation must accept the same features the parser does; 1.5.4
//! refused to parse the module, and a first fix still refused to write it.

use std::process::Command;

#[test]
fn optimize_keeps_one_byte_pages() {
    let dir = std::env::temp_dir().join(format!("loom-457-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("paged.wat");
    let output = dir.join("paged.out.wasm");
    std::fs::write(
        &input,
        r#"(module
  (memory (export "memory") 27232 27232 (pagesize 1))
  (func (export "f") (param i32) (result i32)
    local.get 0
    i32.load offset=16
    i32.const 2
    i32.const 3
    i32.add
    i32.add))"#,
    )
    .unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_loom"))
        .arg("optimize")
        .arg(&input)
        .arg("-o")
        .arg(&output)
        .args(["--verify", "--attestation", "false"])
        .output()
        .expect("run loom");
    assert!(
        out.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let wasm = std::fs::read(&output).unwrap();
    let mut pages = Vec::new();
    for payload in wasmparser::Parser::new(0).parse_all(&wasm) {
        if let wasmparser::Payload::MemorySection(r) = payload.unwrap() {
            for m in r {
                let m = m.unwrap();
                pages.push((m.initial, m.maximum, m.page_size_log2));
            }
        }
    }
    assert_eq!(pages, vec![(27232, Some(27232), Some(0))]);
}
