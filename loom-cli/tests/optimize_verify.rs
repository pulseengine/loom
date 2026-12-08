//! `loom optimize --verify` accounts for functions removed by function DCE
//! (#573). Until 1.5.4 a changed function count was reported as
//! "counterexample found" and the command exited 1, although nothing had been
//! refuted. The library tests in loom-core/tests/module_check.rs pin the
//! fail-closed side (an undecided function, a planted miscompile after it).

use std::process::Command;

#[test]
fn removed_functions_are_accounted_for_and_verify_passes() {
    let dir = std::env::temp_dir().join(format!("loom-573-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("dead.wat");
    std::fs::write(
        &input,
        r#"(module
  (func (export "f") (result i32) call 2 i32.const 1 i32.add)
  (func (result i32) i32.const 7)
  (func (result i32) i32.const 2 i32.const 3 i32.add))"#,
    )
    .unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_loom"))
        .arg("optimize")
        .arg(&input)
        .arg("-o")
        .arg(dir.join("dead.out.wasm"))
        .args(["--verify", "--attestation", "false"])
        .output()
        .expect("run loom");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        stdout.contains("removed as unreferenced, 0 not verified, 0 refuted"),
        "{stdout}"
    );
    assert!(!stdout.contains("counterexample"), "{stdout}");
}
