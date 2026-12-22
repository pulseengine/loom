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

/// Run `loom optimize <input> -o <output>` with `args`; returns success,
/// stdout and stderr together, and whether the output exists.
fn optimize(name: &str, bytes: &[u8], args: &[&str]) -> (bool, String, bool) {
    let dir = std::env::temp_dir().join(format!("loom-verify-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (input, output) = (dir.join("in.wasm"), dir.join("out.wasm"));
    std::fs::write(&input, bytes).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_loom"))
        .arg("optimize")
        .arg(&input)
        .arg("-o")
        .arg(&output)
        .args(args)
        .output()
        .expect("run loom");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.success(), text, output.exists())
}

const PROVEN: &str = "every function proven equivalent";

#[test]
fn verify_refuses_a_component() {
    let component = wat::parse_str("(component (core module (func)))").unwrap();
    let (ok, text, written) = optimize("component", &component, &["--verify"]);
    assert!(!ok && !written, "{text}");
    assert!(text.contains("does not cover components"), "{text}");
    // Control: the same file without --verify is accepted.
    let (ok, text, _) = optimize("component-plain", &component, &[]);
    assert!(ok, "{text}");
}

#[test]
fn verify_refuses_islands() {
    let module = wat::parse_str("(module (func (export \"f\")))").unwrap();
    let (ok, text, written) = optimize("islands", &module, &["--verify", "--islands", "2"]);
    assert!(!ok && !written, "{text}");
    let (ok, text, _) = optimize("islands-plain", &module, &["--islands", "2"]);
    assert!(ok, "{text}");
}

/// Outputs that are the input unchanged are checked like any other.
#[test]
fn verify_also_checks_an_output_that_is_the_input() {
    // A function reference table with an open type: the table guard skips it.
    let skipped = wat::parse_str(
        "(module (type $t (sub (func))) (table 1 funcref) (elem (i32.const 0) func $f)
           (func $f (type $t)) (func (export \"g\") (result i32) i32.const 1))",
    )
    .unwrap();
    let (ok, text, written) = optimize("skipped", &skipped, &["--verify"]);
    assert!(text.contains("Module not optimized"), "{text}");
    assert!(ok && written, "{text}");
    assert!(text.contains(PROVEN), "{text}");
    assert!(text.contains("checked 2 of 2 functions"), "{text}");
}

/// With the output replacing the input, the check still compares against the
/// input as it was: it sees the function that function DCE removed.
#[test]
fn verify_compares_with_the_input_when_the_output_replaces_it() {
    let dir = std::env::temp_dir().join(format!("loom-verify-{}-inplace", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("same.wasm");
    let module = "(module (func) (func (export \"f\") (result i32) i32.const 1))";
    std::fs::write(&file, wat::parse_str(module).unwrap()).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_loom"))
        .arg("optimize")
        .arg(&file)
        .arg("-o")
        .arg(&file)
        .arg("--verify")
        .output()
        .expect("run loom");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{text}");
    assert!(
        text.contains("1 of 2 functions proven equivalent, 1 removed"),
        "{text}"
    );
    assert!(
        text.contains("checked 1 of 1 functions in the output"),
        "{text}"
    );
}
