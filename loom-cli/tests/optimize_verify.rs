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
    let binary = bytes.starts_with(b"\0asm");
    let input = dir.join(if binary { "in.wasm" } else { "in.wat" });
    let output = dir.join("out.wasm");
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

/// Text in and text out take the same care as binary: the type a function names
/// stays the same, also when another type has the same shape.
#[test]
fn text_input_and_output_keep_the_type_of_a_function() {
    let text = "(module (type $a (sub (func (result i32)))) (type $b (func (result i32)))
        (func (export \"f\") (type $a) i32.const 7) (func (export \"g\") (type $b) i32.const 8))";
    let binary = wat::parse_str(text).unwrap();
    let dir = std::env::temp_dir().join(format!("loom-text-types-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("in.wat"), text).unwrap();
    std::fs::write(dir.join("in.wasm"), &binary).unwrap();
    for input in ["in.wat", "in.wasm"] {
        for wat_output in [false, true] {
            let output = dir.join("out");
            let mut command = Command::new(env!("CARGO_BIN_EXE_loom"));
            command.arg("optimize").arg(dir.join(input));
            command.arg("-o").arg(&output).arg("--verify");
            if wat_output {
                command.arg("--wat");
            }
            let run = command.output().expect("run loom");
            assert!(
                run.status.success(),
                "{input}: {}",
                String::from_utf8_lossy(&run.stderr)
            );
            let written = wat::parse_bytes(&std::fs::read(&output).unwrap())
                .unwrap()
                .into_owned();
            let mut types: Vec<u32> = Vec::new();
            for payload in wasmparser::Parser::new(0).parse_all(&written) {
                if let wasmparser::Payload::FunctionSection(reader) = payload.unwrap() {
                    types.extend(reader.into_iter().map(|ty| ty.unwrap()));
                }
            }
            assert_eq!(types, [0, 1], "{input}, text output: {wat_output}");
        }
    }
}

/// Without functions in the output there is nothing to prove, and loom says so.
#[test]
fn verify_does_not_say_proven_without_functions() {
    let run = |name: &str, text: &str| {
        let (ok, out, written) = optimize(name, text.as_bytes(), &["--verify", "--allow-growth"]);
        assert!(ok && written, "{out}");
        (out.contains(PROVEN), out.contains("nothing to compare"))
    };
    assert_eq!(
        run("no-functions", "(module (memory (export \"m\") 1))"),
        (false, true)
    );
    assert_eq!(
        run("one-function", "(module (func (export \"f\")))"),
        (true, false)
    );
}

/// A component without core modules is refused, not written as an empty module,
/// also as text and when it holds custom sections.
#[test]
fn a_component_without_modules_is_refused() {
    let custom = "(component (@custom \"producers\" \"\\00\") (@custom \".debug_info\" \"0123\"))";
    for text in ["(component)", custom] {
        let binary = wat::parse_str(text).unwrap();
        for input in [text.as_bytes(), binary.as_slice()] {
            for args in [&[][..], &["--allow-growth"], &["--verify"]] {
                let (ok, out, written) = optimize("no-modules", input, args);
                assert!(!ok && !written, "{text} {args:?}: {out}");
                assert!(!out.contains("proven equivalent"), "{out}");
            }
        }
    }
}

/// The pass list loom prints with a counterexample turns the known false alarm
/// into a proof, so it has to stay a list loom accepts.
#[test]
fn the_hint_printed_with_a_counterexample_works() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../loom-core/tests/fixtures/table-dispatch.wasm");
    let input = std::fs::read(fixture).unwrap();
    let (ok, text, _) = optimize("false-alarm", &input, &["--verify", "--allow-growth"]);
    assert!(!ok && text.contains("counterexample found"), "{text}");
    let passes = text
        .lines()
        .find_map(|l| l.trim().strip_prefix("--passes "))
        .expect("the hint names the passes");
    let (ok, text, written) = optimize(
        "false-alarm-again",
        &input,
        &["--verify", "--allow-growth", "--passes", passes],
    );
    assert!(ok && written, "{text}");
}

#[test]
fn an_object_file_is_refused() {
    let module = |section: &str| {
        wat::parse_str(format!(
            "(module {section} (func (export \"run\") (result i32) i32.const 7))"
        ))
        .unwrap()
    };
    let (ok, _, _) = optimize("custom", &module("(@custom \"other\" \"\")"), &[]);
    assert!(ok, "control");
    for name in ["linking", "reloc.CODE"] {
        let wasm = module(&format!("(@custom \"{name}\" \"\")"));
        let (ok, text, written) = optimize("object", &wasm, &[]);
        assert!(!ok && !written, "{name}: {text}");
        assert!(text.contains("unsupported section"), "{name}: {text}");
    }
}
