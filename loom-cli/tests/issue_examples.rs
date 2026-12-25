//! The published examples of #588 to #592, #594 to #596 and the call-order
//! module of #503, through the `loom` program as it ships: the output has to
//! compute what the input computes.
//!
//! Each example is wrong only above the verifier's size limit (2,000
//! instructions), so every module also runs padded beyond it. 1.6.0 returns
//! wrong results here with exit 0.

use std::path::{Path, PathBuf};
use std::process::Command;
use wasmtime::{Config, Engine, Extern, Instance, Module, Store, Trap, Val};

/// (fixture, export, argument lists)
type Example = (&'static str, &'static str, &'static [&'static [Val]]);

const NONE: &[&[Val]] = &[&[]];
const I32: &[&[Val]] = &[
    &[Val::I32(0)],
    &[Val::I32(1)],
    &[Val::I32(3)],
    &[Val::I32(100)],
    &[Val::I32(-1)],
    &[Val::I32(i32::MAX)],
];
const I64_I32: &[&[Val]] = &[
    &[Val::I64(0), Val::I32(0)],
    &[Val::I64(0), Val::I32(1)],
    &[Val::I64(0x0123_4567_0000_0000), Val::I32(0)],
    &[Val::I64(-1), Val::I32(1)],
    &[Val::I64(1 << 32), Val::I32(0)],
];
const I32_X3: &[&[Val]] = &[
    &[Val::I32(0), Val::I32(0), Val::I32(0)],
    &[Val::I32(1), Val::I32(2), Val::I32(3)],
    &[Val::I32(100), Val::I32(5), Val::I32(6)],
    &[Val::I32(-1), Val::I32(7), Val::I32(8)],
];

const EXAMPLES: &[Example] = &[
    ("503", "f", NONE),
    ("588a", "f", I32),
    ("588b", "f", I32),
    ("589a", "f", NONE),
    ("590a", "f", I32),
    ("591a", "nonconst_store", I32),
    ("591a", "overlap", NONE),
    ("591a", "fill", NONE),
    ("592a", "f", I32),
    ("594a", "f", NONE),
    ("595a", "g", NONE),
    ("595a", "f", I64_I32),
    ("596a", "f", I32_X3),
];

const PASSES: &[&str] = &[
    "directize",
    "inline",
    "forward-carrier",
    "narrow-div",
    "dce-functions",
    "precompute",
    "constant-folding",
    "canonicalize",
    "egraph",
    "peephole-synth",
    "cse",
    "advanced",
    "branches",
    "dce",
    "merge-blocks",
    "vacuum",
    "simplify-locals",
    "dead-stores",
    "dead-locals",
    "vacuum-final",
];

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/issue-examples")
}

/// The template with its padding filled in: `PAD` is `nops` nops, `PADX` a
/// chain of xors on local 0 that no pass can fold. The files end in `.wat.in`
/// because scripts/recheck_corpus.sh optimizes every `.wat` file, and a
/// template does not parse.
fn module(name: &str, nops: usize) -> Vec<u8> {
    let text = std::fs::read_to_string(fixtures().join(format!("{name}.wat.in"))).unwrap();
    let xors = "local.get 0 local.get 0 i32.const 7 i32.rotl i32.xor local.set 0 ".repeat(nops / 5);
    let text = text
        .replace("PADX", &xors)
        .replace("PAD", &"nop ".repeat(nops));
    wat::parse_str(&text).unwrap()
}

/// Results, exported globals and memory after each call on a fresh instance.
fn behaviour(engine: &Engine, wasm: &[u8], name: &str) -> Vec<String> {
    let module = Module::new(engine, wasm).expect("valid module");
    let mut seen = Vec::new();
    for (_, export, inputs) in EXAMPLES.iter().filter(|e| e.0 == name) {
        for args in *inputs {
            let mut store = Store::new(engine, ());
            store.set_fuel(10_000_000).unwrap();
            let instance = Instance::new(&mut store, &module, &[]).expect("instantiate");
            let f = instance.get_func(&mut store, export).expect("export");
            let mut results = vec![Val::I32(0); f.ty(&store).results().len()];
            let end = match f.call(&mut store, args, &mut results) {
                Ok(()) => format!("{results:?}"),
                Err(e) => format!("{:?}", e.downcast_ref::<Trap>()),
            };
            let exports: Vec<Extern> = instance
                .exports(&mut store)
                .map(|e| e.into_extern())
                .collect();
            let mut state = format!("{export}{args:?} = {end}");
            for export in exports {
                match export {
                    Extern::Global(g) => state += &format!(", {:?}", g.get(&mut store)),
                    Extern::Memory(m) => {
                        for (at, byte) in
                            m.data(&store).iter().enumerate().filter(|(_, b)| **b != 0)
                        {
                            state += &format!(" {at}:{byte}");
                        }
                    }
                    _ => {}
                }
            }
            seen.push(state);
        }
    }
    assert!(!seen.is_empty(), "{name} has no calls");
    seen
}

/// Runs `loom optimize` with `args` on every example of one size; returns the
/// cases whose output computes something else, and how many outputs changed.
fn check(nops: usize, args: &[&str]) -> (Vec<String>, usize) {
    let dir = tempdir(&format!("{nops}-{}", args.join("")));
    let engine = Engine::new(Config::new().consume_fuel(true)).unwrap();
    let mut names: Vec<&str> = EXAMPLES.iter().map(|e| e.0).collect();
    names.dedup();
    let (mut wrong, mut changed) = (Vec::new(), 0);
    for name in names {
        let input = module(name, nops);
        let (from, to) = (dir.join("in.wasm"), dir.join(format!("{name}.wasm")));
        std::fs::write(&from, &input).unwrap();
        let run = loom()
            .arg("optimize")
            .arg(&from)
            .arg("-o")
            .arg(&to)
            .args(["--attestation", "false"])
            .args(args)
            .output()
            .expect("run loom");
        assert!(run.status.success(), "{name} {nops} {args:?}: {run:?}");
        let output = std::fs::read(&to).expect("loom wrote its output");
        changed += usize::from(output != input);
        let (want, got) = (
            behaviour(&engine, &input, name),
            behaviour(&engine, &output, name),
        );
        for (want, got) in want.iter().zip(&got).filter(|(w, g)| w != g) {
            wrong.push(format!("{name} {nops} {args:?}: {want}, loom: {got}"));
        }
    }
    (wrong, changed)
}

/// The program under test: the one built with this test, or the command in
/// `LOOM_UNDER_TEST` (words separated by spaces), such as a wasmtime call
/// that runs a released `loom.wasm`.
fn loom() -> Command {
    let Ok(line) = std::env::var("LOOM_UNDER_TEST") else {
        return Command::new(env!("CARGO_BIN_EXE_loom"));
    };
    let mut words = line.split_whitespace();
    let mut command = Command::new(words.next().expect("LOOM_UNDER_TEST is empty"));
    command.args(words);
    command
}

/// Whether the program under test was built with a solver: as this test was,
/// or as `LOOM_UNDER_TEST_SOLVER` (`yes` or `no`) says for another program.
fn has_solver() -> bool {
    match std::env::var("LOOM_UNDER_TEST_SOLVER").as_deref() {
        Ok("yes") => true,
        Ok("no") => false,
        Ok(other) => panic!("LOOM_UNDER_TEST_SOLVER is {other:?}, not yes or no"),
        Err(_) => cfg!(feature = "verification"),
    }
}

fn tempdir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("loom-examples-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn assert_right(nops: usize, args: &[&str]) {
    let (wrong, changed) = check(nops, args);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    // Without a solver nothing may change, so only the results count there.
    if has_solver() {
        assert!(changed > 0, "loom changed no example, nothing was tested");
    }
}

#[test]
fn the_call_order_module_returns_two() {
    let engine = Engine::new(Config::new().consume_fuel(true)).unwrap();
    let seen = behaviour(&engine, &module("503", 0), "503");
    assert!(seen[0].contains("F32(1073741824)"), "{seen:?}");
}

#[test]
fn small_examples_keep_their_results() {
    assert_right(0, &[]);
    if has_solver() {
        assert_right(0, &["--verify"]);
    }
}

#[test]
fn examples_above_the_size_limit_keep_their_results() {
    assert_right(2100, &[]);
    assert_right(4200, &["--allow-growth"]);
}

#[test]
fn examples_above_the_size_limit_keep_their_results_with_verify() {
    if has_solver() {
        assert_right(2100, &["--verify"]);
    }
}

#[test]
fn each_pass_alone_keeps_the_results() {
    let wrong: Vec<String> = std::thread::scope(|s| {
        let runs: Vec<_> = PASSES
            .chunks(5)
            .map(|chunk| {
                s.spawn(move || {
                    chunk
                        .iter()
                        .flat_map(|pass| check(2100, &["--passes", pass]).0)
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        runs.into_iter().flat_map(|r| r.join().unwrap()).collect()
    });
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A build without a solver says that it keeps no changed function; one with a
/// solver has no reason to.
#[test]
fn only_a_build_without_a_solver_says_so() {
    let dir = tempdir("notice");
    let (from, to) = (dir.join("in.wasm"), dir.join("out.wasm"));
    std::fs::write(&from, module("592a", 0)).unwrap();
    let run = loom()
        .arg("optimize")
        .arg(&from)
        .arg("-o")
        .arg(&to)
        .output()
        .expect("run loom");
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "{stderr}");
    assert_eq!(
        stderr.contains("built without a solver"),
        !has_solver(),
        "{stderr}"
    );
}
