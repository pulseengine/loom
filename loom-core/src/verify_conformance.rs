//! Executor conformance: loom's exact executor against wasmtime.
//!
//! The translation validator trusts `encode_acyclic_function` to describe
//! what a function does. This module checks that description against a real
//! engine. For each function the executor models exactly (no loops, every
//! call to a defined function it executes by body, no indirect calls), it
//! runs wasmtime on concrete arguments, fixes the executor's inputs to the
//! same arguments, globals, memory and memory size, and asks the solver
//! whether the executor admits any outcome other than wasmtime's. A
//! satisfiable query is a disagreement and fails the test.
//!
//! The comparison is `acyclic_same`, the validator's own: results, globals,
//! memory sizes and every memory byte on a normal return, or the globals and
//! memory at the trap when wasmtime traps.

use super::*;
use std::path::{Path, PathBuf};
use wasmtime::{Engine, Instance, Store, Val};

const EXPORT_FUNC: &str = "__conf_f";
const EXPORT_GLOBAL: &str = "__conf_g";
const EXPORT_MEMORY: &str = "__conf_mem";
/// Memories with more non-zero bytes than this are not fixed as solver input.
const MAX_NONZERO_BYTES: usize = 4096;
const INPUTS_PER_FUNCTION: usize = 6;

#[derive(Default, Debug)]
struct Tally {
    modules: usize,
    modules_skipped: std::collections::BTreeMap<&'static str, usize>,
    functions: usize,
    functions_skipped: std::collections::BTreeMap<&'static str, usize>,
    compared: usize,
    nan_skipped: usize,
    trapped: usize,
    /// Functions where the executor allows outcomes besides wasmtime's.
    wider: std::collections::BTreeSet<String>,
    disagreements: Vec<String>,
}

enum Outcome {
    /// The executor allows exactly wasmtime's outcome.
    Exact,
    /// It allows wasmtime's outcome and others.
    Wider,
    Disagrees(String),
}

fn cond_bool(c: &Cond) -> Bool {
    match c {
        Cond::True => Bool::from_bool(true),
        Cond::False => Bool::from_bool(false),
        Cond::B(b) => b.clone(),
    }
}

/// Every call reachable from `body` goes to a defined function the executor
/// runs by body: no imports, no loops, at most one result, modelable, within
/// the depth limit. Then no call is opaque, and the executor is deterministic
/// in its inputs.
fn calls_all_by_body(
    body: &[Instruction],
    ctx: &VerificationSignatureContext,
    depth: usize,
) -> bool {
    body.iter().all(|i| match i {
        Instruction::Call(g) => match ctx.function_bodies.get(*g as usize) {
            Some(Some(callee)) => {
                depth + 1 < MAX_ACYCLIC_CALL_DEPTH
                    && !contains_any_loop(&callee.instructions)
                    && callee.signature.results.len() <= 1
                    && is_acyclic_modelable_body(&callee.instructions)
                    && calls_all_by_body(&callee.instructions, ctx, depth + 1)
            }
            _ => false,
        },
        Instruction::CallIndirect { .. } => false,
        Instruction::Block { body, .. } | Instruction::Loop { body, .. } => {
            calls_all_by_body(body, ctx, depth)
        }
        Instruction::If {
            then_body,
            else_body,
            ..
        } => calls_all_by_body(then_body, ctx, depth) && calls_all_by_body(else_body, ctx, depth),
        _ => true,
    })
}

/// Edge values first, then a fixed xorshift sequence; the same inputs on
/// every run.
fn input_value(t: crate::ValueType, k: usize, j: usize, rng: &mut u64) -> u64 {
    const EDGE32: [u64; 10] = [
        0,
        1,
        0xffff_ffff,
        2,
        0x8000_0000,
        0x7fff_ffff,
        31,
        32,
        0xff,
        0x8000,
    ];
    const EDGE64: [u64; 10] = [
        0,
        1,
        u64::MAX,
        2,
        1 << 63,
        (1 << 63) - 1,
        63,
        64,
        0xffff_ffff,
        1 << 32,
    ];
    const F32: [u64; 6] = [
        0x0000_0000,
        0x8000_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x7f80_0000,
        0x4f00_0000,
    ];
    const F64: [u64; 6] = [
        0,
        1 << 63,
        0x3ff0_0000_0000_0000,
        0xbff0_0000_0000_0000,
        0x7ff0_0000_0000_0000,
        0x41e0_0000_0000_0000,
    ];
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    let pick = (k * 7 + j * 3) % 10;
    let random = k % 2 == 1;
    match t {
        crate::ValueType::I32 if random => *rng & 0xffff_ffff,
        crate::ValueType::I32 => EDGE32[pick],
        crate::ValueType::I64 if random => *rng,
        crate::ValueType::I64 => EDGE64[pick],
        crate::ValueType::F32 => F32[pick % 6],
        crate::ValueType::F64 => F64[pick % 6],
    }
}

fn to_val(t: crate::ValueType, v: u64) -> Val {
    match t {
        crate::ValueType::I32 => Val::I32(v as u32 as i32),
        crate::ValueType::I64 => Val::I64(v as i64),
        crate::ValueType::F32 => Val::F32(v as u32),
        crate::ValueType::F64 => Val::F64(v),
    }
}

/// The value's bits and whether it is a NaN (whose bits wasm leaves open).
fn from_val(v: &Val) -> Option<(u64, u32, bool)> {
    Some(match v {
        Val::I32(x) => (*x as u32 as u64, 32, false),
        Val::I64(x) => (*x as u64, 64, false),
        Val::F32(b) => (*b as u64, 32, f32::from_bits(*b).is_nan()),
        Val::F64(b) => (*b, 64, f64::from_bits(*b).is_nan()),
        _ => return None,
    })
}

fn byte_array(bytes: &[u8]) -> Option<Array> {
    if bytes.iter().filter(|b| **b != 0).count() > MAX_NONZERO_BYTES {
        return None;
    }
    let mut a = Array::const_array(&Sort::bitvector(32), &BV::from_u64(0, 8));
    for (i, b) in bytes.iter().enumerate() {
        if *b != 0 {
            a = a.store(&BV::from_u64(i as u64, 32), &BV::from_u64(*b as u64, 8));
        }
    }
    Some(a)
}

/// Engine state readable through the added exports.
struct Snapshot {
    globals: Vec<(u64, u32, bool)>,
    memory: Option<(Vec<u8>, u64)>,
}

fn snapshot(
    store: &mut Store<()>,
    inst: &Instance,
    nglobals: usize,
    has_mem: bool,
) -> Option<Snapshot> {
    let mut globals = Vec::new();
    for g in 0..nglobals {
        let v = inst
            .get_global(&mut *store, &format!("{EXPORT_GLOBAL}{g}"))?
            .get(&mut *store);
        globals.push(from_val(&v)?);
    }
    let memory = if has_mem {
        let m = inst.get_memory(&mut *store, EXPORT_MEMORY)?;
        Some((m.data(&*store).to_vec(), m.size(&*store)))
    } else {
        None
    };
    Some(Snapshot { globals, memory })
}

/// The observation wasmtime produced, in the executor's shape.
fn observed(
    after: &Snapshot,
    result: Option<(u64, u32)>,
    trapped: bool,
) -> Option<AcyclicObservation> {
    let mut globals: Vec<BV> = after
        .globals
        .iter()
        .map(|(v, w, _)| BV::from_u64(*v, *w))
        .collect();
    let mut memory = Vec::new();
    // Without a memory the executor still carries memory 0, unconstrained
    // and untouched; the caller fills that part in from the executor's side.
    if let Some((bytes, pages)) = &after.memory {
        globals.push(BV::from_u64(*pages, 32));
        memory.push(byte_array(bytes)?);
    }
    Some(AcyclicObservation {
        assumed: Cond::True,
        trapped: if trapped { Cond::True } else { Cond::False },
        trap_globals: globals.clone(),
        trap_memory: memory.clone(),
        results: result.iter().map(|(v, w)| BV::from_u64(*v, *w)).collect(),
        globals,
        memory,
    })
}

fn check_module(path: &Path, bytes: &[u8], tally: &mut Tally, engine: &Engine) {
    let skip_module = |tally: &mut Tally, why: &'static str| {
        *tally.modules_skipped.entry(why).or_insert(0) += 1;
    };
    let wasm = if path.extension().is_some_and(|e| e == "wat") {
        match wat::parse_bytes(bytes) {
            Ok(w) => w.into_owned(),
            Err(_) => return skip_module(tally, "does not parse as wat"),
        }
    } else {
        bytes.to_vec()
    };
    let Ok(module) = crate::parse::parse_wasm(&wasm) else {
        return skip_module(tally, "loom does not parse it");
    };
    if !module.imports.is_empty() {
        return skip_module(tally, "has imports");
    }
    if module.memories.len() > 1
        || module
            .memories
            .iter()
            .any(|m| m.memory64 || m.shared || m.page_size_log2.is_some())
    {
        return skip_module(tally, "memory64, shared, custom pages or several memories");
    }
    let mut exported = module.clone();
    for i in 0..module.functions.len() {
        exported.exports.push(crate::Export {
            name: format!("{EXPORT_FUNC}{i}"),
            kind: crate::ExportKind::Func(i as u32),
        });
    }
    for i in 0..module.globals.len() {
        exported.exports.push(crate::Export {
            name: format!("{EXPORT_GLOBAL}{i}"),
            kind: crate::ExportKind::Global(i as u32),
        });
    }
    let has_mem = !module.memories.is_empty();
    if has_mem {
        exported.exports.push(crate::Export {
            name: EXPORT_MEMORY.to_string(),
            kind: crate::ExportKind::Memory(0),
        });
    }
    let Ok(out) = crate::encode::encode_wasm(&exported) else {
        return skip_module(tally, "loom does not re-encode it");
    };
    let Ok(compiled) = wasmtime::Module::new(engine, &out) else {
        return skip_module(tally, "wasmtime rejects it");
    };
    // Instantiation runs the start function and may trap; such modules have
    // no state to start from.
    if Instance::new(&mut Store::new(engine, ()), &compiled, &[]).is_err() {
        return skip_module(tally, "instantiation traps");
    }
    tally.modules += 1;

    let ctx = VerificationSignatureContext::from_module(&module);
    let by_body: std::collections::HashSet<u32> = (0..module.functions.len() as u32).collect();
    let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
    for (fi, func) in module.functions.iter().enumerate() {
        let skip = |tally: &mut Tally, why: &'static str| {
            *tally.functions_skipped.entry(why).or_insert(0) += 1;
        };
        if func.signature.results.len() > 1 {
            skip(tally, "several results");
            continue;
        }
        if contains_any_loop(&func.instructions) {
            skip(tally, "has a loop");
            continue;
        }
        if !is_acyclic_modelable_body(&func.instructions) {
            skip(tally, "outside the exact executor");
            continue;
        }
        if !calls_all_by_body(&func.instructions, &ctx, 0) {
            skip(tally, "a call the executor leaves opaque");
            continue;
        }
        tally.functions += 1;
        let common = local_types(func).len();
        let zext = std::collections::BTreeSet::new();
        for k in 0..INPUTS_PER_FUNCTION {
            let args: Vec<u64> = func
                .signature
                .params
                .iter()
                .enumerate()
                .map(|(j, t)| input_value(*t, k, j, &mut rng))
                .collect();
            let mut store = Store::new(engine, ());
            let inst = Instance::new(&mut store, &compiled, &[]).expect("instantiated above");
            let Some(before) = snapshot(&mut store, &inst, module.globals.len(), has_mem) else {
                skip(tally, "a global wasmtime cannot read as a number");
                break;
            };
            let f = inst
                .get_func(&mut store, &format!("{EXPORT_FUNC}{fi}"))
                .expect("exported above");
            let params: Vec<Val> = func
                .signature
                .params
                .iter()
                .zip(&args)
                .map(|(t, v)| to_val(*t, *v))
                .collect();
            let mut results: Vec<Val> = func
                .signature
                .results
                .iter()
                .map(|t| to_val(*t, 0))
                .collect();
            let trapped = f.call(&mut store, &params, &mut results).is_err();
            let after =
                snapshot(&mut store, &inst, module.globals.len(), has_mem).expect("read before");
            let result = if trapped {
                None
            } else {
                results
                    .first()
                    .map(|v| from_val(v).expect("numeric result"))
            };
            if result.is_some_and(|r| r.2) || after.globals.iter().any(|g| g.2) {
                tally.nan_skipped += 1;
                continue;
            }

            let cfg = z3_config_with_timeout();
            let verdict: Result<Outcome> = with_z3_config(&cfg, || {
                let exec = encode_acyclic_function(
                    func,
                    &ctx,
                    &by_body,
                    &LoopTable::new(),
                    common,
                    &zext,
                    "c",
                )?;
                let result_bits = result.map(|(v, w, _)| (v, w));
                let mut want = observed(&after, result_bits, trapped)
                    .ok_or_else(|| anyhow!("memory too large to fix"))?;
                if trapped {
                    // A trapping run returns nothing; keep the result shape.
                    want.results = exec.results.clone();
                }
                if !has_mem {
                    // Keep the executor's own memory term on both sides.
                    want.memory = exec.memory.clone();
                    want.trap_memory = exec.trap_memory.clone();
                    want.globals
                        .extend(exec.globals[want.globals.len()..].iter().cloned());
                    want.trap_globals
                        .extend(exec.trap_globals[want.trap_globals.len()..].iter().cloned());
                }
                let same = cond_bool(&acyclic_same(&exec, &want)?);
                let solver = Solver::new();
                for (j, (t, v)) in func.signature.params.iter().zip(&args).enumerate() {
                    let w = bv_width_for_value_type(*t);
                    solver.assert(BV::new_const(format!("param{j}"), w).eq(BV::from_u64(*v, w)));
                }
                for (g, (v, w, _)) in before.globals.iter().enumerate() {
                    solver.assert(BV::new_const(format!("global{g}"), *w).eq(BV::from_u64(*v, *w)));
                }
                if let Some((bytes, pages)) = &before.memory {
                    let init =
                        byte_array(bytes).ok_or_else(|| anyhow!("memory too large to fix"))?;
                    let mem = Array::new_const("memory", &Sort::bitvector(32), &Sort::bitvector(8));
                    solver.assert(mem.eq(&init));
                    solver.assert(BV::new_const("memory_size", 32).eq(BV::from_u64(*pages, 32)));
                }
                // The inputs must satisfy the executor's hypotheses, or the
                // comparison below holds vacuously.
                solver.push();
                solver.assert(cond_bool(&exec.assumed));
                if solver.check() != SatResult::Sat {
                    return Ok(Outcome::Disagrees(
                        "the executor's hypotheses exclude these inputs".into(),
                    ));
                }
                // Sound: the executor must allow what wasmtime did.
                solver.assert(same.clone());
                let excludes = match solver.check() {
                    SatResult::Unsat => true,
                    SatResult::Sat => false,
                    _ => return Ok(Outcome::Disagrees("solver unknown".into())),
                };
                solver.pop(1).expect("pop");
                if excludes {
                    return Ok(Outcome::Disagrees(format!(
                        "the executor excludes wasmtime's outcome ({})",
                        if trapped {
                            "trap".to_string()
                        } else {
                            format!("{result_bits:?}")
                        }
                    )));
                }
                // Exact: the executor allows nothing else. Allowing more is an
                // over-approximation the validator stays sound under.
                solver.assert(same.not());
                Ok(match solver.check() {
                    SatResult::Unsat => Outcome::Exact,
                    _ => Outcome::Wider,
                })
            });
            match verdict {
                Ok(Outcome::Exact) => {
                    tally.compared += 1;
                    tally.trapped += trapped as usize;
                }
                Ok(Outcome::Wider) => {
                    tally.compared += 1;
                    tally.trapped += trapped as usize;
                    tally.wider.insert(format!("{} func {fi}", path.display()));
                }
                Ok(Outcome::Disagrees(why)) => tally.disagreements.push(format!(
                    "{} func {fi} args {args:x?}: {why}",
                    path.display()
                )),
                Err(e) if e.to_string().contains("memory too large") => {
                    skip(tally, "memory too large to fix");
                    break;
                }
                Err(e) => tally.disagreements.push(format!(
                    "{} func {fi} args {args:x?}: executor error: {e}",
                    path.display()
                )),
            }
        }
    }
}

/// The modules inside a component, or the file itself.
fn modules_of(bytes: &[u8]) -> Vec<&[u8]> {
    if !wasmparser::Parser::is_component(bytes) {
        return vec![bytes];
    }
    wasmparser::Parser::new(0)
        .parse_all(bytes)
        .filter_map(|payload| match payload.expect("valid component") {
            wasmparser::Payload::ModuleSection {
                unchecked_range, ..
            } => Some(&bytes[crate::to_usize_range(unchecked_range).expect("in the file")]),
            _ => None,
        })
        .collect()
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// The shapes #607 pins, plus each executor feature in a form wasmtime
/// observes directly. Corpus modules mostly import their environment and are
/// skipped; these always run.
const SHAPES: &str = r#"
(module
  (global $g (mut i32) (i32.const 0))
  (global $h (mut i64) (i64.const 7))
  (memory 1)
  (data (i32.const 16) "\01\02\03\04\05\06\07\08")
  (func $set5 (global.set $g (i32.const 5)))
  (func (export "br_discard") (result i32)
    (block (i32.const 9) (br 0)) (i32.const 5))
  (func (export "br_table_discard") (param i32) (result i32)
    (block (i32.const 9) (local.get 0) (br_table 0 0)) (i32.const 5))
  (func (export "br_value") (param i32) (result i32)
    (block (result i32) (i32.const 1) (i32.const 2) (local.get 0) (br_if 0) (drop)))
  (func (export "global_across_call") (result i32)
    (global.set $g (i32.const 0)) (call $set5) (global.get $g))
  (func (export "global_written") (param i64) (result i64)
    (global.set $h (i64.add (global.get $h) (local.get 0))) (global.get $h))
  (func (export "div_traps") (param i32 i32) (result i32)
    (i32.div_s (local.get 0) (local.get 1)))
  (func (export "trap_after_store") (param i32) (result i32)
    (i32.store (i32.const 0) (local.get 0))
    (global.set $g (i32.const 3))
    (i32.div_u (i32.const 1) (local.get 0)))
  (func (export "load_data") (param i32) (result i64)
    (i64.load offset=16 (i32.and (local.get 0) (i32.const 7))))
  (func (export "load_oob") (param i32) (result i32)
    (i32.load (local.get 0)))
  (func (export "store_narrow") (param i32 i64)
    (i64.store16 offset=3 (i32.and (local.get 0) (i32.const 255)) (local.get 1)))
  (func (export "grow") (param i32) (result i32)
    (memory.grow (i32.and (local.get 0) (i32.const 3))))
  (func (export "size") (result i32) (memory.size))
  (func (export "if_else") (param i32 i32) (result i32)
    (if (result i32) (local.get 0)
      (then (i32.shl (local.get 1) (local.get 0)))
      (else (i32.rotr (local.get 1) (i32.const 33)))))
  (func (export "select_wide") (param i64 i64 i32) (result i64)
    (select (i64.shr_s (local.get 0) (local.get 1)) (i64.rem_u (local.get 0) (local.get 1)) (local.get 2)))
  (func (export "narrow_div") (param i32 i32) (result i64)
    (i64.div_u (i64.extend_i32_u (local.get 0)) (i64.extend_i32_u (local.get 1))))
  (func (export "wrap_extend") (param i64) (result i64)
    (i64.extend32_s (i64.extend_i32_s (i32.wrap_i64 (local.get 0)))))
  (func (export "unreachable_in_branch") (param i32) (result i32)
    (if (local.get 0) (then (unreachable))) (i32.const 4))
  (func (export "return_mid") (param i32) (result i32)
    (block (br_if 0 (local.get 0)) (return (i32.const 7))) (i32.const 8)))
"#;

fn report(t: &Tally) -> String {
    format!(
        "modules {} (skipped {:?}), functions {} (skipped {:?}), compared {} (traps {}), NaN skipped {}, wider {:?}, disagreements {}",
        t.modules,
        t.modules_skipped,
        t.functions,
        t.functions_skipped,
        t.compared,
        t.trapped,
        t.nan_skipped,
        t.wider,
        t.disagreements.len()
    )
}

#[test]
fn executor_agrees_with_wasmtime_on_shapes() {
    let engine = Engine::default();
    let mut t = Tally::default();
    check_module(Path::new("shapes.wat"), SHAPES.as_bytes(), &mut t, &engine);
    eprintln!("executor conformance, shapes: {}", report(&t));
    assert!(t.disagreements.is_empty(), "{:#?}", t.disagreements);
    // Every shape function is modelled exactly; none may drop out silently.
    assert_eq!(t.functions, 19, "{}", report(&t));
    assert!(
        t.compared >= 19 * (INPUTS_PER_FUNCTION - 1),
        "{}",
        report(&t)
    );
    assert!(t.trapped > 0, "no trapping run compared: {}", report(&t));
    // memory.grow may fail by the spec, so the executor allows -1 too.
    let wider: Vec<&str> = t.wider.iter().map(String::as_str).collect();
    assert_eq!(wider, ["shapes.wat func 11"], "{}", report(&t));
}

#[test]
fn executor_agrees_with_wasmtime_on_corpus() {
    let root = repo_root();
    let out = std::process::Command::new("git")
        .args(["ls-files", "*.wat", "*.wasm"])
        .current_dir(&root)
        .output()
        .expect("git ls-files");
    let files: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.starts_with("fuzz/"))
        .map(str::to_string)
        .collect();
    assert!(!files.is_empty(), "empty corpus");
    let engine = Engine::default();
    let mut t = Tally::default();
    let mut in_components = 0;
    for f in &files {
        let bytes = std::fs::read(root.join(f)).expect("read corpus file");
        let before = t.compared;
        for module in modules_of(&bytes) {
            check_module(Path::new(f), module, &mut t, &engine);
        }
        if wasmparser::Parser::is_component(&bytes) {
            in_components += t.compared - before;
        }
    }
    eprintln!(
        "executor conformance, corpus of {}: {}",
        files.len(),
        report(&t)
    );
    assert!(t.disagreements.is_empty(), "{:#?}", t.disagreements);
    // Floors at the counts measured when this test was added; a corpus or
    // executor change that drops functions out of the comparison fails here.
    assert!(t.functions >= 232, "{}", report(&t));
    assert!(t.compared >= 1392, "{}", report(&t));
    // The two component fixtures hold five functions.
    assert_eq!(in_components, 5 * INPUTS_PER_FUNCTION, "{}", report(&t));
    // The executor leaves the saturating float-to-int conversions
    // unconstrained: sound, not exact. Any other function that becomes wider
    // is a loss of precision to look at.
    let wider: Vec<&str> = t.wider.iter().map(String::as_str).collect();
    let expected: Vec<String> = (0..6)
        .map(|i| format!("tests/fixtures/spec-features/saturating_trunc.wat func {i}"))
        .collect();
    assert_eq!(wider, expected, "{}", report(&t));
}
