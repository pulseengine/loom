//! The official WebAssembly core test suite (`tests/spec`) through the `loom`
//! command: every program is compared before and after, once as a core module
//! and once inside a component.
//!
//! - Parts: every section except code and custom sections must be the same.
//! - Behaviour: every instantiation, call and global read of the suite must
//!   have the same outcome in wasmtime.
//!
//! Allowed differences, and nothing else: loom removes unused functions, so
//! function numbers change; two type numbers may stand for the same type; a
//! NaN result may have other bits. Inside a component, loom merges imports
//! listed twice with the same names and type, and puts function imports first.
//!
//! A program loom refuses is counted, not compared. `MIN_WRITTEN` keeps the
//! test from passing because loom refuses everything.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use wasmparser::{ExternalKind, Operator, Parser, Payload, TypeRef};
use wasmtime::{
    Config, Engine, ExternRef, Func, Global, GlobalType, Instance, Linker, Memory, MemoryType,
    Module, Mutability, Ref, RefType, Store, Table, TableType, Trap, Val, ValType,
};
use wast::core::WastArgCore;
use wast::{QuoteWat, WastArg, WastDirective, WastExecute, WastInvoke};

/// Programs loom writes, at least: a new refusal must be a decision.
const MIN_WRITTEN_MODULES: usize = 1521;
const MIN_WRITTEN_COMPONENTS: usize = 1980;
/// Outcomes compared, at least.
const MIN_OUTCOMES: usize = 35_000;
/// Programs loom changed, at least; without a change there is nothing to test.
const MIN_CHANGED_MODULES: usize = 620;
const MIN_CHANGED_COMPONENTS: usize = 920;

// ---- parts -----------------------------------------------------------------

/// Every part of a module except code and custom sections, one line each.
/// Function numbers are replaced by the function's type. With `merged`, an
/// import listed twice counts once and function imports come first.
fn parts(wasm: &[u8], merged: bool) -> Result<Vec<String>, wasmparser::BinaryReaderError> {
    let mut out = Vec::new();
    // Per type number, a number that is the same for the same type: standalone
    // final types without a supertype are the same when written the same.
    let mut types: Vec<usize> = Vec::new();
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut functions: Vec<usize> = Vec::new();
    // Per memory number, the first memory that is the same import.
    let mut memories: Vec<u32> = Vec::new();
    let expr = |e: &wasmparser::ConstExpr, functions: &[usize]| {
        let mut ops = Vec::new();
        for op in e.get_operators_reader() {
            ops.push(match op? {
                Operator::RefFunc { function_index } => {
                    format!(
                        "ref.func of type {:?}",
                        functions.get(function_index as usize)
                    )
                }
                op => format!("{op:?}"),
            });
        }
        Ok::<_, wasmparser::BinaryReaderError>(ops.join(" "))
    };
    for payload in Parser::new(0).parse_all(wasm) {
        match payload? {
            Payload::TypeSection(reader) => {
                for group in reader {
                    let group: Vec<_> = group?.into_types().collect();
                    out.push(format!("type {group:?}"));
                    let alone =
                        group.len() == 1 && group[0].is_final && group[0].supertype_idxs.is_empty();
                    for ty in &group {
                        let number = types.len();
                        types.push(if alone {
                            *seen.entry(format!("{ty:?}")).or_insert(number)
                        } else {
                            number
                        });
                    }
                }
            }
            Payload::ImportSection(reader) => {
                let mut lines: Vec<(bool, String)> = Vec::new();
                let mut first: HashMap<String, u32> = HashMap::new();
                for import in reader.into_imports() {
                    let import = import?;
                    let line = format!("import {import:?}");
                    let function = match import.ty {
                        TypeRef::Func(ty) | TypeRef::FuncExact(ty) => {
                            functions.push(types[ty as usize]);
                            true
                        }
                        _ => false,
                    };
                    if let TypeRef::Memory(_) = import.ty {
                        let number = memories.len() as u32;
                        let same = *first.entry(line.clone()).or_insert(number);
                        memories.push(if merged { same } else { number });
                    }
                    if !(merged && lines.iter().any(|(_, l)| *l == line)) {
                        lines.push((function, line));
                    }
                }
                if merged {
                    lines.sort_by_key(|(function, _)| !function);
                }
                out.extend(lines.into_iter().map(|(_, line)| line));
            }
            Payload::FunctionSection(reader) => {
                for ty in reader {
                    functions.push(types[ty? as usize]);
                }
            }
            Payload::TableSection(reader) => {
                for table in reader {
                    let table = table?;
                    let init = match &table.init {
                        wasmparser::TableInit::RefNull => "null".to_string(),
                        wasmparser::TableInit::Expr(e) => expr(e, &functions)?,
                    };
                    out.push(format!("table {:?} {init}", table.ty));
                }
            }
            Payload::MemorySection(reader) => {
                for memory in reader {
                    memories.push(memories.len() as u32);
                    out.push(format!("memory {:?}", memory?));
                }
            }
            Payload::TagSection(reader) => {
                for tag in reader {
                    out.push(format!("tag {:?}", tag?));
                }
            }
            Payload::GlobalSection(reader) => {
                for global in reader {
                    let global = global?;
                    let init = expr(&global.init_expr, &functions)?;
                    out.push(format!("global {:?} {init}", global.ty));
                }
            }
            Payload::ExportSection(reader) => {
                for export in reader {
                    let export = export?;
                    out.push(match export.kind {
                        ExternalKind::Func | ExternalKind::FuncExact => format!(
                            "export {:?} function of type {:?}",
                            export.name,
                            functions.get(export.index as usize)
                        ),
                        ExternalKind::Memory => format!(
                            "export {:?} memory {:?}",
                            export.name,
                            memories.get(export.index as usize)
                        ),
                        _ => format!("export {export:?}"),
                    });
                }
            }
            Payload::StartSection { func, .. } => {
                out.push(format!("start of type {:?}", functions.get(func as usize)));
            }
            Payload::ElementSection(reader) => {
                for element in reader {
                    let element = element?;
                    let kind = match &element.kind {
                        wasmparser::ElementKind::Active {
                            table_index,
                            offset_expr,
                        } => format!(
                            "table {} at {}",
                            table_index.unwrap_or(0),
                            expr(offset_expr, &functions)?
                        ),
                        wasmparser::ElementKind::Passive => "passive".to_string(),
                        wasmparser::ElementKind::Declared => "declared".to_string(),
                    };
                    let mut items = Vec::new();
                    match &element.items {
                        wasmparser::ElementItems::Functions(reader) => {
                            for function in reader.clone() {
                                items.push(format!(
                                    "ref.func of type {:?} End",
                                    functions.get(function? as usize)
                                ));
                            }
                        }
                        wasmparser::ElementItems::Expressions(_, reader) => {
                            for item in reader.clone() {
                                items.push(expr(&item?, &functions)?);
                            }
                        }
                    }
                    out.push(format!("element {kind} {items:?}"));
                }
            }
            Payload::DataSection(reader) => {
                for data in reader {
                    let data = data?;
                    let kind = match &data.kind {
                        wasmparser::DataKind::Active {
                            memory_index,
                            offset_expr,
                        } => format!(
                            "memory {:?} at {}",
                            memories.get(*memory_index as usize),
                            expr(offset_expr, &functions)?
                        ),
                        wasmparser::DataKind::Passive => "passive".to_string(),
                    };
                    out.push(format!("data {kind} {:?}", data.data));
                }
            }
            _ => {}
        }
    }
    Ok(out)
}

/// The first part that differs, or `None`.
fn first_difference(before: &[u8], after: &[u8], merged: bool) -> Option<String> {
    let after = match parts(after, merged) {
        Ok(parts) => parts,
        Err(e) => return Some(format!("the written module cannot be read: {e}")),
    };
    let before = parts(before, merged).expect("read the suite's program");
    let none = String::from("nothing");
    (0..before.len().max(after.len()))
        .map(|i| {
            (
                before.get(i).unwrap_or(&none),
                after.get(i).unwrap_or(&none),
            )
        })
        .find(|(b, a)| b != a)
        .map(|(b, a)| format!("{b:.200} became {a:.200}"))
}

// ---- loom ------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Wrap {
    Module,
    Component,
}

/// A component that holds `module` and nothing else.
fn component(module: &[u8]) -> Vec<u8> {
    let mut out = b"\0asm\x0d\0\x01\0\x01".to_vec();
    let mut len = module.len();
    while len > 0x7f {
        out.push((len & 0x7f) as u8 | 0x80);
        len >>= 7;
    }
    out.push(len as u8);
    out.extend_from_slice(module);
    out
}

/// loom's output for `wasm`, or `None` when loom refuses it.
fn through_loom(wasm: &[u8], wrap: Wrap, at: &Path) -> Result<Option<Vec<u8>>, String> {
    let (input, output) = (at.with_extension("in.wasm"), at.with_extension("out.wasm"));
    let bytes = match wrap {
        Wrap::Module => wasm.to_vec(),
        Wrap::Component => component(wasm),
    };
    std::fs::write(&input, bytes).expect("write input");
    // Without `--allow-growth` loom copies the input when its own output would
    // be larger, and the test would compare copies.
    let run = Command::new(env!("CARGO_BIN_EXE_loom"))
        .args(["optimize", "--allow-growth"])
        .arg(&input)
        .arg("-o")
        .arg(&output)
        .output()
        .expect("run loom");
    let written = std::fs::read(&output).ok();
    let _ = std::fs::remove_file(&input);
    let _ = std::fs::remove_file(&output);
    let stderr = String::from_utf8_lossy(&run.stderr);
    if !matches!(run.status.code(), Some(0 | 1)) || stderr.contains("panicked at") {
        return Err(format!("loom crashed: {stderr:.300}"));
    }
    if !run.status.success() {
        return match written {
            None => Ok(None),
            Some(_) => Err(format!("loom failed and wrote a file: {stderr:.300}")),
        };
    }
    let written = written.ok_or("loom succeeded without writing a file")?;
    if wrap == Wrap::Module {
        return Ok(Some(written));
    }
    for payload in Parser::new(0).parse_all(&written) {
        if let Payload::ModuleSection {
            unchecked_range: range,
            ..
        } = payload.map_err(|e| e.to_string())?
        {
            return Ok(Some(
                written[range.start as usize..range.end as usize].to_vec(),
            ));
        }
    }
    Err("the written component has no module".to_string())
}

// ---- behaviour -------------------------------------------------------------

/// One run of a suite file: its instances and what each command did.
struct Run {
    store: Store<()>,
    linker: Linker<()>,
    named: HashMap<String, Instance>,
    current: Option<Instance>,
    outcomes: Vec<String>,
}

fn engine() -> Engine {
    let mut config = Config::new();
    config
        .wasm_gc(true)
        .wasm_function_references(true)
        .wasm_exceptions(true)
        .wasm_memory64(true)
        .wasm_multi_memory(true)
        .wasm_tail_call(true)
        .wasm_extended_const(true)
        // The recursion tests run until the stack is full.
        .max_wasm_stack(256 << 10);
    Engine::new(&config).expect("engine")
}

fn failure(e: &wasmtime::Error) -> String {
    match e.downcast_ref::<Trap>() {
        Some(trap) => format!("trap: {trap}"),
        None => "failed without a trap".to_string(),
    }
}

impl Run {
    fn new(engine: &Engine) -> wasmtime::Result<Run> {
        let mut store = Store::new(engine, ());
        let mut linker = Linker::new(engine);
        linker.allow_shadowing(true);
        linker.func_wrap("spectest", "print", || {})?;
        linker.func_wrap("spectest", "print_i32", |_: i32| {})?;
        linker.func_wrap("spectest", "print_i64", |_: i64| {})?;
        linker.func_wrap("spectest", "print_f32", |_: f32| {})?;
        linker.func_wrap("spectest", "print_f64", |_: f64| {})?;
        linker.func_wrap("spectest", "print_i32_f32", |_: i32, _: f32| {})?;
        linker.func_wrap("spectest", "print_f64_f64", |_: f64, _: f64| {})?;
        for (name, ty, value) in [
            ("global_i32", ValType::I32, Val::I32(666)),
            ("global_i64", ValType::I64, Val::I64(666)),
            ("global_f32", ValType::F32, Val::F32(666.6f32.to_bits())),
            ("global_f64", ValType::F64, Val::F64(666.6f64.to_bits())),
        ] {
            let global = Global::new(&mut store, GlobalType::new(ty, Mutability::Const), value)?;
            linker.define(&store, "spectest", name, global)?;
        }
        let table = Table::new(
            &mut store,
            TableType::new(RefType::FUNCREF, 10, Some(20))?,
            Ref::Func(None),
        )?;
        linker.define(&store, "spectest", "table", table)?;
        let table = Table::new(
            &mut store,
            TableType::new64(RefType::FUNCREF, 10, Some(20))?,
            Ref::Func(None),
        )?;
        linker.define(&store, "spectest", "table64", table)?;
        let memory = Memory::new(&mut store, MemoryType::new(1, Some(2))?)?;
        linker.define(&store, "spectest", "memory", memory)?;
        Ok(Run {
            store,
            linker,
            named: HashMap::new(),
            current: None,
            outcomes: Vec::new(),
        })
    }

    fn instantiate(&mut self, wasm: &[u8], name: Option<&str>) {
        let made = Module::new(self.store.engine(), wasm)
            .and_then(|module| self.linker.instantiate(&mut self.store, &module));
        self.outcomes.push(match made {
            Ok(instance) => {
                self.current = Some(instance);
                if let Some(name) = name {
                    self.named.insert(name.to_string(), instance);
                }
                "instantiated".to_string()
            }
            Err(e) => failure(&e),
        });
    }

    fn instance(&self, name: Option<&str>) -> Option<Instance> {
        match name {
            Some(name) => self.named.get(name).copied(),
            None => self.current,
        }
    }

    fn show(&mut self, value: &Val) -> String {
        match value {
            Val::F32(bits) if f32::from_bits(*bits).is_nan() => "f32 nan".to_string(),
            Val::F64(bits) if f64::from_bits(*bits).is_nan() => "f64 nan".to_string(),
            Val::I32(_) | Val::I64(_) | Val::F32(_) | Val::F64(_) | Val::V128(_) => {
                format!("{value:?}")
            }
            Val::ExternRef(Some(r)) => {
                let number = r
                    .data(&self.store)
                    .ok()
                    .flatten()
                    .and_then(|data| data.downcast_ref::<u32>().copied());
                format!("externref {number:?}")
            }
            other => format!(
                "reference, null: {}",
                other.ref_().is_none_or(|r| r.is_null())
            ),
        }
    }

    /// `None` when this runner cannot pass an argument of the call.
    fn invoke(&mut self, call: &WastInvoke) -> Option<String> {
        let instance = self.instance(call.module.map(|id| id.name()))?;
        let function: Func = instance.get_func(&mut self.store, call.name)?;
        let ty = function.ty(&self.store);
        let mut args = Vec::new();
        for (arg, param) in call.args.iter().zip(ty.params()) {
            args.push(match arg {
                WastArg::Core(WastArgCore::I32(v)) => Val::I32(*v),
                WastArg::Core(WastArgCore::I64(v)) => Val::I64(*v),
                WastArg::Core(WastArgCore::F32(v)) => Val::F32(v.bits),
                WastArg::Core(WastArgCore::F64(v)) => Val::F64(v.bits),
                WastArg::Core(WastArgCore::RefNull(_)) => {
                    Val::null_ref(param.as_ref()?.heap_type())
                }
                WastArg::Core(WastArgCore::RefExtern(v)) => {
                    Val::ExternRef(Some(ExternRef::new(&mut self.store, *v).ok()?))
                }
                _ => return None,
            });
        }
        let mut results = vec![Val::I32(0); ty.results().len()];
        Some(match function.call(&mut self.store, &args, &mut results) {
            Ok(()) => results
                .iter()
                .map(|v| self.show(v))
                .collect::<Vec<_>>()
                .join(", "),
            Err(e) => failure(&e),
        })
    }
}

#[derive(Default)]
struct Tally {
    programs: usize,
    refused: usize,
    changed: usize,
    outcomes: usize,
    commands_skipped: usize,
    faults: Vec<String>,
}

/// Runs one suite file with the original programs and with loom's.
fn check_file(path: &Path, wrap: Wrap, scratch: &Path) -> Tally {
    let mut tally = Tally::default();
    let name = path.file_stem().unwrap().to_string_lossy().into_owned();
    let text = std::fs::read_to_string(path).expect("read suite file");
    let mut lexer = wast::lexer::Lexer::new(&text);
    lexer.allow_confusing_unicode(true);
    let buffer = wast::parser::ParseBuffer::new_with_lexer(lexer).expect("lex suite file");
    let script = wast::parser::parse::<wast::Wast>(&buffer).expect("parse suite file");

    let engine = engine();
    let mut before = Run::new(&engine).expect("test host");
    let mut after = Run::new(&engine).expect("test host");
    let mut definitions: BTreeMap<String, (Vec<u8>, Vec<u8>)> = BTreeMap::new();
    let mut last_definition = String::new();

    for directive in script.directives {
        let line = directive.span().linecol_in(&text).0 + 1;
        let done = before.outcomes.len();
        // A program: the original and what loom made of it.
        let mut program = |wasm: Vec<u8>| {
            tally.programs += 1;
            let at = scratch.join(format!("{name}-{line}"));
            let written = match through_loom(&wasm, wrap, &at) {
                Ok(Some(written)) => {
                    tally.changed += usize::from(written != wasm);
                    if let Some(difference) =
                        first_difference(&wasm, &written, wrap == Wrap::Component)
                    {
                        tally.faults.push(format!("{name}:{line}: {difference}"));
                    }
                    written
                }
                Ok(None) => {
                    tally.refused += 1;
                    wasm.clone()
                }
                Err(e) => {
                    tally.faults.push(format!("{name}:{line}: {e}"));
                    wasm.clone()
                }
            };
            (wasm, written)
        };
        match directive {
            WastDirective::Module(mut wat) => {
                let id = wat.name().map(|id| id.name().to_string());
                let (a, b) = program(wat.encode().expect("encode program"));
                before.instantiate(&a, id.as_deref());
                after.instantiate(&b, id.as_deref());
            }
            WastDirective::ModuleDefinition(mut wat) => {
                last_definition = wat.name().map_or("", |id| id.name()).to_string();
                let both = program(wat.encode().expect("encode program"));
                definitions.insert(last_definition.clone(), both);
            }
            WastDirective::ModuleInstance {
                instance, module, ..
            } => {
                let of = module.map_or(last_definition.as_str(), |id| id.name());
                let (a, b) = &definitions[of];
                before.instantiate(a, instance.map(|id| id.name()));
                after.instantiate(b, instance.map(|id| id.name()));
            }
            WastDirective::AssertUnlinkable { module, .. }
            | WastDirective::AssertTrap {
                exec: WastExecute::Wat(module),
                ..
            } => {
                let (a, b) = program(QuoteWat::Wat(module).encode().expect("encode program"));
                before.instantiate(&a, None);
                after.instantiate(&b, None);
            }
            WastDirective::Register { name, module, .. } => {
                for run in [&mut before, &mut after] {
                    if let Some(instance) = run.instance(module.map(|id| id.name())) {
                        run.linker
                            .instance(&mut run.store, name, instance)
                            .expect("register");
                    }
                }
            }
            WastDirective::Invoke(call)
            | WastDirective::AssertExhaustion { call, .. }
            | WastDirective::AssertReturn {
                exec: WastExecute::Invoke(call),
                ..
            }
            | WastDirective::AssertTrap {
                exec: WastExecute::Invoke(call),
                ..
            }
            | WastDirective::AssertException {
                exec: WastExecute::Invoke(call),
                ..
            } => match (before.invoke(&call), after.invoke(&call)) {
                (None, None) => tally.commands_skipped += 1,
                (a, b) => {
                    before.outcomes.push(a.unwrap_or("not callable".into()));
                    after.outcomes.push(b.unwrap_or("not callable".into()));
                }
            },
            WastDirective::AssertReturn {
                exec: WastExecute::Get { module, global, .. },
                ..
            } => {
                for run in [&mut before, &mut after] {
                    let value = run
                        .instance(module.map(|id| id.name()))
                        .and_then(|i| i.get_global(&mut run.store, global))
                        .map(|g| g.get(&mut run.store));
                    let shown = value.map_or("no global".to_string(), |v| run.show(&v));
                    run.outcomes.push(shown);
                }
            }
            // The suite's invalid programs never run.
            WastDirective::AssertMalformed { .. }
            | WastDirective::AssertInvalid { .. }
            | WastDirective::AssertInvalidCustom { .. }
            | WastDirective::AssertMalformedCustom { .. } => {}
            _ => tally.commands_skipped += 1,
        }
        for (a, b) in before.outcomes[done..].iter().zip(&after.outcomes[done..]) {
            if a != b {
                tally
                    .faults
                    .push(format!("{name}:{line}: outcome {a:?} became {b:?}"));
            }
        }
    }
    assert_eq!(before.outcomes.len(), after.outcomes.len(), "{name}");
    tally.outcomes = before.outcomes.len();
    tally
}

fn check_suite(wrap: Wrap, label: &str, min_written: usize, min_changed: usize) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/spec");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read tests/spec")
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "wast"))
        .collect();
    files.sort();
    let scratch = std::env::temp_dir().join(format!("loom-spec-{label}-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).expect("create scratch dir");

    let total = Mutex::new(Tally::default());
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get().min(4));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                while let Some(path) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let one = check_file(path, wrap, &scratch);
                    let mut total = total.lock().unwrap();
                    total.programs += one.programs;
                    total.refused += one.refused;
                    total.changed += one.changed;
                    total.outcomes += one.outcomes;
                    total.commands_skipped += one.commands_skipped;
                    total.faults.extend(one.faults);
                }
            });
        }
    });
    let _ = std::fs::remove_dir_all(&scratch);

    let total = total.into_inner().unwrap();
    println!(
        "{label}: {} files, {} programs, {} refused, {} changed, {} outcomes compared, {} commands skipped",
        files.len(),
        total.programs,
        total.refused,
        total.changed,
        total.outcomes,
        total.commands_skipped
    );
    assert!(
        total.faults.is_empty(),
        "{} differences:\n{}",
        total.faults.len(),
        total.faults.join("\n")
    );
    let written = total.programs - total.refused;
    assert!(total.changed >= min_changed, "{} changed", total.changed);
    assert!(written >= min_written, "only {written} programs compared");
    assert!(
        total.outcomes >= MIN_OUTCOMES,
        "{} outcomes",
        total.outcomes
    );
}

#[test]
fn suite_programs_are_unchanged_as_modules() {
    check_suite(
        Wrap::Module,
        "modules",
        MIN_WRITTEN_MODULES,
        MIN_CHANGED_MODULES,
    );
}

#[test]
fn suite_programs_are_unchanged_inside_components() {
    check_suite(
        Wrap::Component,
        "components",
        MIN_WRITTEN_COMPONENTS,
        MIN_CHANGED_COMPONENTS,
    );
}

/// The comparison sees each kind of difference, and allows new function numbers.
#[test]
fn the_comparison_sees_each_kind_of_difference() {
    let module = |body: &str| wat::parse_str(format!("(module {body})")).unwrap();
    let different = [
        (
            "(table 1 (ref func) (ref.func $f)) (func $f)",
            "(table 1 funcref) (func $f)",
        ),
        ("(memory i64 1 0x1_0000_0000)", "(memory i64 1)"),
        ("(type (func)) (tag (type 0))", "(type (func))"),
        (
            "(global $b i32 (i32.const 16)) (memory 1) (data (offset global.get $b) \"*\")",
            "(global $b i32 (i32.const 16)) (memory 1) (data (i32.const 0) \"*\")",
        ),
        (
            "(type $a (sub (func))) (type $b (func)) (func (export \"f\") (type $a))",
            "(type $a (sub (func))) (type $b (func)) (func (export \"f\") (type $b))",
        ),
    ];
    for (before, after) in different {
        let (before, after) = (module(before), module(after));
        assert_eq!(first_difference(&before, &before, false), None);
        for merged in [false, true] {
            assert!(first_difference(&before, &after, merged).is_some());
        }
    }
    let unused_removed = first_difference(
        &module("(type $t (func)) (func (type $t)) (func (export \"f\") (type $t))"),
        &module("(type $t (func)) (func (export \"f\") (type $t))"),
        false,
    );
    assert_eq!(unused_removed, None);

    let twice = module(
        "(import \"a\" \"m\" (memory 1)) (import \"a\" \"m\" (memory 1)) (data (memory 1) (i32.const 0) \"*\")",
    );
    let once = module("(import \"a\" \"m\" (memory 1)) (data (i32.const 0) \"*\")");
    assert_eq!(first_difference(&twice, &once, true), None);
    assert!(first_difference(&twice, &once, false).is_some());
    // Nothing else may hide behind the merged import.
    for wrong in [
        // the data moved, went to another memory, or is gone
        "(import \"a\" \"m\" (memory 1)) (data (i32.const 1) \"*\")",
        "(import \"a\" \"m\" (memory 1)) (memory 1) (data (memory 1) (i32.const 0) \"*\")",
        "(import \"a\" \"m\" (memory 1))",
        // another import, another type, or no import left
        "(import \"a\" \"n\" (memory 1)) (data (i32.const 0) \"*\")",
        "(import \"a\" \"m\" (memory 2)) (data (i32.const 0) \"*\")",
        "(memory 1) (data (i32.const 0) \"*\")",
    ] {
        assert!(first_difference(&twice, &module(wrong), true).is_some());
    }
    // Two imports that differ in name or type are not one.
    let two_names = module(
        "(import \"a\" \"m\" (memory 1)) (import \"a\" \"n\" (memory 1)) (data (memory 1) (i32.const 0) \"*\")",
    );
    assert!(first_difference(&two_names, &once, true).is_some());
}
