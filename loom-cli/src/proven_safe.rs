//! The access list synth reads with `--proven-safe` (#581), schema
//! `scry/safe-accesses/v1`: memory accesses whose address is a literal and
//! whose bytes lie inside the memory's declared minimum size.
//!
//! The list is computed from the bytes loom writes, parsed again here, not from
//! loom's IR, so every entry is checked against the final operator sequence.
//!
//! An access is listed when all of these hold:
//! - it targets memory 0, the module defines that memory (it is not imported)
//!   and the memory is 32-bit;
//! - its address operand is pushed by the `i32.const A` directly before it
//!   (for a store, before the single constant, `local.get` or `global.get`
//!   that pushes the value);
//! - `A` read as unsigned, plus the static offset, plus the access width is at
//!   most the declared minimum in bytes (initial pages times page size).
//!
//! The memory never shrinks below its minimum, so such an access never traps
//! on bounds. Functions containing `nop` are left out whole: synth 0.91.0
//! drops `nop` when it numbers operators (synth after synth#1850 keeps it), so
//! only in a nop-free function does an index name the same operator for both.

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};
use wasmparser::{MemArg, Operator, Parser, Payload, TypeRef};

/// The schema synth's `--proven-safe` accepts.
pub const SCHEMA: &str = "scry/safe-accesses/v1";

/// One listed access: function index (imports first), operator index in the
/// function body, mnemonic and the number of bytes it touches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafeAccess {
    pub func: u32,
    pub pc: u32,
    pub op: &'static str,
    pub width: u32,
}

/// The access list for one module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafeAccesses {
    pub module_sha256: String,
    pub memory_min_bytes: u64,
    pub accesses: Vec<SafeAccess>,
    /// Functions left out because they contain `nop`.
    pub functions_with_nop: u32,
}

impl SafeAccesses {
    /// The JSON document synth reads.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "schema": SCHEMA,
            "producer": format!("loom {}", env!("CARGO_PKG_VERSION")),
            "module_sha256": self.module_sha256,
            "memory_min_bytes": self.memory_min_bytes,
            "proven_safe": self.accesses.iter().map(|a| serde_json::json!({
                "func": a.func,
                "pc": a.pc,
                "op": a.op,
                "width": a.width,
            })).collect::<Vec<_>>(),
        })
    }
}

/// Mnemonic, access width in bytes, memarg and whether the operator is a
/// store, for the plain loads and stores synth guards.
fn access(op: &Operator) -> Option<(&'static str, u32, MemArg, bool)> {
    use Operator::*;
    Some(match *op {
        I32Load { memarg } => ("i32.load", 4, memarg, false),
        I64Load { memarg } => ("i64.load", 8, memarg, false),
        F32Load { memarg } => ("f32.load", 4, memarg, false),
        F64Load { memarg } => ("f64.load", 8, memarg, false),
        I32Load8S { memarg } => ("i32.load8_s", 1, memarg, false),
        I32Load8U { memarg } => ("i32.load8_u", 1, memarg, false),
        I32Load16S { memarg } => ("i32.load16_s", 2, memarg, false),
        I32Load16U { memarg } => ("i32.load16_u", 2, memarg, false),
        I64Load8S { memarg } => ("i64.load8_s", 1, memarg, false),
        I64Load8U { memarg } => ("i64.load8_u", 1, memarg, false),
        I64Load16S { memarg } => ("i64.load16_s", 2, memarg, false),
        I64Load16U { memarg } => ("i64.load16_u", 2, memarg, false),
        I64Load32S { memarg } => ("i64.load32_s", 4, memarg, false),
        I64Load32U { memarg } => ("i64.load32_u", 4, memarg, false),
        I32Store { memarg } => ("i32.store", 4, memarg, true),
        I64Store { memarg } => ("i64.store", 8, memarg, true),
        F32Store { memarg } => ("f32.store", 4, memarg, true),
        F64Store { memarg } => ("f64.store", 8, memarg, true),
        I32Store8 { memarg } => ("i32.store8", 1, memarg, true),
        I32Store16 { memarg } => ("i32.store16", 2, memarg, true),
        I64Store8 { memarg } => ("i64.store8", 1, memarg, true),
        I64Store16 { memarg } => ("i64.store16", 2, memarg, true),
        I64Store32 { memarg } => ("i64.store32", 4, memarg, true),
        _ => return None,
    })
}

/// An operator that pops nothing and pushes exactly one value.
fn pushes_one(op: &Operator) -> bool {
    matches!(
        op,
        Operator::I32Const { .. }
            | Operator::I64Const { .. }
            | Operator::F32Const { .. }
            | Operator::F64Const { .. }
            | Operator::LocalGet { .. }
            | Operator::GlobalGet { .. }
    )
}

/// The literal address of the access at `ops[i]`, if the operator that pushes
/// its address operand is an `i32.const` directly before it.
fn literal_address(ops: &[Operator], i: usize, is_store: bool) -> Option<u32> {
    let at = if is_store {
        if i < 2 || !pushes_one(&ops[i - 1]) {
            return None;
        }
        i - 2
    } else {
        i.checked_sub(1)?
    };
    match ops[at] {
        Operator::I32Const { value } => Some(value as u32),
        _ => None,
    }
}

/// Compute the access list for the core module `wasm`.
pub fn analyze(wasm: &[u8]) -> Result<SafeAccesses> {
    let mut imported_funcs = 0u32;
    let mut imported_memories = 0u32;
    let mut memory_min_bytes: Option<u64> = None;
    let mut next_func = None;
    let mut accesses = Vec::new();
    let mut functions_with_nop = 0u32;

    for payload in Parser::new(0).parse_all(wasm) {
        match payload.context("parse the output module")? {
            Payload::Version { encoding, .. } => {
                if encoding != wasmparser::Encoding::Module {
                    bail!("--proven-safe needs a core module, not a component");
                }
            }
            Payload::ImportSection(reader) => {
                for import in reader.into_imports() {
                    match import.context("read an import")?.ty {
                        TypeRef::Func(_) | TypeRef::FuncExact(_) => imported_funcs += 1,
                        TypeRef::Memory(_) => imported_memories += 1,
                        _ => {}
                    }
                }
            }
            Payload::MemorySection(reader) => {
                if let Some(memory) = reader.into_iter().next() {
                    let memory = memory.context("read memory 0")?;
                    if memory.memory64 {
                        bail!(
                            "--proven-safe: memory 0 is 64-bit; only 32-bit memories are supported"
                        );
                    }
                    let page_bytes = 1u64 << memory.page_size_log2.unwrap_or(16);
                    let bytes = memory
                        .initial
                        .checked_mul(page_bytes)
                        .filter(|b| *b <= u64::from(u32::MAX))
                        .context(
                            "--proven-safe: the minimum memory size does not fit in 32 bits",
                        )?;
                    memory_min_bytes = Some(bytes);
                }
            }
            Payload::CodeSectionStart { .. } => {
                if imported_memories > 0 {
                    bail!(
                        "--proven-safe: the module imports a memory; its size is not declared here"
                    );
                }
                next_func = Some(imported_funcs);
            }
            Payload::CodeSectionEntry(body) => {
                let func = next_func.context("code entry before the code section")?;
                next_func = Some(func + 1);
                let Some(min) = memory_min_bytes else {
                    continue;
                };
                let ops = body
                    .get_operators_reader()
                    .context("read a function body")?
                    .into_iter()
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .context("read an operator")?;
                if ops.iter().any(|op| matches!(op, Operator::Nop)) {
                    functions_with_nop += 1;
                    continue;
                }
                for (i, op) in ops.iter().enumerate() {
                    let Some((name, width, memarg, is_store)) = access(op) else {
                        continue;
                    };
                    if memarg.memory != 0 {
                        continue;
                    }
                    let Some(address) = literal_address(&ops, i, is_store) else {
                        continue;
                    };
                    let end = u64::from(address) + memarg.offset + u64::from(width);
                    if end <= min {
                        accesses.push(SafeAccess {
                            func,
                            pc: u32::try_from(i).context("operator index")?,
                            op: name,
                            width,
                        });
                    }
                }
            }
            _ => {}
        }
    }

    if imported_memories > 0 {
        bail!("--proven-safe: the module imports a memory; its size is not declared here");
    }
    let memory_min_bytes =
        memory_min_bytes.context("--proven-safe: the module defines no memory")?;
    let module_sha256 = Sha256::digest(wasm)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    Ok(SafeAccesses {
        module_sha256,
        memory_min_bytes,
        accesses,
        functions_with_nop,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(wat: &str) -> Result<SafeAccesses> {
        analyze(&wat::parse_str(wat).unwrap())
    }

    fn sites(r: &SafeAccesses) -> Vec<(u32, u32, &'static str, u32)> {
        r.accesses
            .iter()
            .map(|a| (a.func, a.pc, a.op, a.width))
            .collect()
    }

    #[test]
    fn lists_in_bounds_literal_accesses_up_to_the_last_byte() {
        let r = run(r#"(module
          (memory 1 1)
          (func (result i32)
            i32.const 65532 i32.load
            i32.const 65530 i32.load offset=2
            i32.add)
          (func (result i32)
            i32.const 65533 i32.load
            i32.const 65531 i32.load offset=2
            i32.add)
          (func (result i32)
            i32.const -4 i32.load))"#)
        .unwrap();
        assert_eq!(r.memory_min_bytes, 65536);
        assert_eq!(
            sites(&r),
            vec![(0, 1, "i32.load", 4), (0, 3, "i32.load", 4)]
        );
    }

    #[test]
    fn stores_need_a_literal_address_under_a_single_push_value() {
        let r = run(r#"(module
          (memory 1)
          (global $g (mut i64) (i64.const 0))
          (func (param i32 f64)
            i32.const 8 i32.const 1 i32.store8
            i32.const 16 local.get 1 f64.store
            i32.const 24 global.get $g i64.store32
            i32.const 32 i32.const 1 i32.const 2 i32.add i32.store
            local.get 0 i32.const 7 i32.store))"#)
        .unwrap();
        assert_eq!(
            sites(&r),
            vec![
                (0, 2, "i32.store8", 1),
                (0, 5, "f64.store", 8),
                (0, 8, "i64.store32", 4)
            ]
        );
    }

    #[test]
    fn function_indices_count_imports_and_nop_functions_are_left_out() {
        let r = run(r#"(module
          (import "env" "f" (func))
          (memory 1)
          (func (result i32) nop i32.const 0 i32.load)
          (func (result i32) i32.const 0 i32.load))"#)
        .unwrap();
        assert_eq!(r.functions_with_nop, 1);
        assert_eq!(sites(&r), vec![(2, 1, "i32.load", 4)]);
    }

    #[test]
    fn uses_the_declared_page_size() {
        let r = run(r#"(module
          (memory 27232 27232 (pagesize 1))
          (func (result i32)
            i32.const 27228 i32.load
            i32.const 27229 i32.load
            i32.add))"#)
        .unwrap();
        assert_eq!(r.memory_min_bytes, 27232);
        assert_eq!(sites(&r), vec![(0, 1, "i32.load", 4)]);
    }

    #[test]
    fn hashes_the_given_bytes() {
        let wasm = wat::parse_str("(module (memory 1))").unwrap();
        let expected: String = Sha256::digest(&wasm)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(analyze(&wasm).unwrap().module_sha256, expected);
    }

    #[test]
    fn refuses_modules_without_a_declared_floor() {
        assert!(run(r#"(module (import "env" "m" (memory 1)) (func))"#).is_err());
        assert!(run("(module (func))").is_err());
        assert!(run("(module (memory i64 1))").is_err());
    }

    #[test]
    fn ignores_other_memories() {
        let r = run(r#"(module
          (memory 1) (memory $b 1)
          (func (result i32) i32.const 0 i32.load $b))"#)
        .unwrap();
        assert!(r.accesses.is_empty());
    }
}
