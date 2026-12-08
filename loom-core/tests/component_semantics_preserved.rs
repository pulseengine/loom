//! Component optimization must not change what a component computes.
//!
//! Two passes in the component pipeline changed results while producing valid
//! output and exiting 0:
//! - an async-callback fold assumed every call before an `i32.eq 0` test
//!   returns 0 and kept only the then-branch;
//! - `forward_global_shim` deleted a `global.set` because only one writer
//!   existed, although another function read the global.
//!
//! Both were removed. These tests run each component before and after
//! `optimize_component` under wasmtime and compare the results.

use wasmtime::component::{Component, Linker};
use wasmtime::{Engine, Store};

fn call_f(bytes: &[u8], x: u32) -> u32 {
    let engine = Engine::default();
    let component = Component::new(&engine, bytes).expect("compile component");
    let mut store = Store::new(&engine, ());
    let instance = Linker::new(&engine)
        .instantiate(&mut store, &component)
        .expect("instantiate");
    let f = instance
        .get_typed_func::<(u32,), (u32,)>(&mut store, "f")
        .expect("export f");
    f.call(&mut store, (x,)).expect("call f").0
}

fn assert_preserved(wat: &str, inputs: &[u32]) {
    let original = wat::parse_str(wat).expect("parse component");
    let (optimized, _) = loom_core::optimize_component(&original).expect("optimize");
    for &x in inputs {
        assert_eq!(
            call_f(&optimized, x),
            call_f(&original, x),
            "f({x}) changed under optimization"
        );
    }
}

/// The call returns its argument, so the else-branch runs for x != 0.
const ASYNC_FOLD: &str = r#"(component
  (core module $m
    (memory 1)
    (func $g (param i32) (result i32)
      (i32.store (i32.const 0) (local.get 0))
      (i32.load (i32.const 0)))
    (func (export "f") (param i32) (result i32) (local i32)
      local.get 0
      call $g
      local.set 1
      local.get 1
      i32.const 0
      i32.eq
      if
        i32.const 111
        return
      else
        i32.const 222
        return
      end
      unreachable))
  (core instance $i (instantiate $m))
  (func (export "f") (param "x" u32) (result u32) (canon lift (core func $i "f"))))"#;

/// `$read` sees the value written just before the call.
const GLOBAL_SHIM: &str = r#"(component
  (core module $m
    (global $g (mut i32) (i32.const 7))
    (func $read (result i32) global.get $g)
    (func (export "f") (param i32) (result i32)
      local.get 0
      global.set $g
      global.get $g
      call $read
      i32.add))
  (core instance $i (instantiate $m))
  (func (export "f") (param "x" u32) (result u32) (canon lift (core func $i "f"))))"#;

#[test]
fn a_call_result_test_keeps_both_branches() {
    assert_preserved(ASYNC_FOLD, &[0, 5]);
}

#[test]
fn a_global_write_read_elsewhere_is_kept() {
    assert_preserved(GLOBAL_SHIM, &[0, 5]);
}
