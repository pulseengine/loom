(module
  (memory (export "mem") 1)
  (func (export "nonconst_store") (param i32) (result i32)
    (i32.store (i32.const 0) (i32.const 5))
    (i32.store (i32.const 0) (local.get 0))
    PAD
    (i32.load (i32.const 0)))
  (func (export "overlap") (result i32)
    (i32.store (i32.const 0) (i32.const 5))
    (i32.store (i32.const 2) (i32.const 0x7777))
    PAD
    (i32.load (i32.const 0)))
  (func (export "fill") (result i32)
    (i32.store (i32.const 0) (i32.const 5))
    (memory.fill (i32.const 0) (i32.const 0xAB) (i32.const 4))
    PAD
    (i32.load (i32.const 0))))
