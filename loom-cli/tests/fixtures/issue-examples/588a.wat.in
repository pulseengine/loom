(module
  (func (export "f") (param i32) (result i32) (local i32)
    PAD
    (block
      (i32.const 1)
      (if (then (br_if 0 (local.get 0)) (local.set 1 (i32.const 10))))
      (local.set 1 (i32.add (local.get 1) (i32.const 100))))
    (local.get 1)))
