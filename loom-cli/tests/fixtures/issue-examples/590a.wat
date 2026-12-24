(module
  (global $g (export "g") (mut i32) (i32.const 0))
  (func (export "f") (param i32) (result i32) (local i32)
    PADX
    (local.set 1 (i32.add (local.get 0) (i32.const 1)))
    (block (global.set $g (local.get 1)) (local.set 1 (i32.const 9)))
    (local.set 1 (i32.const 7))
    (i32.add (local.get 1) (global.get $g))))
