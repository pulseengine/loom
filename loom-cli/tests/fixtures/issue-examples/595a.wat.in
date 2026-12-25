(module
  (func $f (export "f") (param $p i64) (param $c i32) (result i64) (local $t i64)
    PAD
    (if (local.get $c) (then (local.set $p (i64.const 0))))
    (local.set $t (i64.const 1))
    (i64.add (i64.shr_u (local.get $p) (i64.const 32)) (local.get $t)))
  (func (export "g") (result i64)
    (call $f (i64.const 0x1234567800000000) (i32.const 0))))
