(module
  (func $h (param i32 i32 i32) (result i32)
    (i32.add (i32.add (local.get 0) (local.get 1)) (local.get 2)))
  (func (export "f") (param $a i32) (param $b i32) (param $c i32) (result i32)
    PAD
    (call $h (local.get $a) (local.get $b) (local.get $c))
    (block (local.set $a (i32.const 100)))
    (call $h (local.get $a) (local.get $b) (local.get $c))
    (i32.sub)))
