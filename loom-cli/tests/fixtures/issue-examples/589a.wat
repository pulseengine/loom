(module
  (func $h (param i32) (result i32) (local i32)
    (local.set 1 (i32.add (local.get 1) (local.get 0)))
    (local.get 1))
  (func (export "f") (result i32) (local $i i32) (local $s i32)
    PAD
    (loop $l
      (local.set $s (i32.add (local.get $s) (call $h (i32.const 5))))
      (local.set $i (i32.add (local.get $i) (i32.const 1)))
      (br_if $l (i32.lt_u (local.get $i) (i32.const 2))))
    (local.get $s)))
