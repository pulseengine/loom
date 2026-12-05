;; Input for the `optimize` snippet: a small core module with a memory,
;; a constant expression to fold, and a dead local store.
(module
  (memory (export "memory") 1)
  (func (export "tick") (param $x i32) (result i32)
    (local $t i32)
    i32.const 2
    i32.const 3
    i32.add
    local.set $t
    local.get $x
    i32.const 4
    i32.const 6
    i32.mul
    i32.add))
