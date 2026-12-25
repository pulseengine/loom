(module
  (memory (export "memory") 1)
  (global $sp (mut i32) (i32.const 1024))
  (func $fill (param i32) (f32.store (local.get 0) (f32.const 2)))
  (func $clobber (param f32) (result f32) (local i32)
    global.get $sp
    i32.const 16
    i32.sub
    local.tee 1
    local.get 0
    f32.store
    local.get 1
    f32.load)
  (func (export "f") (result f32) (local i32 f32)
    global.get $sp
    i32.const 64
    i32.sub
    local.tee 0
    global.set $sp
    local.get 0
    call $fill
    local.get 0
    f32.load
    call $clobber
    local.set 1
    local.get 0
    i32.const 64
    i32.add
    global.set $sp
    local.get 1))
