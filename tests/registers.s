// long registers_changed(void *function, a0, a1, a2, a3, a4)
// Calls the function with every register that a function must keep set to a pattern. Returns how many it changed.
.text
.globl _registers_changed
.p2align 4
_registers_changed:
    stp     x29, x30, [sp, #-160]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    stp     d8, d9, [sp, #96]
    stp     d10, d11, [sp, #112]
    stp     d12, d13, [sp, #128]
    stp     d14, d15, [sp, #144]
    mov     x9, x0
.irp r, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28
    mov     x\r, #(\r * 257)
.endr
.irp r, 8, 9, 10, 11, 12, 13, 14, 15
    mov     x10, #(\r * 259)
    fmov    d\r, x10
.endr
    mov     x0, x1
    mov     x1, x2
    mov     x2, x3
    mov     x3, x4
    mov     x4, x5
    blr     x9
    mov     x0, #0
.irp r, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28
    mov     x10, #(\r * 257)
    cmp     x\r, x10
    cinc    x0, x0, ne
.endr
.irp r, 8, 9, 10, 11, 12, 13, 14, 15
    mov     x10, #(\r * 259)
    fmov    x11, d\r
    cmp     x11, x10
    cinc    x0, x0, ne
.endr
    cmp     sp, x29
    cinc    x0, x0, ne
    mov     sp, x29
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     d8, d9, [sp, #96]
    ldp     d10, d11, [sp, #112]
    ldp     d12, d13, [sp, #128]
    ldp     d14, d15, [sp, #144]
    ldp     x29, x30, [sp], #160
    ret
