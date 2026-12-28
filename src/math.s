// Activations and the GRU step. Adapted from a Rust port of Nearfield (Apache-2.0, see NOTICE).
// Every rounding is the one the scored filters made: a fused multiply-add stands only where the Rust version had one,
// so the two write the same samples.

.section __TEXT,__const
.p2align 4
activation:
    .long 0x41100000, 0xc1100000                        // 9, -9: beyond them tanh is 1
    .long 0x3267d661, 0x37ada246, 0x3b6568bf            // 1.3494714e-8, 2.0698772e-5, 3.500506e-3
    .long 0x3e090fe6, 0x3f7fffff                        // 0.13384971, 0.99999994: the numerator
    .long 0x3552334d, 0x39acb423, 0x3cd421f6, 0x3eef3293 // 7.830575e-7, 3.294061e-4, 0.0258951, 0.46718273
    .long 0x3f800000, 0xbf800000, 0x3f000000            // 1 (also ends the denominator), -1, 0.5
state_scale:
    .long 0x46fffe00, 0x38000100                        // 32767, 1 / 32767

.text

// The constants stay in v18 to v31 for a whole loop.
.macro ACTIVATION_CONSTANTS
    adrp    x9, activation@PAGE
    add     x9, x9, activation@PAGEOFF
    ld4r    {v18.4s, v19.4s, v20.4s, v21.4s}, [x9], #16
    ld4r    {v22.4s, v23.4s, v24.4s, v25.4s}, [x9], #16
    ld4r    {v26.4s, v27.4s, v28.4s, v29.4s}, [x9], #16
    ld2r    {v30.4s, v31.4s}, [x9]
.endm

// tanh of four numbers in place: a least-squares odd rational fit on [-9, 9]. Uses v4 to v7 and v16.
.macro TANH x
    fmax    \x\().4s, \x\().4s, v19.4s
    fmin    \x\().4s, \x\().4s, v18.4s
    fmul    v4.4s, \x\().4s, \x\().4s
    mov     v5.16b, v21.16b
    mov     v6.16b, v26.16b
    fmla    v5.4s, v4.4s, v20.4s
    fmla    v6.4s, v4.4s, v25.4s
    mov     v7.16b, v22.16b
    mov     v16.16b, v27.16b
    fmla    v7.4s, v4.4s, v5.4s
    fmla    v16.4s, v4.4s, v6.4s
    mov     v5.16b, v23.16b
    mov     v6.16b, v28.16b
    fmla    v5.4s, v4.4s, v7.4s
    fmla    v6.4s, v4.4s, v16.4s
    mov     v7.16b, v24.16b
    mov     v16.16b, v29.16b
    fmla    v7.4s, v4.4s, v5.4s
    fmla    v16.4s, v4.4s, v6.4s
    fmul    \x\().4s, \x\().4s, v7.4s
    fdiv    \x\().4s, \x\().4s, v16.4s
    fmax    \x\().4s, \x\().4s, v30.4s
    fmin    \x\().4s, \x\().4s, v29.4s
.endm

.macro SIGMOID x
    fmul    \x\().4s, \x\().4s, v31.4s
    TANH    \x
    fmul    \x\().4s, \x\().4s, v31.4s
    fadd    \x\().4s, \x\().4s, v31.4s
.endm

// void micro_tanh(float *x, size_t n): in place, n a multiple of 4.
.globl _micro_tanh
.p2align 4
_micro_tanh:
    ACTIVATION_CONSTANTS
1:  ldr     q0, [x0]
    TANH    v0
    str     q0, [x0], #16
    subs    x1, x1, #4
    b.ne    1b
    ret

// void micro_sigmoid(float *x, size_t n): in place, n a multiple of 4.
.globl _micro_sigmoid
.p2align 4
_micro_sigmoid:
    ACTIVATION_CONSTANTS
1:  ldr     q0, [x0]
    SIGMOID v0
    str     q0, [x0], #16
    subs    x1, x1, #4
    b.ne    1b
    ret

// void micro_quantize(const float *x, int16_t *q, size_t n, float scale): n a multiple of 8.
.globl _micro_quantize
.p2align 4
_micro_quantize:
1:  ldp     q1, q2, [x0], #32
    fmul    v1.4s, v1.4s, v0.s[0]
    fmul    v2.4s, v2.4s, v0.s[0]
    fcvtns  v1.4s, v1.4s
    fcvtns  v2.4s, v2.4s
    sqxtn   v1.4h, v1.4s
    sqxtn2  v1.8h, v2.4s
    str     q1, [x1], #16
    subs    x2, x2, #8
    b.ne    1b
    ret

// void micro_gru(int16_t *h, const float *wx, const float *rh, size_t n)
// The reset gate applies after the recurrent product. wx and rh hold n numbers each for update, reset and new.
.globl _micro_gru
.p2align 4
_micro_gru:
    ACTIVATION_CONSTANTS
    adrp    x9, state_scale@PAGE
    ldr     d17, [x9, state_scale@PAGEOFF]
    lsl     x4, x3, #2
    lsl     x5, x3, #3
1:  ldr     q0, [x1]
    ldr     q1, [x2]
    fadd    v0.4s, v0.4s, v1.4s
    ldr     q1, [x1, x4]
    ldr     q2, [x2, x4]
    fadd    v1.4s, v1.4s, v2.4s
    SIGMOID v0                                          // how much of the old state stays
    SIGMOID v1
    ldr     q2, [x2, x5]
    ldr     q3, [x1, x5]
    fmul    v2.4s, v1.4s, v2.4s
    fadd    v2.4s, v3.4s, v2.4s
    TANH    v2
    ldr     d3, [x0]
    sshll   v3.4s, v3.4h, #0
    scvtf   v3.4s, v3.4s
    fmul    v3.4s, v3.4s, v17.s[1]
    fmul    v3.4s, v0.4s, v3.4s
    fsub    v0.4s, v29.4s, v0.4s
    fmul    v0.4s, v0.4s, v2.4s
    fadd    v3.4s, v3.4s, v0.4s
    fmul    v3.4s, v3.4s, v17.s[0]
    fcvtns  v3.4s, v3.4s
    sqxtn   v3.4h, v3.4s
    str     d3, [x0], #8
    add     x1, x1, #16
    add     x2, x2, #16
    subs    x3, x3, #4
    b.ne    1b
    ret
