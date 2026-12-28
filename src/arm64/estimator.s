// The network: 80 features, one dense layer, two GRUs and 16 outputs, once per 32 ms.
// The order of the packed layers matches `pack` in training/net.py.

.include "arm64/platform.inc"
.include "layout.inc"

READ_ONLY
.p2align 4
feature_constants:
    .long 0x3089705f, 0x3f800000                        // 1e-9; 1, whose bits are also log2(1) as an integer
    .long 0x3db851ec, 0x38e8f5c3                        // 0.09, 0.91 / 8192
    .long 0x45800000, 0x46000000                        // 4096, 8192
    .long 0x3b449ba6, 0x3bc49ba6                        // 0.003, 0.006: how fast the peaks fall
    .long 0xc1200000, 0x46fffe00, 0x42fe0000, 0         // -10, 32767, 127

.text

// ---------------------------------------------------------------------------------------------------- features

// The exponent gives the integer log2. Using the mantissa linearly avoids transcendental functions and exactly
// matches the feature used in training. Needs 1e-9 in v16 and 1 in v17.
.macro LOG_ENERGY x
    fadd    \x\().4s, \x\().4s, v16.4s
    sub     \x\().4s, \x\().4s, v17.4s
    scvtf   \x\().4s, \x\().4s, #26
    fadd    \x\().4s, \x\().4s, v17.4s
.endm

// void micro_features(void *memory, const float power[128], int16_t features[80])
EXPORT micro_features
    sub     sp, sp, #128                                // 32 bands
    ADDRESS x9, feature_constants
    ld4r    {v16.4s, v17.4s, v18.4s, v19.4s}, [x9], #16
    ld4r    {v20.4s, v21.4s, v22.4s, v23.4s}, [x9]
    fmov    v24.4s, #0.5
    fmov    v25.4s, #0.25
    fmov    v26.4s, #0.125

    // 16 bands of two bins, 8 of four and 8 of eight. Sums run from the first bin to the last.
    ldp     q0, q1, [x1]
    ldp     q2, q3, [x1, #32]
    ldp     q4, q5, [x1, #64]
    ldp     q6, q7, [x1, #96]
    faddp   v0.4s, v0.4s, v1.4s
    faddp   v2.4s, v2.4s, v3.4s
    faddp   v4.4s, v4.4s, v5.4s
    faddp   v6.4s, v6.4s, v7.4s
    fmul    v0.4s, v0.4s, v24.4s
    fmul    v2.4s, v2.4s, v24.4s
    fmul    v4.4s, v4.4s, v24.4s
    fmul    v6.4s, v6.4s, v24.4s
    stp     q0, q2, [sp]
    stp     q4, q6, [sp, #32]
    add     x3, x1, #128
    add     x4, sp, #64
    mov     w5, #2
1:  ld4     {v0.4s, v1.4s, v2.4s, v3.4s}, [x3], #64
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v0.4s, v0.4s, v2.4s
    fadd    v0.4s, v0.4s, v3.4s
    fmul    v0.4s, v0.4s, v25.4s
    str     q0, [x4], #16
    subs    w5, w5, #1
    b.ne    1b
    mov     w5, #2
2:  ld4     {v0.4s, v1.4s, v2.4s, v3.4s}, [x3], #64
    ld4     {v4.4s, v5.4s, v6.4s, v7.4s}, [x3], #64
    uzp1    v27.4s, v0.4s, v4.4s
    uzp1    v28.4s, v1.4s, v5.4s
    uzp1    v29.4s, v2.4s, v6.4s
    uzp1    v30.4s, v3.4s, v7.4s
    uzp2    v0.4s, v0.4s, v4.4s
    uzp2    v1.4s, v1.4s, v5.4s
    uzp2    v2.4s, v2.4s, v6.4s
    uzp2    v3.4s, v3.4s, v7.4s
    fadd    v27.4s, v27.4s, v28.4s
    fadd    v27.4s, v27.4s, v29.4s
    fadd    v27.4s, v27.4s, v30.4s
    fadd    v27.4s, v27.4s, v0.4s
    fadd    v27.4s, v27.4s, v1.4s
    fadd    v27.4s, v27.4s, v2.4s
    fadd    v27.4s, v27.4s, v3.4s
    fmul    v27.4s, v27.4s, v26.4s
    str     q27, [x4], #16
    subs    w5, w5, #1
    b.ne    2b

    // Features 0 to 31 are the bands, 32 to 63 the bands above their running average.
    mov     x3, sp
    add     x4, x0, #MEM_AVERAGE
    mov     w5, #4
3:  ldp     q0, q1, [x3], #32
    ldr     q3, [x4]
    LOG_ENERGY v0
    LOG_ENERGY v1
    sshll   v2.4s, v3.4h, #0
    sshll2  v3.4s, v3.8h, #0
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    fmul    v2.4s, v2.4s, v19.4s
    fmul    v3.4s, v3.4s, v19.4s
    fmul    v4.4s, v0.4s, v18.4s
    fmul    v5.4s, v1.4s, v18.4s
    fadd    v2.4s, v4.4s, v2.4s
    fadd    v3.4s, v5.4s, v3.4s
    fsub    v4.4s, v0.4s, v2.4s
    fsub    v5.4s, v1.4s, v3.4s
    fmul    v0.4s, v0.4s, v20.4s
    fmul    v1.4s, v1.4s, v20.4s
    fmul    v2.4s, v2.4s, v21.4s
    fmul    v3.4s, v3.4s, v21.4s
    fmul    v4.4s, v4.4s, v20.4s
    fmul    v5.4s, v5.4s, v20.4s
    fcvtns  v0.4s, v0.4s
    fcvtns  v1.4s, v1.4s
    fcvtns  v2.4s, v2.4s
    fcvtns  v3.4s, v3.4s
    fcvtns  v4.4s, v4.4s
    fcvtns  v5.4s, v5.4s
    sqxtn   v0.4h, v0.4s
    sqxtn2  v0.8h, v1.4s
    sqxtn   v2.4h, v2.4s
    sqxtn2  v2.8h, v3.4s
    sqxtn   v4.4h, v4.4s
    sqxtn2  v4.8h, v5.4s
    str     q4, [x2, #64]
    str     q0, [x2], #16
    str     q2, [x4], #16
    subs    w5, w5, #1
    b.ne    3b

    // Features 64 to 71 are 8 coarse bands below their own peaks, 72 to 79 the same below the highest peak.
    mov     x3, sp
    ld4     {v0.4s, v1.4s, v2.4s, v3.4s}, [x3], #64
    ld4     {v4.4s, v5.4s, v6.4s, v7.4s}, [x3]
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v4.4s, v4.4s, v5.4s
    fadd    v0.4s, v0.4s, v2.4s
    fadd    v4.4s, v4.4s, v6.4s
    fadd    v0.4s, v0.4s, v3.4s
    fadd    v1.4s, v4.4s, v7.4s
    fmul    v0.4s, v0.4s, v25.4s
    fmul    v1.4s, v1.4s, v25.4s
    LOG_ENERGY v0
    LOG_ENERGY v1
    ldr     s2, [x0, #MEM_MAXIMUM]
    fmax    v3.4s, v0.4s, v1.4s
    fmaxv   s3, v3.4s
    fsub    s2, s2, s22
    fmaxnm  s2, s2, s3
    ldr     s3, [x9, #16]                               // -10, a floor
    fmaxnm  s2, s2, s3
    str     s2, [x0, #MEM_MAXIMUM]
    ldp     q4, q5, [x0, #MEM_PEAK]
    fsub    v4.4s, v4.4s, v23.4s
    fsub    v5.4s, v5.4s, v23.4s
    fmaxnm  v4.4s, v4.4s, v0.4s
    fmaxnm  v5.4s, v5.4s, v1.4s
    stp     q4, q5, [x0, #MEM_PEAK]
    fsub    v4.4s, v0.4s, v4.4s
    fsub    v5.4s, v1.4s, v5.4s
    dup     v2.4s, v2.s[0]
    fsub    v0.4s, v0.4s, v2.4s
    fsub    v1.4s, v1.4s, v2.4s
    fmul    v4.4s, v4.4s, v20.4s
    fmul    v5.4s, v5.4s, v20.4s
    fmul    v0.4s, v0.4s, v20.4s
    fmul    v1.4s, v1.4s, v20.4s
    fcvtns  v4.4s, v4.4s
    fcvtns  v5.4s, v5.4s
    fcvtns  v0.4s, v0.4s
    fcvtns  v1.4s, v1.4s
    sqxtn   v4.4h, v4.4s
    sqxtn2  v4.8h, v5.4s
    sqxtn   v0.4h, v0.4s
    sqxtn2  v0.8h, v1.4s
    stp     q4, q0, [x2, #64]
    add     sp, sp, #128
    ret

// ---------------------------------------------------------------------------------------------- matrix products
//
// Weights lie in tiles of 16 outputs. Tiles that are summed at the same time lie side by side, input by input, and the
// scales and offsets of their outputs follow them. So a step reads the whole network from front to back, once.
// Every sum fits 32 bits (tests/test_micro.py checks the shipped weights), so its order does not matter and the
// results are exact.
//
//     x0 inputs (shorts), x1 weights, x2 number of inputs, x3 tiles, x4 outputs (floats)
//     On return x1 points behind this matrix.

.macro CLEAR_SUMS
    movi    v16.2d, #0
    movi    v17.2d, #0
    movi    v18.2d, #0
    movi    v19.2d, #0
    movi    v20.2d, #0
    movi    v21.2d, #0
    movi    v22.2d, #0
    movi    v23.2d, #0
    movi    v24.2d, #0
    movi    v25.2d, #0
    movi    v26.2d, #0
    movi    v27.2d, #0
    movi    v28.2d, #0
    movi    v29.2d, #0
    movi    v30.2d, #0
    movi    v31.2d, #0
.endm

.macro ADD_SUMS a, b, c, d, e, f, g, h
    add     \a\().4s, \a\().4s, \e\().4s
    add     \b\().4s, \b\().4s, \f\().4s
    add     \c\().4s, \c\().4s, \g\().4s
    add     \d\().4s, \d\().4s, \h\().4s
.endm

// One tile's sums become outputs: sum * scale + offset, rounded once. x6 walks the scales and x7 the offsets.
.macro OUTPUTS a, b, c, d
    ldp     q0, q1, [x6], #32
    ldp     q2, q3, [x6], #32
    ldp     q4, q5, [x7], #32
    ldp     q6, q7, [x7], #32
    scvtf   \a\().4s, \a\().4s
    scvtf   \b\().4s, \b\().4s
    scvtf   \c\().4s, \c\().4s
    scvtf   \d\().4s, \d\().4s
    fmla    v4.4s, \a\().4s, v0.4s
    fmla    v5.4s, \b\().4s, v1.4s
    fmla    v6.4s, \c\().4s, v2.4s
    fmla    v7.4s, \d\().4s, v3.4s
    stp     q4, q5, [x4], #32
    stp     q6, q7, [x4], #32
.endm

// 16-bit weights: 128 bytes are four sets of 16 weights, each times one of the inputs in v0. With four tiles all sets
// take the same input. With fewer tiles they take following inputs, so there are always 16 sums that do not wait for
// each other.
.macro MULTIPLY_16 step, i, j, k, l
    ldp     q1, q2, [x1, #(\step * 128)]
    ldp     q3, q4, [x1, #(\step * 128 + 32)]
    smlal   v16.4s, v1.4h, v0.h[\i]
    smlal2  v17.4s, v1.8h, v0.h[\i]
    smlal   v18.4s, v2.4h, v0.h[\i]
    smlal2  v19.4s, v2.8h, v0.h[\i]
    smlal   v20.4s, v3.4h, v0.h[\j]
    smlal2  v21.4s, v3.8h, v0.h[\j]
    smlal   v22.4s, v4.4h, v0.h[\j]
    smlal2  v23.4s, v4.8h, v0.h[\j]
    ldp     q1, q2, [x1, #(\step * 128 + 64)]
    ldp     q3, q4, [x1, #(\step * 128 + 96)]
    smlal   v24.4s, v1.4h, v0.h[\k]
    smlal2  v25.4s, v1.8h, v0.h[\k]
    smlal   v26.4s, v2.4h, v0.h[\k]
    smlal2  v27.4s, v2.8h, v0.h[\k]
    smlal   v28.4s, v3.4h, v0.h[\l]
    smlal2  v29.4s, v3.8h, v0.h[\l]
    smlal   v30.4s, v4.4h, v0.h[\l]
    smlal2  v31.4s, v4.8h, v0.h[\l]
.endm

EXPORT micro_linear_16
    CLEAR_SUMS
    mov     x5, x0
    mov     x9, x2
    cmp     x3, #4
    b.lo    2f
.p2align 4
1:  ldr     q0, [x5], #16
    MULTIPLY_16 0, 0, 0, 0, 0
    MULTIPLY_16 1, 1, 1, 1, 1
    MULTIPLY_16 2, 2, 2, 2, 2
    MULTIPLY_16 3, 3, 3, 3, 3
    MULTIPLY_16 4, 4, 4, 4, 4
    MULTIPLY_16 5, 5, 5, 5, 5
    MULTIPLY_16 6, 6, 6, 6, 6
    MULTIPLY_16 7, 7, 7, 7, 7
    add     x1, x1, #1024
    subs    x9, x9, #8
    b.ne    1b
    mov     x6, x1
    add     x7, x1, #256
    OUTPUTS v16, v17, v18, v19
    OUTPUTS v20, v21, v22, v23
    OUTPUTS v24, v25, v26, v27
    OUTPUTS v28, v29, v30, v31
    mov     x1, x7
    subs    x3, x3, #4
    b.ne    micro_linear_16
    ret
2:  cmp     x3, #2
    b.lo    4f
3:  ldr     q0, [x5], #16
    MULTIPLY_16 0, 0, 0, 1, 1
    MULTIPLY_16 1, 2, 2, 3, 3
    MULTIPLY_16 2, 4, 4, 5, 5
    MULTIPLY_16 3, 6, 6, 7, 7
    add     x1, x1, #512
    subs    x9, x9, #8
    b.ne    3b
    ADD_SUMS v16, v17, v18, v19, v24, v25, v26, v27
    ADD_SUMS v20, v21, v22, v23, v28, v29, v30, v31
    mov     x6, x1
    add     x7, x1, #128
    OUTPUTS v16, v17, v18, v19
    OUTPUTS v20, v21, v22, v23
    mov     x1, x7
    subs    x3, x3, #2
    b.ne    micro_linear_16
    ret
4:  ldr     q0, [x5], #16
    MULTIPLY_16 0, 0, 1, 2, 3
    MULTIPLY_16 1, 4, 5, 6, 7
    add     x1, x1, #256
    subs    x9, x9, #8
    b.ne    4b
    ADD_SUMS v16, v17, v18, v19, v20, v21, v22, v23
    ADD_SUMS v24, v25, v26, v27, v28, v29, v30, v31
    ADD_SUMS v16, v17, v18, v19, v24, v25, v26, v27
    mov     x6, x1
    add     x7, x1, #64
    OUTPUTS v16, v17, v18, v19
    mov     x1, x7
    ret

// 8-bit weights. A 16-bit input is 256 high + low. With low - 128 in place of low, both halves are signed bytes, and
// one instruction multiplies and adds 16 of them. What the 128 leaves out is the same on every step, so it lies behind
// the weights, already summed. 128 bytes are two sets of 16 outputs by 4 inputs.
.macro MULTIPLY_8 step, i, j
    ldp     q2, q3, [x1, #(\step * 128)]
    ldp     q4, q5, [x1, #(\step * 128 + 32)]
    sdot    v16.4s, v2.16b, v0.4b[\i]
    sdot    v17.4s, v3.16b, v0.4b[\i]
    sdot    v18.4s, v4.16b, v0.4b[\i]
    sdot    v19.4s, v5.16b, v0.4b[\i]
    sdot    v24.4s, v2.16b, v1.4b[\i]
    sdot    v25.4s, v3.16b, v1.4b[\i]
    sdot    v26.4s, v4.16b, v1.4b[\i]
    sdot    v27.4s, v5.16b, v1.4b[\i]
    ldp     q2, q3, [x1, #(\step * 128 + 64)]
    ldp     q4, q5, [x1, #(\step * 128 + 96)]
    sdot    v20.4s, v2.16b, v0.4b[\j]
    sdot    v21.4s, v3.16b, v0.4b[\j]
    sdot    v22.4s, v4.16b, v0.4b[\j]
    sdot    v23.4s, v5.16b, v0.4b[\j]
    sdot    v28.4s, v2.16b, v1.4b[\j]
    sdot    v29.4s, v3.16b, v1.4b[\j]
    sdot    v30.4s, v4.16b, v1.4b[\j]
    sdot    v31.4s, v5.16b, v1.4b[\j]
.endm

// The next 16 inputs: high bytes in v0, low bytes less 128 in v1. Needs 0x80 in every byte of v7.
.macro SPLIT_INPUTS
    ldp     q2, q3, [x5], #32
    uzp2    v0.16b, v2.16b, v3.16b
    uzp1    v1.16b, v2.16b, v3.16b
    eor     v1.16b, v1.16b, v7.16b
.endm

// 256 high + low + what the 128 left out.
.macro WHOLE_SUMS a, b, c, d, e, f, g, h
    ldp     q0, q1, [x1], #32
    ldp     q2, q3, [x1], #32
    shl     \a\().4s, \a\().4s, #8
    shl     \b\().4s, \b\().4s, #8
    shl     \c\().4s, \c\().4s, #8
    shl     \d\().4s, \d\().4s, #8
    ADD_SUMS \a, \b, \c, \d, \e, \f, \g, \h
    ADD_SUMS \a, \b, \c, \d, v0, v1, v2, v3
.endm

EXPORT micro_linear_8
    CLEAR_SUMS
    movi    v7.16b, #0x80
    mov     x5, x0
    mov     x9, x2
    cmp     x3, #2
    b.lo    2f
.p2align 4
1:  SPLIT_INPUTS
    MULTIPLY_8 0, 0, 0
    MULTIPLY_8 1, 1, 1
    MULTIPLY_8 2, 2, 2
    MULTIPLY_8 3, 3, 3
    add     x1, x1, #512
    subs    x9, x9, #16
    b.ne    1b
    WHOLE_SUMS v16, v17, v18, v19, v24, v25, v26, v27
    WHOLE_SUMS v20, v21, v22, v23, v28, v29, v30, v31
    mov     x6, x1
    add     x7, x1, #128
    OUTPUTS v16, v17, v18, v19
    OUTPUTS v20, v21, v22, v23
    mov     x1, x7
    subs    x3, x3, #2
    b.ne    micro_linear_8
    ret
2:  SPLIT_INPUTS
    MULTIPLY_8 0, 0, 1
    MULTIPLY_8 1, 2, 3
    add     x1, x1, #256
    subs    x9, x9, #16
    b.ne    2b
    ADD_SUMS v16, v17, v18, v19, v20, v21, v22, v23
    ADD_SUMS v24, v25, v26, v27, v28, v29, v30, v31
    WHOLE_SUMS v16, v17, v18, v19, v24, v25, v26, v27
    mov     x6, x1
    add     x7, x1, #64
    OUTPUTS v16, v17, v18, v19
    mov     x1, x7
    ret

// ------------------------------------------------------------------------------------------------------ one step

.equ FEATURES, 0                    // 80 shorts
.equ WX, 160                        // 384 floats
.equ RH, 1696                       // 384 floats
.equ HIDDEN, 3232                   // 128 shorts
.equ STEP_SIZE, 3488

// void micro_predict(const Network *network, void *memory, const float power[128], float out[16])
EXPORT micro_predict
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    sub     sp, sp, #STEP_SIZE
    ldr     w19, [x0, #NET_WIDTH]
    add     x20, x0, #NET_WEIGHTS
    add     x21, x1, #MEM_STATE
    mov     x22, x3
    ADDRESS x23, micro_linear_16
    ADDRESS x9, micro_linear_8
.ifdef ELF
    ldr     w10, [x0, #NET_NARROW]
    cmp     w10, #1
.else
    cmp     w19, #128
.endif
    csel    x23, x9, x23, eq
    add     x26, x19, x19, lsl #1                       // 3 widths

    mov     x0, x1
    mov     x1, x2
    add     x2, sp, #FEATURES
    bl      micro_features
    add     x0, sp, #FEATURES
    mov     x1, x20
    mov     x2, #80
    lsr     x3, x19, #4
    add     x4, sp, #WX
    blr     x23
    mov     x20, x1
    add     x0, sp, #WX
    mov     x1, x19
    bl      micro_tanh
    add     x0, sp, #WX
    add     x1, sp, #HIDDEN
    mov     x2, x19
    ADDRESS x9, feature_constants
    ldr     s0, [x9, #36]                               // 32767
    bl      micro_quantize

    add     x24, sp, #HIDDEN                            // a layer's input
    add     x25, x21, x19, lsl #1                       // its state
    bl      layer
    mov     x24, x25
    add     x25, x25, x19, lsl #1
    bl      layer

    // The last layer still sees the embedding of the step before.
    mov     x0, x21
    mov     x1, x20
    mov     x2, x26
    mov     x3, #1
    mov     x4, x22
    blr     x23
    mov     x0, x22
    mov     x1, #16
    bl      micro_sigmoid
    add     x9, sp, #HIDDEN
1:  ldp     q0, q1, [x9], #32
    stp     q0, q1, [x21], #32
    subs    x19, x19, #16
    b.ne    1b

    add     sp, sp, #STEP_SIZE
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x29, x30, [sp], #80
    ret

// One GRU, inside micro_predict and with its registers. It pushes 16 bytes, so offsets from sp move by 16.
.p2align 4
layer:
    str     x30, [sp, #-16]!
    mov     x0, x24
    mov     x1, x20
    mov     x2, x19
    lsr     x3, x26, #4
    add     x4, sp, #(WX + 16)
    blr     x23
    mov     x0, x25
    mov     x2, x19
    lsr     x3, x26, #4
    add     x4, sp, #(RH + 16)
    blr     x23
    mov     x20, x1
    mov     x0, x25
    add     x1, sp, #(WX + 16)
    add     x2, sp, #(RH + 16)
    mov     x3, x19
    bl      micro_gru
    ldr     x30, [sp], #16
    ret

// ------------------------------------------------------------------------------------------------- reading a file

// Files hold 16-bit weights in tiles of [pairs of inputs][2 halves of 8 outputs][output][2 inputs], for each layer
// followed by a scale and an offset for every output.

// One tile, weights kept as they are.
// x0 file, moves on; x1 where the tile goes; x2 inputs; x3 bytes from one input to the next.
// Returns the change of each output's scale in v18 to v21.
.p2align 4
tile_16:
    fmov    v18.4s, #1.0
    fmov    v19.4s, #1.0
    fmov    v20.4s, #1.0
    fmov    v21.4s, #1.0
1:  ldp     q0, q1, [x0], #32
    ldp     q2, q3, [x0], #32
    uzp1    v4.8h, v0.8h, v1.8h
    uzp1    v5.8h, v2.8h, v3.8h
    uzp2    v6.8h, v0.8h, v1.8h
    uzp2    v7.8h, v2.8h, v3.8h
    stp     q4, q5, [x1]
    add     x1, x1, x3
    stp     q6, q7, [x1]
    add     x1, x1, x3
    subs    x2, x2, #2
    b.ne    1b
    ret

// Eight weights of four outputs, times 127 / the largest of their output, to the nearest and ties away from zero.
.macro COARSEN x, first, second
    sshll   v4.4s, \x\().4h, #0
    sshll2  v5.4s, \x\().8h, #0
    scvtf   v4.4s, v4.4s
    scvtf   v5.4s, v5.4s
    fmul    v4.4s, v4.4s, v30.4s
    fmul    v5.4s, v5.4s, v30.4s
    fdiv    v4.4s, v4.4s, \first\().4s
    fdiv    v5.4s, v5.4s, \second\().4s
    fcvtas  v4.4s, v4.4s
    fcvtas  v5.4s, v5.4s
    xtn     \x\().4h, v4.4s
    xtn2    \x\().8h, v5.4s
.endm

.macro COARSE_QUARTER quarter, first, second, sum
    ldr     q0, [x0, #(\quarter * 16)]
    ldr     q1, [x0, #(\quarter * 16 + 64)]
    COARSEN v0, \first, \second
    COARSEN v1, \first, \second
    zip1    v2.4s, v0.4s, v1.4s
    zip2    v3.4s, v0.4s, v1.4s
    xtn     v2.8b, v2.8h
    xtn2    v2.16b, v3.8h
    str     q2, [x1, #(\quarter * 16)]
    sdot    \sum\().4s, v2.16b, v31.16b
.endm

// One tile in 8 bits: half the memory to read on every step, for a network that was trained with weights this coarse.
// Arguments and result as above, but x3 is for four inputs, and x4 is where 128 times each output's weights goes.
.p2align 4
tile_8:
    stp     d8, d9, [sp, #-16]!
    movi    v16.8h, #1
    movi    v17.8h, #1
    mov     x9, x0
    mov     x10, x2
1:  ldp     q0, q1, [x9], #32
    ldp     q2, q3, [x9], #32
    abs     v0.8h, v0.8h
    abs     v1.8h, v1.8h
    abs     v2.8h, v2.8h
    abs     v3.8h, v3.8h
    umaxp   v0.8h, v0.8h, v1.8h
    umaxp   v2.8h, v2.8h, v3.8h
    umax    v16.8h, v16.8h, v0.8h
    umax    v17.8h, v17.8h, v2.8h
    subs    x10, x10, #2
    b.ne    1b
    ushll   v18.4s, v16.4h, #0
    ushll2  v19.4s, v16.8h, #0
    ushll   v20.4s, v17.4h, #0
    ushll2  v21.4s, v17.8h, #0
    ucvtf   v18.4s, v18.4s
    ucvtf   v19.4s, v19.4s
    ucvtf   v20.4s, v20.4s
    ucvtf   v21.4s, v21.4s
    zip1    v22.4s, v18.4s, v18.4s
    zip2    v23.4s, v18.4s, v18.4s
    zip1    v24.4s, v19.4s, v19.4s
    zip2    v25.4s, v19.4s, v19.4s
    zip1    v26.4s, v20.4s, v20.4s
    zip2    v27.4s, v20.4s, v20.4s
    zip1    v28.4s, v21.4s, v21.4s
    zip2    v29.4s, v21.4s, v21.4s
    ADDRESS x9, feature_constants
    add     x9, x9, #40
    ld1r    {v30.4s}, [x9]                              // 127
    movi    v31.16b, #1
    movi    v16.2d, #0
    movi    v17.2d, #0
    movi    v8.2d, #0
    movi    v9.2d, #0
2:  COARSE_QUARTER 0, v22, v23, v16
    COARSE_QUARTER 1, v24, v25, v17
    COARSE_QUARTER 2, v26, v27, v8
    COARSE_QUARTER 3, v28, v29, v9
    add     x0, x0, #128
    add     x1, x1, x3
    subs    x2, x2, #4
    b.ne    2b
    shl     v16.4s, v16.4s, #7
    shl     v17.4s, v17.4s, #7
    shl     v8.4s, v8.4s, #7
    shl     v9.4s, v9.4s, #7
    stp     q16, q17, [x4]
    stp     q8, q9, [x4, #32]
    fdiv    v18.4s, v18.4s, v30.4s
    fdiv    v19.4s, v19.4s, v30.4s
    fdiv    v20.4s, v20.4s, v30.4s
    fdiv    v21.4s, v21.4s, v30.4s
    ldp     d8, d9, [sp], #16
    ret

// Sets w26 if one of the 16 numbers in v0 to v3 is not finite. One of them would make every sample full scale.
.macro CHECK_FINITE
    fabs    v4.4s, v0.4s
    fabs    v5.4s, v1.4s
    fabs    v6.4s, v2.4s
    fabs    v7.4s, v3.4s
    umax    v4.4s, v4.4s, v5.4s
    umax    v6.4s, v6.4s, v7.4s
    umax    v4.4s, v4.4s, v6.4s
    umaxv   s4, v4.4s
    fmov    w9, s4
    lsr     w9, w9, #23
    cmp     w9, #255
    csinc   w26, w26, wzr, ne
.endm

// Are weights kept in 8 bits here? They are in micro-128, if the processor can multiply them. Sets the flag eq.
.macro IS_NARROW
.ifdef ELF
    ldr     x9, [x29]                                   // the frame of micro_network_load
    ldr     w9, [x9, #108]
    cmp     w9, #1
.else
    cmp     w21, #128
.endif
.endm

.ifdef ELF
// The same rounding for processors without `sdot`, with the results kept in 16 bits. Every output stays the same.
// Arguments and result as for tile_16.
.p2align 4
tile_coarse:
    movi    v16.8h, #1
    movi    v17.8h, #1
    mov     x9, x0
    mov     x10, x2
1:  ldp     q0, q1, [x9], #32
    ldp     q2, q3, [x9], #32
    abs     v0.8h, v0.8h
    abs     v1.8h, v1.8h
    abs     v2.8h, v2.8h
    abs     v3.8h, v3.8h
    umaxp   v0.8h, v0.8h, v1.8h
    umaxp   v2.8h, v2.8h, v3.8h
    umax    v16.8h, v16.8h, v0.8h
    umax    v17.8h, v17.8h, v2.8h
    subs    x10, x10, #2
    b.ne    1b
    ushll   v18.4s, v16.4h, #0
    ushll2  v19.4s, v16.8h, #0
    ushll   v20.4s, v17.4h, #0
    ushll2  v21.4s, v17.8h, #0
    ucvtf   v18.4s, v18.4s
    ucvtf   v19.4s, v19.4s
    ucvtf   v20.4s, v20.4s
    ucvtf   v21.4s, v21.4s
    zip1    v22.4s, v18.4s, v18.4s
    zip2    v23.4s, v18.4s, v18.4s
    zip1    v24.4s, v19.4s, v19.4s
    zip2    v25.4s, v19.4s, v19.4s
    zip1    v26.4s, v20.4s, v20.4s
    zip2    v27.4s, v20.4s, v20.4s
    zip1    v28.4s, v21.4s, v21.4s
    zip2    v29.4s, v21.4s, v21.4s
    ADDRESS x9, feature_constants
    add     x9, x9, #40
    ld1r    {v30.4s}, [x9]                              // 127
2:  ldp     q0, q1, [x0], #32
    ldp     q2, q3, [x0], #32
    COARSEN v0, v22, v23
    COARSEN v1, v24, v25
    COARSEN v2, v26, v27
    COARSEN v3, v28, v29
    uzp1    v4.8h, v0.8h, v1.8h
    uzp1    v5.8h, v2.8h, v3.8h
    uzp2    v6.8h, v0.8h, v1.8h
    uzp2    v7.8h, v2.8h, v3.8h
    stp     q4, q5, [x1]
    add     x1, x1, x3
    stp     q6, q7, [x1]
    add     x1, x1, x3
    subs    x2, x2, #2
    b.ne    2b
    fdiv    v18.4s, v18.4s, v30.4s
    fdiv    v19.4s, v19.4s, v30.4s
    fdiv    v20.4s, v20.4s, v30.4s
    fdiv    v21.4s, v21.4s, v30.4s
    ret
.endif

// One matrix of x24 inputs and x25 tiles, from x19 in the file to x20, with its scales and offsets.
.p2align 4
matrix:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x27, x28, [sp, #16]
    lsl     x9, x24, #5
    madd    x22, x9, x25, x19                           // the scales in the file
    add     x23, x22, x25, lsl #6                       // the offsets
1:  mov     x27, #2                                     // tiles side by side
    IS_NARROW
    b.eq    2f
    mov     x27, #4
2:  cmp     x27, x25
    b.ls    3f
    lsr     x27, x27, #1
    b       2b
3:  mov     x28, #0
4:  mov     x0, x19
    mov     x2, x24
    IS_NARROW
    b.eq    5f
    add     x1, x20, x28, lsl #5
    lsl     x3, x27, #5
    mul     x9, x24, x3
    add     x9, x20, x9
    add     x9, x9, x28, lsl #6
    str     x9, [sp, #32]                               // where this tile's scales go
.ifdef ELF
    cmp     w21, #128
    b.ne    7f
    bl      tile_coarse
    b       6f
7:
.endif
    bl      tile_16
    b       6f
5:  add     x1, x20, x28, lsl #6
    lsl     x3, x27, #6
    mul     x4, x24, x3
    add     x4, x20, x4, lsr #2
    add     x4, x4, x28, lsl #6
    add     x9, x4, x27, lsl #6
    str     x9, [sp, #32]
    bl      tile_8
6:  mov     x19, x0
    ldr     x10, [sp, #32]
    ldp     q0, q1, [x22], #32
    ldp     q2, q3, [x22], #32
    CHECK_FINITE
    fmul    v0.4s, v0.4s, v18.4s
    fmul    v1.4s, v1.4s, v19.4s
    fmul    v2.4s, v2.4s, v20.4s
    fmul    v3.4s, v3.4s, v21.4s
    stp     q0, q1, [x10]
    stp     q2, q3, [x10, #32]
    add     x10, x10, x27, lsl #6
    ldp     q0, q1, [x23], #32
    ldp     q2, q3, [x23], #32
    CHECK_FINITE
    stp     q0, q1, [x10], #32
    stp     q2, q3, [x10], #32
    add     x28, x28, #1
    cmp     x28, x27
    b.ne    4b
    mov     x20, x10
    subs    x25, x25, x27
    b.ne    1b
    mov     x19, x23
    ldp     x27, x28, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// int micro_network_load(Network **out, const void *bytes, size_t size)
// Reads a packed .nfw file. Its size says which network it is. Returns 0, or a number for micro_error.
EXPORT micro_network_load
    stp     x29, x30, [sp, #-112]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x27, x0
    mov     x19, x1
    // A file has 24 width^2 + 360 width + 128 bytes.
    mov     w21, #32
1:  mov     w9, #24
    mul     w9, w9, w21
    add     w9, w9, #360
    mul     w9, w9, w21
    add     w9, w9, #128
    cmp     x2, x9
    b.eq    2f
    lsl     w21, w21, #1
    cmp     w21, #128
    b.ls    1b
    mov     w0, #1
    b       9f
2:  add     x0, sp, #96
    add     x2, x2, #NET_WEIGHTS                        // 8-bit weights need less
    mov     x1, #64
    CALL_C  posix_memalign
    cbz     w0, 3f
    mov     w0, #3
    b       9f
3:  ldr     x28, [sp, #96]
    str     w21, [x28, #NET_WIDTH]
.ifdef ELF
    mov     x0, #16                                     // AT_HWCAP
    bl      getauxval
    ubfx    w9, w0, #20, #1                             // HWCAP_ASIMDDP: the processor has `sdot`
    cmp     w21, #128
    csel    w9, w9, wzr, eq
    str     w9, [x28, #NET_NARROW]
    str     w9, [sp, #108]                              // for IS_NARROW
.endif
    add     x20, x28, #NET_WEIGHTS
    mov     w26, #0
    mov     x24, #80
    lsr     x25, x21, #4
    bl      matrix
    mov     w9, #4                                      // input and state of two GRUs
4:  str     w9, [sp, #104]
    mov     x24, x21
    add     x25, x21, x21, lsl #1
    lsr     x25, x25, #4
    bl      matrix
    ldr     w9, [sp, #104]
    subs    w9, w9, #1
    b.ne    4b
    add     x24, x21, x21, lsl #1
    mov     x25, #1
    bl      matrix
    cbz     w26, 5f
    mov     x0, x28
    CALL_C  free
    mov     w0, #2
    b       9f
5:  str     x28, [x27]
    mov     w0, #0
9:  ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #112
    ret

// int micro_network_width(const Network *network): units per layer, 32, 64 or 128.
EXPORT micro_network_width
    ldr     w0, [x0, #NET_WIDTH]
    ret

// void micro_network_free(Network *network)
EXPORT micro_network_free
    JUMP_C  free
