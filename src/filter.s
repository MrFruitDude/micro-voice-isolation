// Turns the network's estimates into sound: one gate for the caller and a gain for each of 8 bands.
//
// C callers declare:
//     typedef struct { float audible, share, low, high, release, mask; } MicroSettings;
//     typedef void (*MicroEmit)(void *context, const int16_t *samples, size_t n);
// Functions that return int give 0, or a number that micro_error turns into words.

.include "layout.inc"

.section __TEXT,__const
.p2align 4
ramp:           .long 0, 0x3f800000, 0x40000000, 0x40400000         // 0 to 7
                .long 0x40800000, 0x40a00000, 0x40c00000, 0x40e00000
scored:         .long 0x3f4ccccd, 0x3e4ccccd, 0x3df5c28f            // audible 0.80, share 0.20, low 0.12
                .long 0x3f0f5c29, 0x3f428f5c, 0x3f733333            // high 0.56, release 0.76, mask 0.95
scored_mask_32: .long 0x3f5c28f6                                    // 0.86
rates:          .long 8000, 16000, 24000, 32000, 44100, 48000
error_size:     .asciz "not a Micro weights file"
error_damaged:  .asciz "damaged Micro weights file"
error_memory:   .asciz "out of memory"
error_rate:     .asciz "unsupported sample rate"
error_settings: .asciz "unusable settings"
error_other:    .asciz "unknown error"

.text

// ----------------------------------------------------------------------------------------------- the short filter

// Eight samples from x1 on, filtered with a short symmetric FIR. No multiply-add here is fused, because none was in
// the scored filters. The four taps are \t0 to \t3 for samples 0 to 3 and \u0 to \u3 for samples 4 to 7.
.macro CONVOLVE t0, t1, t2, t3, u0, u1, u2, u3
    ldur    q16, [x1, #6]
    ldur    q17, [x1, #4]
    ldur    q18, [x1, #8]
    ldur    q19, [x1, #2]
    ldur    q20, [x1, #10]
    ldr     q21, [x1]
    ldur    q22, [x1, #12]
    add     x1, x1, #16
    saddl   v23.4s, v17.4h, v18.4h                      // Sums of two samples convert exactly.
    saddl2  v24.4s, v17.8h, v18.8h
    saddl   v25.4s, v19.4h, v20.4h
    saddl2  v26.4s, v19.8h, v20.8h
    saddl   v27.4s, v21.4h, v22.4h
    saddl2  v28.4s, v21.8h, v22.8h
    sshll   v17.4s, v16.4h, #0
    sshll2  v18.4s, v16.8h, #0
    scvtf   v17.4s, v17.4s
    scvtf   v18.4s, v18.4s
    scvtf   v23.4s, v23.4s
    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s
    scvtf   v26.4s, v26.4s
    scvtf   v27.4s, v27.4s
    scvtf   v28.4s, v28.4s
    fmul    v17.4s, v17.4s, \t0
    fmul    v18.4s, v18.4s, \u0
    fmul    v23.4s, v23.4s, \t1
    fmul    v24.4s, v24.4s, \u1
    fmul    v25.4s, v25.4s, \t2
    fmul    v26.4s, v26.4s, \u2
    fmul    v27.4s, v27.4s, \t3
    fmul    v28.4s, v28.4s, \u3
    fadd    v17.4s, v17.4s, v23.4s
    fadd    v18.4s, v18.4s, v24.4s
    fadd    v17.4s, v17.4s, v25.4s
    fadd    v18.4s, v18.4s, v26.4s
    fadd    v17.4s, v17.4s, v27.4s
    fadd    v18.4s, v18.4s, v28.4s
    fcvtns  v17.4s, v17.4s
    fcvtns  v18.4s, v18.4s
    sqxtn   v17.4h, v17.4s
    sqxtn2  v17.8h, v18.4s
    str     q17, [x2], #16
.endm

// Tap \k at the times in v4 and v5: the last block's tap in v1 plus time times the change per sample in v3.
.macro GLIDE k, early, late
    dup     v7.4s, v1.s[\k]
    fmul    \early\().4s, v4.4s, v3.s[\k]
    fmul    \late\().4s, v5.4s, v3.s[\k]
    fadd    \early\().4s, v7.4s, \early\().4s
    fadd    \late\().4s, v7.4s, \late\().4s
.endm

// x19 is the filter. One block of input is complete: filter one block of sound and give it to the listener.
// In: x21 the most samples to give, x22 the listener, x23 its context. Out: x0 samples given.
.equ PREDICTION, 0                  // 16 floats
.equ POWER, 64                      // 128 floats
.equ OUTPUT, 576                    // one block of samples
.equ ADVANCE_SIZE, 576 + 2 * MAX_HOP + 32
.p2align 4
advance:
    stp     x29, x30, [sp, #-112]!
    mov     x29, sp
    stp     x24, x25, [sp, #16]
    str     x26, [sp, #32]
    stp     d8, d9, [sp, #48]
    stp     d10, d11, [sp, #64]
    stp     d12, d13, [sp, #80]
    stp     d14, d15, [sp, #96]
    sub     sp, sp, #ADVANCE_SIZE
    ldr     w24, [x19, #F_HOP]
    add     x25, x19, #F_INPUT

    lsr     x9, x24, #1
    add     x9, x9, #SIDE
    add     x0, x25, x9, lsl #1
    mov     x1, x24
    add     x2, sp, #POWER
    bl      _micro_power
    ldr     x0, [x19, #F_NETWORK]
    add     x1, x19, #F_MEMORY
    add     x2, sp, #POWER
    add     x3, sp, #PREDICTION
    bl      _micro_predict

    // The gate: a smooth step between `low` and `high`.
    ldp     s0, s1, [sp, #PREDICTION]
    ldp     s2, s3, [x19, #(F_SETTINGS + SET_AUDIBLE)]
    ldp     s4, s5, [x19, #(F_SETTINGS + SET_LOW)]
    ldp     s6, s7, [x19, #(F_SETTINGS + SET_RELEASE)]
    ldr     s16, [x19, #F_HOLD]
    fmul    s0, s2, s0
    fmul    s1, s3, s1
    fadd    s0, s0, s1
    fmul    s16, s16, s6
    fmaxnm  s0, s0, s16
    str     s0, [x19, #F_HOLD]
    fsub    s0, s0, s4
    fsub    s5, s5, s4
    fdiv    s0, s0, s5
    movi    d1, #0
    fmov    s2, #1.0
    fmax    s0, s0, s1
    fmin    s0, s0, s2
    fmov    s3, #3.0
    fadd    s4, s0, s0
    fsub    s3, s3, s4
    fmul    s0, s0, s0
    fmul    s0, s0, s3                                  // the gain

    // Fit the gains with four taps. The sound keeps its bandwidth, also above the 8 kHz the network hears.
    fsub    s2, s2, s7
    dup     v2.4s, v2.s[0]
    ldp     q3, q4, [sp, #(PREDICTION + 32)]
    fmul    v5.4s, v3.4s, v7.s[0]
    fmul    v6.4s, v4.4s, v7.s[0]
    fmul    v5.4s, v5.4s, v3.4s
    fmul    v6.4s, v6.4s, v4.4s
    fadd    v5.4s, v2.4s, v5.4s
    fadd    v6.4s, v2.4s, v6.4s
    fmul    v5.4s, v5.4s, v0.s[0]
    fmul    v6.4s, v6.4s, v0.s[0]
    ldr     x9, [x19, #F_BASIS]
    movi    v0.2d, #0                                   // the taps
.irp mask, v5, v6
    ldp     q16, q17, [x9], #32
    ldp     q18, q19, [x9], #32
    fmul    v16.4s, v16.4s, \mask\().s[0]
    fmul    v17.4s, v17.4s, \mask\().s[1]
    fmul    v18.4s, v18.4s, \mask\().s[2]
    fmul    v19.4s, v19.4s, \mask\().s[3]
    fadd    v0.4s, v0.4s, v16.4s
    fadd    v0.4s, v0.4s, v17.4s
    fadd    v0.4s, v0.4s, v18.4s
    fadd    v0.4s, v0.4s, v19.4s
.endr

    // Glide from the last block's taps to these over the first quarter. The call's first block has none before it.
    mov     x1, x25
    add     x2, sp, #OUTPUT
    mov     x3, x24                                     // samples to go
    ldr     w9, [x19, #F_FIRST]
    cbnz    w9, 2f
    lsr     x4, x24, #2                                 // a multiple of 8 at every rate
    sub     x3, x3, x4
    ldr     q1, [x19, #F_LAST]
    scvtf   s2, w4
    dup     v2.4s, v2.s[0]
    fsub    v3.4s, v0.4s, v1.4s
    fdiv    v3.4s, v3.4s, v2.4s                         // the change per sample
    adrp    x9, ramp@PAGE
    add     x9, x9, ramp@PAGEOFF
    ldp     q4, q5, [x9]                                // the time
    fmov    v2.4s, #8.0
.p2align 4
1:
    GLIDE   0, v8, v12
    GLIDE   1, v9, v13
    GLIDE   2, v10, v14
    GLIDE   3, v11, v15
    fadd    v4.4s, v4.4s, v2.4s
    fadd    v5.4s, v5.4s, v2.4s
    CONVOLVE v8.4s, v9.4s, v10.4s, v11.4s, v12.4s, v13.4s, v14.4s, v15.4s
    subs    x4, x4, #8
    b.ne    1b

2:  str     q0, [x19, #F_LAST]
    fcmeq   v1.4s, v0.4s, #0.0
    uminv   s1, v1.4s
    fmov    w9, s1
    cbnz    w9, 5f
    lsr     x4, x3, #3
.p2align 4
3:  CONVOLVE v0.s[0], v0.s[1], v0.s[2], v0.s[3], v0.s[0], v0.s[1], v0.s[2], v0.s[3]
    subs    x4, x4, #1
    b.ne    3b
    ands    x3, x3, #7
    b.eq    7f
    // Only 44.1 kHz leaves a partial vector.
4:  ldrsh   w9, [x1, #6]
    ldrsh   w10, [x1, #4]
    ldrsh   w11, [x1, #8]
    add     w10, w10, w11
    ldrsh   w11, [x1, #2]
    ldrsh   w12, [x1, #10]
    add     w11, w11, w12
    ldrsh   w12, [x1, #12]
    ldrsh   w13, [x1], #2
    add     w12, w12, w13
    scvtf   s1, w9
    scvtf   s2, w10
    scvtf   s3, w11
    scvtf   s4, w12
    fmul    s1, s1, v0.s[0]
    fmul    s2, s2, v0.s[1]
    fmul    s3, s3, v0.s[2]
    fmul    s4, s4, v0.s[3]
    fadd    s1, s1, s2
    fadd    s1, s1, s3
    fadd    s1, s1, s4
    fcvtns  s1, s1
    sqxtn   h1, s1
    str     h1, [x2], #2
    subs    x3, x3, #1
    b.ne    4b
    b       7f

    // A closed gate is silence.
5:  movi    v1.2d, #0
6:  str     q1, [x2], #16                               // up to 5 samples too many, which OUTPUT has room for
    subs    x3, x3, #8
    b.hi    6b

    // Only the last half block and the filter's reach carry over.
7:  lsr     x9, x24, #1
    add     x9, x9, #SIDE
    mov     x10, x25
    add     x11, x25, x24, lsl #1
8:  ldp     q0, q1, [x11], #32
    stp     q0, q1, [x10], #32
    subs    x9, x9, #16
    b.hi    8b

    // The first block's first half lies before the call.
    ldr     w9, [x19, #F_FIRST]
    lsr     x10, x24, #1
    cmp     w9, #0
    csel    x10, x10, xzr, ne
    str     wzr, [x19, #F_FIRST]
    str     wzr, [x19, #F_FILLED]
    sub     x26, x24, x10
    cmp     x26, x21
    csel    x26, x26, x21, lo
    add     x9, sp, #OUTPUT
    add     x1, x9, x10, lsl #1
    mov     x0, x23
    mov     x2, x26
    blr     x22
    mov     x0, x26
    add     sp, sp, #ADVANCE_SIZE
    ldp     x24, x25, [sp, #16]
    ldr     x26, [sp, #32]
    ldp     d8, d9, [sp, #48]
    ldp     d10, d11, [sp, #64]
    ldp     d12, d13, [sp, #80]
    ldp     d14, d15, [sp, #96]
    ldp     x29, x30, [sp], #112
    ret

// ------------------------------------------------------------------------------------------------------- the API

// void micro_process(Micro *filter, const int16_t *samples, size_t n, MicroEmit emit, void *context)
// Takes any number of samples. `emit` gets the filtered ones, aligned with the input, as they become ready. It must
// not keep the pointer.
.globl _micro_process
.p2align 4
_micro_process:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    mov     x24, x2
    mov     x22, x3
    mov     x23, x4
    mov     x21, #-1
1:  cbz     x24, 2f
    ldp     w9, w10, [x19, #F_HOP]                      // and how much of it is filled
    sub     w11, w9, w10
    cmp     x24, x11
    csel    x11, x24, x11, lo                           // samples to take now
    lsr     w12, w9, #1
    add     w12, w12, w10
    add     x0, x19, #(F_INPUT + 2 * SIDE)
    add     x0, x0, x12, lsl #1
    mov     x1, x20
    lsl     x2, x11, #1
    add     x20, x20, x2
    sub     x24, x24, x11
    add     w10, w10, w11
    str     w10, [x19, #F_FILLED]
    bl      _memcpy
    ldp     w9, w10, [x19, #F_HOP]
    cmp     w9, w10
    b.ne    1b
    bl      advance
    b       1b
2:  ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp], #64
    ret

// void micro_finish(Micro *filter, MicroEmit emit, void *context)
// Gives back the remaining samples and forgets the call.
.globl _micro_finish
.p2align 4
_micro_finish:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     x23, [sp, #-16]!
    mov     x19, x0
    mov     x22, x1
    mov     x23, x2
    bl      _micro_pending
    mov     x21, x0
1:  cbz     x21, 2f
    ldp     w9, w10, [x19, #F_HOP]
    lsr     w12, w9, #1
    add     w12, w12, w10
    add     x0, x19, #(F_INPUT + 2 * SIDE)
    add     x0, x0, x12, lsl #1
    sub     w1, w9, w10
    lsl     x1, x1, #1
    bl      _bzero
    bl      advance
    sub     x21, x21, x0
    b       1b
2:  mov     x0, x19
    ldr     x23, [sp], #16
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x29, x30, [sp], #48
    b       _micro_reset

// size_t micro_pending(const Micro *filter): samples taken in but not yet given back.
.globl _micro_pending
.p2align 4
_micro_pending:
    ldp     w9, w10, [x0, #F_HOP]
    ldr     w11, [x0, #F_FIRST]
    lsr     w9, w9, #1
    cmp     w11, #0
    csel    w9, w9, wzr, eq
    add     w0, w9, w10
    ret

// size_t micro_delay_samples(const Micro *filter)
// Delay to allow for when the host needs one output sample per input sample: 48 ms.
.globl _micro_delay_samples
.p2align 4
_micro_delay_samples:
    ldr     w0, [x0, #F_HOP]
    add     w0, w0, w0, lsr #1
    ret

// void micro_reset(Micro *filter): forgets the call. Use it before another person takes the microphone.
.globl _micro_reset
.p2align 4
_micro_reset:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    mov     x19, x0
    add     x0, x0, #F_FILLED
    mov     x1, #(F_SIZE - F_FILLED)
    bl      _bzero
    mov     w9, #1
    str     w9, [x19, #F_FIRST]
    fmov    v0.4s, #-10.0
    str     s0, [x19, #(F_MEMORY + MEM_MAXIMUM)]
    stp     q0, q0, [x19, #(F_MEMORY + MEM_PEAK)]
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// void micro_settings(MicroSettings *settings, int width): the settings each network was scored with.
.globl _micro_settings
.p2align 4
_micro_settings:
    adrp    x9, scored@PAGE
    add     x9, x9, scored@PAGEOFF
    ldr     q0, [x9]
    ldp     s1, s2, [x9, #16]
    ldr     s3, [x9, #24]
    cmp     w1, #32
    fcsel   s2, s3, s2, eq
    str     q0, [x0]
    stp     s1, s2, [x0, #16]
    ret

// int micro_new(Micro **out, const Network *network, uint32_t rate, const MicroSettings *settings)
// One filter per microphone. Filters can share a network, which must outlive them.
// Rates: 8, 16, 24, 32, 44.1 and 48 kHz. Settings must be finite, with `low` below `high`, and the last two from 0
// to 1. NULL takes the settings the network was scored with.
.globl _micro_new
.p2align 4
_micro_new:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     w21, w2
    mov     x22, x3
    cbnz    x22, 1f
    add     x22, sp, #48
    mov     x0, x22
    ldr     w1, [x20, #NET_WIDTH]
    bl      _micro_settings
    // Each comparison is false for a number that is none.
1:  ldr     q0, [x22]
    fabs    v0.4s, v0.4s
    umaxv   s0, v0.4s
    fmov    w9, s0
    lsr     w9, w9, #23
    cmp     w9, #255
    b.eq    8f
    ldp     s0, s1, [x22, #SET_LOW]
    fcmp    s0, s1
    b.pl    8f
    ldp     s0, s1, [x22, #SET_RELEASE]
    fmov    s2, #1.0
    fcmp    s0, #0.0
    b.lt    8f
    fcmp    s0, s2
    b.hi    8f
    fcmp    s1, #0.0
    b.lt    8f
    fcmp    s1, s2
    b.hi    8f
    adrp    x9, rates@PAGE
    add     x9, x9, rates@PAGEOFF
    mov     w10, #0
2:  ldr     w11, [x9, w10, uxtw #2]
    cmp     w11, w21
    b.eq    3f
    add     w10, w10, #1
    cmp     w10, #6
    b.ne    2b
    mov     w0, #4
    b       9f
3:  adrp    x9, _micro_basis@PAGE
    add     x9, x9, _micro_basis@PAGEOFF
    add     x9, x9, x10, lsl #7
    str     x9, [sp, #72]
    mov     x0, #F_SIZE
    bl      _malloc
    cbz     x0, 7f
    str     x0, [x19]
    ldr     x9, [sp, #72]
    stp     x20, x9, [x0, #F_NETWORK]
    ldr     q0, [x22]
    ldr     d1, [x22, #16]
    str     q0, [x0, #F_SETTINGS]
    str     d1, [x0, #(F_SETTINGS + 16)]
    mov     w9, #32                                     // 32 ms, rounded to the nearest sample
    mul     w9, w21, w9
    add     w9, w9, #500
    mov     w10, #1000
    udiv    w9, w9, w10
    str     w9, [x0, #F_HOP]
    bl      _micro_reset
    mov     w0, #0
    b       9f
7:  mov     w0, #3
    b       9f
8:  mov     w0, #5
9:  ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x29, x30, [sp], #80
    ret

// void micro_free(Micro *filter)
.globl _micro_free
.p2align 4
_micro_free:
    b       _free

// const char *micro_error(int error)
.globl _micro_error
.p2align 4
_micro_error:
.irp name, size, damaged, memory, rate, settings
    adrp    x9, error_\name\()@PAGE
    add     x9, x9, error_\name\()@PAGEOFF
    subs    w0, w0, #1
    b.eq    1f
.endr
    adrp    x9, error_other@PAGE
    add     x9, x9, error_other@PAGEOFF
1:  mov     x0, x9
    ret
