// A fixed, analysis-only 256-point transform. The first pass works on eight interleaved sequences of 32 real points,
// four at a time. After the transpose each lane is a bin.

.section __TEXT,__const
.p2align 4
thirds:         .long 0x3eaaaaab, 0x3e2aaaab, 0x3f3504f3, 0         // 1/3, 1/6, 1/sqrt(2)
five_or_six:    .short -1, -1, -1, -1, -1, 0, 0, 0                  // Masks for 44.1 kHz.
                .short -1, -1, -1, -1, -1, -1, 0, 0

.text

.equ TIME, 0                        // 256 windowed samples
.equ PARTS, 1024                    // 4 transforms of 8 points: X0, X4, then X7, X6, X5 as re, im
.equ FREQ, 1536                     // [4 rows][2 halves of 4 bins][2 halves of 4 lanes][re, im]
.equ SIZE, 3584

// Eight sums of samples in v0 and v1, already converted, times the next eight points of the window.
.macro WINDOWED
    ldp     q2, q3, [x4], #32
    fmul    v0.4s, v0.4s, v2.4s
    fmul    v1.4s, v1.4s, v3.4s
    stp     q0, q1, [x5], #32
.endm

// The same where the average divides by 3 or 6. That product is rounded before the sample comes in.
.macro WINDOWED_BY lane
    ldp     q2, q3, [x4], #32
    fmul    v2.4s, v2.4s, v7.s[\lane]
    fmul    v3.4s, v3.4s, v7.s[\lane]
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    fmul    v0.4s, v0.4s, v2.4s
    fmul    v1.4s, v1.4s, v3.4s
    stp     q0, q1, [x5], #32
.endm

// (re, im) at \from in PARTS, turned by the pair of table numbers c, s in \w: (re c + im s, im c - re s).
.macro TURN re, im, w, c, s
    fmul    v30.4s, \im\().4s, \w\().s[\s]
    fmul    v31.4s, \im\().4s, \w\().s[\c]
    fmla    v30.4s, \re\().4s, \w\().s[\c]
    fmls    v31.4s, \re\().4s, \w\().s[\s]
    mov     \re\().16b, v30.16b
    mov     \im\().16b, v31.16b
.endm

// A 4-point transform of (v0, v1), (v2, v3), (v4, v5), (v6, v7).
// Out: v16, v17; v18, v19; v20, v21; v22, v23.
.macro FOUR
    fadd    v24.4s, v0.4s, v4.4s
    fadd    v25.4s, v1.4s, v5.4s
    fsub    v26.4s, v0.4s, v4.4s
    fsub    v27.4s, v1.4s, v5.4s
    fadd    v28.4s, v2.4s, v6.4s
    fadd    v29.4s, v3.4s, v7.4s
    fsub    v30.4s, v2.4s, v6.4s
    fsub    v31.4s, v3.4s, v7.4s
    fadd    v16.4s, v24.4s, v28.4s
    fadd    v17.4s, v25.4s, v29.4s
    fadd    v18.4s, v26.4s, v31.4s
    fsub    v19.4s, v27.4s, v30.4s
    fsub    v20.4s, v24.4s, v28.4s
    fsub    v21.4s, v25.4s, v29.4s
    fsub    v22.4s, v26.4s, v31.4s
    fadd    v23.4s, v27.4s, v30.4s
.endm

// Where bin i of row m goes, below x7, which points at this half of the lanes.
.macro PUT re, im, m, i
    str     \re, [x7, #(\m * 512 + (\i / 4) * 256 + (\i % 4) * 16)]
    str     \im, [x7, #(\m * 512 + (\i / 4) * 256 + (\i % 4) * 16 + 64)]
.endm

// Bin i of all four rows, from the value at \from in each of the four parts.
// The input is real, so X1, X2, X3 are X7, X6, X5 with the sign of im changed. For them everything here runs on the
// changed signs: the table has the other sine, rows 1 and 3 change places, and im gets its sign back at the end.
.macro JOIN from, i, mirrored
    ldp     q0, q1, [x6, #(\from)]
    ldp     q2, q3, [x6, #(\from + 128)]
    ldp     q4, q5, [x6, #(\from + 256)]
    ldp     q6, q7, [x6, #(\from + 384)]
    ldp     q16, q17, [x8], #32
    TURN    v2, v3, v16, 0, 1
    TURN    v4, v5, v16, 2, 3
    TURN    v6, v7, v17, 0, 1
    FOUR
.if \mirrored
    fneg    v17.4s, v17.4s
    fneg    v19.4s, v19.4s
    fneg    v21.4s, v21.4s
    fneg    v23.4s, v23.4s
    PUT     q16, q17, 0, \i
    PUT     q22, q23, 1, \i
    PUT     q20, q21, 2, \i
    PUT     q18, q19, 3, \i
.else
    PUT     q16, q17, 0, \i
    PUT     q18, q19, 1, \i
    PUT     q20, q21, 2, \i
    PUT     q22, q23, 3, \i
.endif
.endm

// Second pass: turn (re, im) by the next four cosines and sines.
.macro TURN_NEXT re, im
    ldp     q16, q17, [x8], #32
    fmul    v18.4s, \im\().4s, v17.4s
    fmul    \im\().4s, \im\().4s, v16.4s
    fmla    v18.4s, \re\().4s, v16.4s
    fmls    \im\().4s, \re\().4s, v17.4s
    mov     \re\().16b, v18.16b
.endm

// void micro_power(const int16_t *samples, size_t n, float power[128])
// n is one block of 32 ms: 256, 512, 768, 1024, 1411 or 1536 samples. At 1411 it may read 4 bytes past the end.
// Samples stay in PCM units until the window. The transform sees the average of each 125 us, while the synthesis
// filter works on the original samples.
.globl _micro_power
.p2align 4
_micro_power:
    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]
    sub     sp, sp, #SIZE
    adrp    x4, _micro_window@PAGE
    add     x4, x4, _micro_window@PAGEOFF
    adrp    x9, thirds@PAGE
    ldr     q7, [x9, thirds@PAGEOFF]
    add     x5, sp, #TIME
    mov     w3, #32
    cmp     x1, #512
    b.eq    window_2
    cmp     x1, #256
    b.eq    window_1
    cmp     x1, #768
    b.eq    window_3
    cmp     x1, #1024
    b.eq    window_4
    cmp     x1, #1536
    b.eq    window_6

    // A 44.1 kHz block does not hold a whole number of samples per 125 us. Point k averages samples
    // floor(k n / 256) up to floor((k + 1) n / 256), which are 5 or 6.
    adrp    x9, five_or_six@PAGE
    add     x9, x9, five_or_six@PAGEOFF
    mov     x10, #0                                     // k n
    mov     x11, #0                                     // where this point starts
    mov     w3, #256
1:  add     x10, x10, x1
    lsr     x12, x10, #8
    sub     x13, x12, x11
    add     x14, x0, x11, lsl #1
    ldr     q0, [x14]
    sub     x14, x13, #5
    lsl     x14, x14, #4
    ldr     q1, [x9, x14]
    and     v0.16b, v0.16b, v1.16b
    saddlv  s0, v0.8h
    scvtf   s0, s0
    scvtf   s1, w13
    fdiv    s0, s0, s1
    ldr     s1, [x4], #4
    fmul    s0, s0, s1
    str     s0, [x5], #4
    mov     x11, x12
    subs    w3, w3, #1
    b.ne    1b
    b       first_pass

window_1:
    ldr     q1, [x0], #16
    sshll   v0.4s, v1.4h, #0
    sshll2  v1.4s, v1.8h, #0
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    WINDOWED
    subs    w3, w3, #1
    b.ne    window_1
    b       first_pass

.p2align 4
window_2:
    ldp     q0, q1, [x0], #32
    saddlp  v0.4s, v0.8h
    saddlp  v1.4s, v1.8h
    scvtf   v0.4s, v0.4s, #1                            // Halves the sum, exactly.
    scvtf   v1.4s, v1.4s, #1
    WINDOWED
    subs    w3, w3, #1
    b.ne    window_2
    b       first_pass

window_3:
    ld3     {v4.8h, v5.8h, v6.8h}, [x0], #48
    saddl   v0.4s, v4.4h, v5.4h
    saddl2  v1.4s, v4.8h, v5.8h
    saddw   v0.4s, v0.4s, v6.4h
    saddw2  v1.4s, v1.4s, v6.8h
    WINDOWED_BY 0
    subs    w3, w3, #1
    b.ne    window_3
    b       first_pass

window_4:
    ldp     q0, q4, [x0], #32
    ldp     q1, q5, [x0], #32
    saddlp  v0.4s, v0.8h
    saddlp  v4.4s, v4.8h
    saddlp  v1.4s, v1.8h
    saddlp  v5.4s, v5.8h
    addp    v0.4s, v0.4s, v4.4s
    addp    v1.4s, v1.4s, v5.4s
    scvtf   v0.4s, v0.4s, #2
    scvtf   v1.4s, v1.4s, #2
    WINDOWED
    subs    w3, w3, #1
    b.ne    window_4
    b       first_pass

window_6:
    ld3     {v4.8h, v5.8h, v6.8h}, [x0], #48
    ld3     {v16.8h, v17.8h, v18.8h}, [x0], #48
    saddl   v0.4s, v4.4h, v5.4h
    saddl2  v2.4s, v4.8h, v5.8h
    saddl   v1.4s, v16.4h, v17.4h
    saddl2  v3.4s, v16.8h, v17.8h
    saddw   v0.4s, v0.4s, v6.4h
    saddw2  v2.4s, v2.4s, v6.8h
    saddw   v1.4s, v1.4s, v18.4h
    saddw2  v3.4s, v3.4s, v18.8h
    addp    v0.4s, v0.4s, v2.4s
    addp    v1.4s, v1.4s, v3.4s
    WINDOWED_BY 1
    subs    w3, w3, #1
    b.ne    window_6

// Each lane is a sequence of its own here, so lanes 0 to 3 go through this pass first and then lanes 4 to 7.
first_pass:
    adrp    x9, thirds@PAGE
    ldr     q8, [x9, thirds@PAGEOFF]                    // 1/sqrt(2) in lane 2
    add     x5, sp, #TIME
    add     x7, sp, #FREQ
    mov     w3, #2
first_half:
    add     x6, sp, #PARTS
    mov     w4, #4
    // Four transforms of 8 real points, 4 apart.
2:  ldr     q0, [x5]
    ldr     q1, [x5, #128]
    ldr     q2, [x5, #256]
    ldr     q3, [x5, #384]
    ldr     q4, [x5, #512]
    ldr     q5, [x5, #640]
    ldr     q6, [x5, #768]
    ldr     q7, [x5, #896]
    add     x5, x5, #32
    fadd    v16.4s, v0.4s, v4.4s
    fsub    v17.4s, v0.4s, v4.4s
    fadd    v18.4s, v2.4s, v6.4s
    fsub    v19.4s, v2.4s, v6.4s
    fadd    v20.4s, v1.4s, v5.4s
    fsub    v21.4s, v1.4s, v5.4s
    fadd    v22.4s, v3.4s, v7.4s
    fsub    v23.4s, v3.4s, v7.4s
    fadd    v24.4s, v16.4s, v18.4s
    fsub    v2.4s, v16.4s, v18.4s                       // X6, re
    fadd    v26.4s, v20.4s, v22.4s
    fsub    v3.4s, v20.4s, v22.4s                       // X6, im
    fmul    v28.4s, v23.4s, v8.s[2]
    mov     v29.16b, v28.16b
    fmls    v28.4s, v21.4s, v8.s[2]
    fmla    v29.4s, v21.4s, v8.s[2]
    fadd    v0.4s, v24.4s, v26.4s                       // X0, real
    fsub    v1.4s, v24.4s, v26.4s                       // X4, real
    fsub    v4.4s, v17.4s, v28.4s                       // X7
    fadd    v5.4s, v19.4s, v29.4s
    fadd    v6.4s, v17.4s, v28.4s                       // X5
    fsub    v7.4s, v29.4s, v19.4s
    stp     q0, q1, [x6]
    stp     q4, q5, [x6, #32]
    stp     q2, q3, [x6, #64]
    stp     q6, q7, [x6, #96]
    add     x6, x6, #128
    subs    w4, w4, #1
    b.ne    2b

    // Join them into 32 points for each lane.
    add     x6, sp, #PARTS
    adrp    x8, _micro_inner@PAGE
    add     x8, x8, _micro_inner@PAGEOFF
    movi    v5.4s, #0
    ldr     q0, [x6]
    ldr     q1, [x6, #128]
    ldr     q2, [x6, #256]
    ldr     q3, [x6, #384]
    fadd    v16.4s, v0.4s, v2.4s
    fsub    v17.4s, v0.4s, v2.4s
    fadd    v18.4s, v1.4s, v3.4s
    fsub    v19.4s, v1.4s, v3.4s
    fneg    v20.4s, v19.4s
    fadd    v21.4s, v16.4s, v18.4s
    fsub    v22.4s, v16.4s, v18.4s
    PUT     q21, q5, 0, 0
    PUT     q17, q20, 1, 0
    PUT     q22, q5, 2, 0
    PUT     q17, q19, 3, 0
    JOIN    32, 1, 1
    JOIN    64, 2, 1
    JOIN    96, 3, 1
    ldr     q0, [x6, #16]
    ldr     q2, [x6, #144]
    ldr     q4, [x6, #272]
    ldr     q6, [x6, #400]
    ldp     q16, q17, [x8], #32
    movi    v1.4s, #0
    fmul    v3.4s, v2.4s, v16.s[1]
    fmul    v2.4s, v2.4s, v16.s[0]
    fmul    v5.4s, v4.4s, v16.s[3]
    fmul    v4.4s, v4.4s, v16.s[2]
    fmul    v7.4s, v6.4s, v17.s[1]
    fmul    v6.4s, v6.4s, v17.s[0]
    FOUR
    PUT     q16, q17, 0, 4
    PUT     q18, q19, 1, 4
    PUT     q20, q21, 2, 4
    PUT     q22, q23, 3, 4
    JOIN    96, 5, 0
    JOIN    64, 6, 0
    JOIN    32, 7, 0
    add     x5, sp, #(TIME + 16)
    add     x7, x7, #128
    subs    w3, w3, #1
    b.ne    first_half

    // Second pass: 8 points across the lanes, for four bins at a time. Only the lower half of the bins is needed.
    add     x7, sp, #FREQ
    adrp    x8, _micro_outer@PAGE
    add     x8, x8, _micro_outer@PAGEOFF
    dup     v19.4s, v8.s[2]
    mov     w3, #8
    mov     x9, #128
    mov     x10, #256
    mov     x11, #384
3:  ld4     {v0.4s, v1.4s, v2.4s, v3.4s}, [x7], #64
    ld4     {v8.4s, v9.4s, v10.4s, v11.4s}, [x7], #64
    ld4     {v4.4s, v5.4s, v6.4s, v7.4s}, [x7], #64
    ld4     {v12.4s, v13.4s, v14.4s, v15.4s}, [x7], #64
    TURN_NEXT v1, v9
    TURN_NEXT v2, v10
    TURN_NEXT v3, v11
    TURN_NEXT v4, v12
    TURN_NEXT v5, v13
    TURN_NEXT v6, v14
    TURN_NEXT v7, v15
    // The even four: e0 in v24, v25; e2 in v26, v27; e1 in v28, v29; e3 in v30, v31.
    fadd    v16.4s, v0.4s, v4.4s
    fadd    v17.4s, v8.4s, v12.4s
    fsub    v18.4s, v0.4s, v4.4s
    fsub    v20.4s, v8.4s, v12.4s
    fadd    v21.4s, v2.4s, v6.4s
    fadd    v22.4s, v10.4s, v14.4s
    fsub    v23.4s, v2.4s, v6.4s
    fsub    v0.4s, v10.4s, v14.4s
    fadd    v24.4s, v16.4s, v21.4s
    fadd    v25.4s, v17.4s, v22.4s
    fsub    v26.4s, v16.4s, v21.4s
    fsub    v27.4s, v17.4s, v22.4s
    fadd    v28.4s, v18.4s, v0.4s
    fsub    v29.4s, v20.4s, v23.4s
    fsub    v30.4s, v18.4s, v0.4s
    fadd    v31.4s, v20.4s, v23.4s
    // The odd four: o0 in v0, v8; o2 in v2, v10; o1 in v1, v9; o3 in v3, v11.
    fadd    v16.4s, v1.4s, v5.4s
    fadd    v17.4s, v9.4s, v13.4s
    fsub    v18.4s, v1.4s, v5.4s
    fsub    v20.4s, v9.4s, v13.4s
    fadd    v21.4s, v3.4s, v7.4s
    fadd    v22.4s, v11.4s, v15.4s
    fsub    v23.4s, v3.4s, v7.4s
    fsub    v4.4s, v11.4s, v15.4s
    fadd    v0.4s, v16.4s, v21.4s
    fadd    v8.4s, v17.4s, v22.4s
    fsub    v2.4s, v16.4s, v21.4s
    fsub    v10.4s, v17.4s, v22.4s
    fadd    v1.4s, v18.4s, v4.4s
    fsub    v9.4s, v20.4s, v23.4s
    fsub    v3.4s, v18.4s, v4.4s
    fadd    v11.4s, v20.4s, v23.4s
    // Turn o1 by an eighth and o3 by three eighths. Bin 3 subtracts its im.
    fmul    v5.4s, v9.4s, v19.4s
    mov     v6.16b, v5.16b
    fmla    v5.4s, v1.4s, v19.4s
    fmls    v6.4s, v1.4s, v19.4s
    fmul    v7.4s, v11.4s, v19.4s
    mov     v12.16b, v7.16b
    fmls    v7.4s, v3.4s, v19.4s
    fmla    v12.4s, v3.4s, v19.4s
    fadd    v16.4s, v24.4s, v0.4s
    fadd    v0.4s, v25.4s, v8.4s
    fadd    v17.4s, v28.4s, v5.4s
    fadd    v1.4s, v29.4s, v6.4s
    fadd    v18.4s, v26.4s, v10.4s
    fsub    v2.4s, v27.4s, v2.4s
    fadd    v20.4s, v30.4s, v7.4s
    fsub    v3.4s, v31.4s, v12.4s
    fmul    v0.4s, v0.4s, v0.4s
    fmul    v1.4s, v1.4s, v1.4s
    fmul    v2.4s, v2.4s, v2.4s
    fmul    v3.4s, v3.4s, v3.4s
    fmla    v0.4s, v16.4s, v16.4s
    fmla    v1.4s, v17.4s, v17.4s
    fmla    v2.4s, v18.4s, v18.4s
    fmla    v3.4s, v20.4s, v20.4s
    str     q1, [x2, x9]
    str     q2, [x2, x10]
    str     q3, [x2, x11]
    str     q0, [x2], #16
    subs    w3, w3, #1
    b.ne    3b

    add     sp, sp, #SIZE
    ldp     d10, d11, [sp, #16]
    ldp     d12, d13, [sp, #32]
    ldp     d14, d15, [sp, #48]
    ldp     d8, d9, [sp], #64
    ret
