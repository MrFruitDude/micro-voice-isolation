// A fixed, analysis-only 256-point transform. The first pass works on eight interleaved sequences of 32 real points at
// once. After the transpose each lane is a bin.

.include "x86_64/platform.inc"

READ_ONLY
.p2align 5
EIGHT eighth, 0x3f3504f3                                // 1 / sqrt(2)
EIGHT sign, 0x80000000
EIGHT half, 0x3f000000
EIGHT quarter, 0x3e800000
EIGHT third, 0x3eaaaaab
EIGHT sixth, 0x3e2aaaab
EIGHT ones, 0x00010001                                  // pairs of shorts
// Threes of shorts a, b, c from bytes 0 to 15 and 8 to 23 of each 12: a, b in one vector, c and 0 in the other.
ab_low:     .byte 0, 1, 2, 3, 6, 7, 8, 9, 12, 13, 14, 15, 128, 128, 128, 128
            .byte 0, 1, 2, 3, 6, 7, 8, 9, 12, 13, 14, 15, 128, 128, 128, 128
ab_high:    .byte 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 10, 11, 12, 13
            .byte 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 10, 11, 12, 13
c_low:      .byte 4, 5, 128, 128, 10, 11, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128
            .byte 4, 5, 128, 128, 10, 11, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128
c_high:     .byte 128, 128, 128, 128, 128, 128, 128, 128, 8, 9, 128, 128, 14, 15, 128, 128
            .byte 128, 128, 128, 128, 128, 128, 128, 128, 8, 9, 128, 128, 14, 15, 128, 128

.text

.equ TIME, 0                        // 32 vectors of windowed samples, then 4 transforms of 8 points in their place:
                                    // X0, X4, then X7, X6, X5 as re, im, each 4 vectors from the next
.equ FREQ, 1024                     // [4 rows][8 bins][re, im]
.equ TURNED, 3072                   // 8 vectors for the second pass
.equ SIZE, 3328

.macro SLOT_LOAD register, part, slot
    vmovaps \register, [rsp + TIME + 32 * (\part + 4 * \slot)]
.endm

.macro SLOT_STORE register, part, slot
    vmovaps [rsp + TIME + 32 * (\part + 4 * \slot)], \register
.endm

// Eight sums in ymm\s, times the share of the average, times the next eight points of the window. The product with the
// window comes first, as it did in the scored filters.
.macro WINDOWED s, share
    vcvtdq2ps \s, \s
.ifnb \share
    vmovaps ymm7, [rip + \share]
    vmulps  ymm7, ymm7, [rax]
    vmulps  \s, \s, ymm7
.else
    vmulps  \s, \s, [rax]
.endif
    vmovaps [rcx], \s
    add     rax, 32
    add     rcx, 32
.endm

// Eight sums of three shorts from \from on. Needs ones in ymm15 and the four shuffles in ymm11 to ymm14.
.macro SUM_THREES out, from
    vmovdqu xmm4, [\from]
    vinserti128 ymm4, ymm4, [\from + 24], 1
    vmovdqu xmm5, [\from + 8]
    vinserti128 ymm5, ymm5, [\from + 32], 1
    vpshufb \out, ymm4, ymm11
    vpshufb ymm6, ymm5, ymm12
    vpor    \out, \out, ymm6
    vpshufb ymm4, ymm4, ymm13
    vpshufb ymm5, ymm5, ymm14
    vpor    ymm4, ymm4, ymm5
    vpmaddwd \out, \out, ymm15
    vpmaddwd ymm4, ymm4, ymm15
    vpaddd  \out, \out, ymm4
.endm

.macro THREES_READY
    vmovdqa ymm11, [rip + ab_low]
    vmovdqa ymm12, [rip + ab_high]
    vmovdqa ymm13, [rip + c_low]
    vmovdqa ymm14, [rip + c_high]
.endm

// (re, im) turned by the cosine c and sine s: (re c + im s, im c - re s). Uses ymm8 to ymm10.
.macro TURN re, im, c, s
    vbroadcastss ymm8, [\c]
    vbroadcastss ymm9, [\s]
    vmulps  ymm10, \im, ymm9
    vmulps  \im, \im, ymm8
    vfnmadd231ps \im, \re, ymm9
    vfmadd213ps \re, ymm8, ymm10
.endm

// A 4-point transform of (ymm0, 1), (2, 3), (4, 5), (6, 7). Out: (4, 5), (6, 7), (8, 9), (0, 1).
.macro FOUR
    vaddps  ymm8, ymm0, ymm4
    vaddps  ymm9, ymm1, ymm5
    vsubps  ymm0, ymm0, ymm4
    vsubps  ymm1, ymm1, ymm5
    vaddps  ymm10, ymm2, ymm6
    vaddps  ymm11, ymm3, ymm7
    vsubps  ymm2, ymm2, ymm6
    vsubps  ymm3, ymm3, ymm7
    vaddps  ymm4, ymm8, ymm10
    vaddps  ymm5, ymm9, ymm11
    vsubps  ymm8, ymm8, ymm10
    vsubps  ymm9, ymm9, ymm11
    vaddps  ymm6, ymm0, ymm3
    vsubps  ymm7, ymm1, ymm2
    vsubps  ymm0, ymm0, ymm3
    vaddps  ymm1, ymm1, ymm2
.endm

.macro PUT re, im, m, i
    vmovaps [rsp + FREQ + \m * 512 + \i * 64], \re
    vmovaps [rsp + FREQ + \m * 512 + \i * 64 + 32], \im
.endm

// Bin i of all four rows, from the values in \slot of each part. The input is real, so X1, X2, X3 are X7, X6, X5 with
// the sign of im changed. For them everything here runs on the changed signs: the table has the other sine, rows 1 and
// 3 change places, and im gets its sign back at the end.
.macro JOIN slot, i, mirrored
    SLOT_LOAD ymm0, 0, \slot
    SLOT_LOAD ymm1, 0, (\slot + 1)
    SLOT_LOAD ymm2, 1, \slot
    SLOT_LOAD ymm3, 1, (\slot + 1)
    SLOT_LOAD ymm4, 2, \slot
    SLOT_LOAD ymm5, 2, (\slot + 1)
    SLOT_LOAD ymm6, 3, \slot
    SLOT_LOAD ymm7, 3, (\slot + 1)
    TURN    ymm2, ymm3, rax + 32 * (\i - 1), rax + 32 * (\i - 1) + 4
    TURN    ymm4, ymm5, rax + 32 * (\i - 1) + 8, rax + 32 * (\i - 1) + 12
    TURN    ymm6, ymm7, rax + 32 * (\i - 1) + 16, rax + 32 * (\i - 1) + 20
    FOUR
.if \mirrored
    vxorps  ymm5, ymm5, ymm15
    vxorps  ymm7, ymm7, ymm15
    vxorps  ymm9, ymm9, ymm15
    vxorps  ymm1, ymm1, ymm15
    PUT     ymm4, ymm5, 0, \i
    PUT     ymm0, ymm1, 1, \i
    PUT     ymm8, ymm9, 2, \i
    PUT     ymm6, ymm7, 3, \i
.else
    PUT     ymm4, ymm5, 0, \i
    PUT     ymm6, ymm7, 1, \i
    PUT     ymm8, ymm9, 2, \i
    PUT     ymm0, ymm1, 3, \i
.endif
.endm

// Second pass: point j, whose re is in memory and whose im is in \im, turned by its eight cosines and sines.
.macro TURN_NEXT re, im, j
    vmovups xmm8, [rax + 32 * (\j - 1)]
    vinsertf128 ymm8, ymm8, [rax + 32 * (\j - 1) + 224], 1
    vmovups xmm9, [rax + 32 * (\j - 1) + 16]
    vinsertf128 ymm9, ymm9, [rax + 32 * (\j - 1) + 240], 1
    vmovaps \re, [rsp + TURNED + 32 * \j]
    vmulps  ymm10, \im, ymm9
    vmulps  \im, \im, ymm8
    vfnmadd231ps \im, \re, ymm9
    vfmadd213ps \re, ymm8, ymm10
.endm

// void micro_power(const int16_t *samples, size_t n, float power[128])
// n is one block of 32 ms: 256, 512, 768, 1024, 1411 or 1536 samples.
// Samples stay in PCM units until the window. The transform sees the average of each 125 us, while the synthesis
// filter works on the original samples.
EXPORT micro_power
    ENTER   core_micro_power, SIZE
    ADDRESS rax, micro_window
    lea     rcx, [rsp + TIME]
    vmovdqa ymm15, [rip + ones]
    mov     r8d, 32
    cmp     rsi, 512
    je      window_2
    cmp     rsi, 256
    je      window_1
    cmp     rsi, 768
    je      window_3
    cmp     rsi, 1024
    je      window_4
    cmp     rsi, 1536
    je      window_6

    // A 44.1 kHz block does not hold a whole number of samples per 125 us. Point k averages samples
    // floor(k n / 256) up to floor((k + 1) n / 256), which are 5 or 6.
    xor     r9d, r9d                                    // k n
    xor     r10d, r10d                                  // where this point starts
    mov     r8d, 256
1:  add     r9, rsi
    mov     r11, r9
    shr     r11, 8
    movsx   ebx, word ptr [rdi + 2 * r10]
.irp n, 1, 2, 3, 4
    movsx   r12d, word ptr [rdi + 2 * r10 + 2 * \n]
    add     ebx, r12d
.endr
    mov     r13d, r11d
    sub     r13d, r10d
    cmp     r13d, 6
    jne     2f
    movsx   r12d, word ptr [rdi + 2 * r10 + 10]
    add     ebx, r12d
2:  vxorps  xmm0, xmm0, xmm0
    vcvtsi2ss xmm1, xmm0, ebx
    vcvtsi2ss xmm2, xmm0, r13d
    vdivss  xmm1, xmm1, xmm2
    vmulss  xmm1, xmm1, [rax]
    vmovss  [rcx], xmm1
    add     rax, 4
    add     rcx, 4
    mov     r10, r11
    dec     r8d
    jnz     1b
    jmp     first_pass

.p2align 4
window_1:
    vpmovsxwd ymm0, [rdi]
    add     rdi, 16
    WINDOWED ymm0
    dec     r8d
    jnz     window_1
    jmp     first_pass

.p2align 4
window_2:
    vpmaddwd ymm0, ymm15, [rdi]
    add     rdi, 32
    WINDOWED ymm0, half
    dec     r8d
    jnz     window_2
    jmp     first_pass

.p2align 4
window_4:
    vpmaddwd ymm0, ymm15, [rdi]
    vpmaddwd ymm1, ymm15, [rdi + 32]
    add     rdi, 64
    vphaddd ymm0, ymm0, ymm1
    vpermq  ymm0, ymm0, 0xd8
    WINDOWED ymm0, quarter
    dec     r8d
    jnz     window_4
    jmp     first_pass

window_3:
    THREES_READY
.p2align 4
1:  SUM_THREES ymm0, rdi
    add     rdi, 48
    WINDOWED ymm0, third
    dec     r8d
    jnz     1b
    jmp     first_pass

window_6:
    THREES_READY
.p2align 4
1:  SUM_THREES ymm0, rdi
    SUM_THREES ymm1, rdi + 48
    add     rdi, 96
    vphaddd ymm0, ymm0, ymm1
    vpermq  ymm0, ymm0, 0xd8
    WINDOWED ymm0, sixth
    dec     r8d
    jnz     1b

    // Four transforms of 8 real points, 4 apart.
first_pass:
    vmovaps ymm15, [rip + eighth]
.irp s, 0, 1, 2, 3
    SLOT_LOAD ymm0, \s, 0
    SLOT_LOAD ymm1, \s, 1
    SLOT_LOAD ymm2, \s, 2
    SLOT_LOAD ymm3, \s, 3
    SLOT_LOAD ymm4, \s, 4
    SLOT_LOAD ymm5, \s, 5
    SLOT_LOAD ymm6, \s, 6
    SLOT_LOAD ymm7, \s, 7
    vaddps  ymm8, ymm0, ymm4
    vsubps  ymm0, ymm0, ymm4
    vaddps  ymm9, ymm2, ymm6
    vsubps  ymm2, ymm2, ymm6
    vaddps  ymm10, ymm1, ymm5
    vsubps  ymm1, ymm1, ymm5
    vaddps  ymm11, ymm3, ymm7
    vsubps  ymm3, ymm3, ymm7
    vaddps  ymm12, ymm8, ymm9
    vsubps  ymm8, ymm8, ymm9                            // X6, re
    vaddps  ymm13, ymm10, ymm11
    vsubps  ymm10, ymm10, ymm11                         // X6, im
    vmulps  ymm3, ymm3, ymm15
    vmovaps ymm4, ymm3
    vfnmadd231ps ymm3, ymm1, ymm15
    vfmadd231ps ymm4, ymm1, ymm15
    vaddps  ymm5, ymm12, ymm13                          // X0, real
    vsubps  ymm6, ymm12, ymm13                          // X4, real
    vsubps  ymm7, ymm0, ymm3                            // X7
    vaddps  ymm9, ymm2, ymm4
    vaddps  ymm0, ymm0, ymm3                            // X5
    vsubps  ymm4, ymm4, ymm2
    SLOT_STORE ymm5, \s, 0
    SLOT_STORE ymm6, \s, 1
    SLOT_STORE ymm7, \s, 2
    SLOT_STORE ymm9, \s, 3
    SLOT_STORE ymm8, \s, 4
    SLOT_STORE ymm10, \s, 5
    SLOT_STORE ymm0, \s, 6
    SLOT_STORE ymm4, \s, 7
.endr

    // Join them into 32 points for each lane.
    ADDRESS rax, micro_inner
    vmovaps ymm15, [rip + sign]
    vxorps  ymm14, ymm14, ymm14
    SLOT_LOAD ymm0, 0, 0
    SLOT_LOAD ymm1, 1, 0
    SLOT_LOAD ymm2, 2, 0
    SLOT_LOAD ymm3, 3, 0
    vaddps  ymm4, ymm0, ymm2
    vsubps  ymm5, ymm0, ymm2
    vaddps  ymm6, ymm1, ymm3
    vsubps  ymm7, ymm1, ymm3
    vxorps  ymm8, ymm7, ymm15
    vaddps  ymm9, ymm4, ymm6
    vsubps  ymm10, ymm4, ymm6
    PUT     ymm9, ymm14, 0, 0
    PUT     ymm5, ymm8, 1, 0
    PUT     ymm10, ymm14, 2, 0
    PUT     ymm5, ymm7, 3, 0
    JOIN    2, 1, 1
    JOIN    4, 2, 1
    JOIN    6, 3, 1
    SLOT_LOAD ymm0, 0, 1
    SLOT_LOAD ymm2, 1, 1
    SLOT_LOAD ymm4, 2, 1
    SLOT_LOAD ymm6, 3, 1
    vxorps  ymm1, ymm1, ymm1
    vbroadcastss ymm8, [rax + 100]
    vbroadcastss ymm9, [rax + 96]
    vmulps  ymm3, ymm2, ymm8
    vmulps  ymm2, ymm2, ymm9
    vbroadcastss ymm8, [rax + 108]
    vbroadcastss ymm9, [rax + 104]
    vmulps  ymm5, ymm4, ymm8
    vmulps  ymm4, ymm4, ymm9
    vbroadcastss ymm8, [rax + 116]
    vbroadcastss ymm9, [rax + 112]
    vmulps  ymm7, ymm6, ymm8
    vmulps  ymm6, ymm6, ymm9
    FOUR
    PUT     ymm4, ymm5, 0, 4
    PUT     ymm6, ymm7, 1, 4
    PUT     ymm8, ymm9, 2, 4
    PUT     ymm0, ymm1, 3, 4
    JOIN    6, 5, 0
    JOIN    4, 6, 0
    JOIN    2, 7, 0

    // Second pass: 8 points across the lanes, for the eight bins of a row at once. Only the lower half of the bins is
    // needed.
    ADDRESS rax, micro_outer
    lea     rcx, [rsp + FREQ]
    mov     r8d, 4
.p2align 4
3:
.irp i, 0, 1, 2, 3, 4, 5, 6, 7
    vmovaps ymm\i, [rcx + 64 * \i]
.endr
    TRANSPOSE
.irp i, 0, 1, 2, 3, 4, 5, 6, 7
    vmovaps [rsp + TURNED + 32 * \i], ymm\i
.endr
.irp i, 0, 1, 2, 3, 4, 5, 6, 7
    vmovaps ymm\i, [rcx + 64 * \i + 32]
.endr
    TRANSPOSE
    // The im of the odd points waits in the row, which is not needed any more.
.irp i, 1, 3, 5, 7
    vmovaps [rcx + 64 * \i], ymm\i
.endr
    // The even four.
    vmovaps ymm1, ymm0
    vmovaps ymm3, ymm2
    vmovaps ymm5, ymm4
    vmovaps ymm7, ymm6
    vmovaps ymm0, [rsp + TURNED]
    TURN_NEXT ymm2, ymm3, 2
    TURN_NEXT ymm4, ymm5, 4
    TURN_NEXT ymm6, ymm7, 6
    FOUR
    vmovaps [rcx], ymm4                                 // e0
    vmovaps [rcx + 32], ymm5
    vmovaps [rcx + 128], ymm6                           // e1
    vmovaps [rcx + 160], ymm7
    vmovaps [rcx + 256], ymm8                           // e2
    vmovaps [rcx + 288], ymm9
    vmovaps [rcx + 384], ymm0                           // e3
    vmovaps [rcx + 416], ymm1
    // The odd four.
    vmovaps ymm1, [rcx + 64]
    vmovaps ymm3, [rcx + 192]
    vmovaps ymm5, [rcx + 320]
    vmovaps ymm7, [rcx + 448]
    TURN_NEXT ymm0, ymm1, 1
    TURN_NEXT ymm2, ymm3, 3
    TURN_NEXT ymm4, ymm5, 5
    TURN_NEXT ymm6, ymm7, 7
    FOUR
    // Turn o1 by an eighth and o3 by three eighths. Bin 3 subtracts its im.
    vmovaps ymm15, [rip + eighth]
    vmulps  ymm2, ymm7, ymm15
    vmovaps ymm3, ymm2
    vfmadd231ps ymm2, ymm6, ymm15
    vfnmadd231ps ymm3, ymm6, ymm15
    vmulps  ymm10, ymm1, ymm15
    vmovaps ymm11, ymm10
    vfnmadd231ps ymm10, ymm0, ymm15
    vfmadd231ps ymm11, ymm0, ymm15
    vaddps  ymm4, ymm4, [rcx]
    vaddps  ymm5, ymm5, [rcx + 32]
    vaddps  ymm2, ymm2, [rcx + 128]
    vaddps  ymm3, ymm3, [rcx + 160]
    vaddps  ymm9, ymm9, [rcx + 256]
    vmovaps ymm12, [rcx + 288]
    vsubps  ymm8, ymm12, ymm8
    vaddps  ymm10, ymm10, [rcx + 384]
    vmovaps ymm12, [rcx + 416]
    vsubps  ymm11, ymm12, ymm11
    vmulps  ymm5, ymm5, ymm5
    vmulps  ymm3, ymm3, ymm3
    vmulps  ymm8, ymm8, ymm8
    vmulps  ymm11, ymm11, ymm11
    vfmadd231ps ymm5, ymm4, ymm4
    vfmadd231ps ymm3, ymm2, ymm2
    vfmadd231ps ymm8, ymm9, ymm9
    vfmadd231ps ymm11, ymm10, ymm10
    vmovups [rdx], ymm5
    vmovups [rdx + 128], ymm3
    vmovups [rdx + 256], ymm8
    vmovups [rdx + 384], ymm11
    add     rdx, 32
    add     rcx, 512
    add     rax, 448
    dec     r8d
    jnz     3b
    vzeroupper
    LEAVE
