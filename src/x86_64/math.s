// Activations and the GRU step. Adapted from a Rust port of Nearfield (Apache-2.0, see NOTICE).
// Every rounding is the one the scored filters made: a fused multiply-add stands only where the Rust version had one.

.include "x86_64/platform.inc"

READ_ONLY
.p2align 5
EIGHT nine, 0x41100000                                  // Beyond 9 and -9 tanh is 1.
EIGHT minus_nine, 0xc1100000
EIGHT p0, 0x3267d661                                    // 1.3494714e-8: the numerator, from the highest power
EIGHT p1, 0x37ada246                                    // 2.0698772e-5
EIGHT p2, 0x3b6568bf                                    // 3.500506e-3
EIGHT p3, 0x3e090fe6                                    // 0.13384971
EIGHT p4, 0x3f7fffff                                    // 0.99999994
EIGHT q0, 0x3552334d                                    // 7.830575e-7: the denominator, whose last term is 1
EIGHT q1, 0x39acb423                                    // 3.294061e-4
EIGHT q2, 0x3cd421f6                                    // 0.0258951
EIGHT q3, 0x3eef3293                                    // 0.46718273
EIGHT one, 0x3f800000
EIGHT minus_one, 0xbf800000
EIGHT half, 0x3f000000
EIGHT state_scale, 0x46fffe00                           // 32767
EIGHT state_unscale, 0x38000100                         // 1 / 32767

.text

// tanh of eight numbers in place: a least-squares odd rational fit on [-9, 9]. Uses ymm13 to ymm15.
.macro TANH x
    vmaxps  \x, \x, [rip + minus_nine]
    vminps  \x, \x, [rip + nine]
    vmulps  ymm13, \x, \x
    vmovaps ymm14, [rip + p0]
    vmovaps ymm15, [rip + q0]
    vfmadd213ps ymm14, ymm13, [rip + p1]
    vfmadd213ps ymm15, ymm13, [rip + q1]
    vfmadd213ps ymm14, ymm13, [rip + p2]
    vfmadd213ps ymm15, ymm13, [rip + q2]
    vfmadd213ps ymm14, ymm13, [rip + p3]
    vfmadd213ps ymm15, ymm13, [rip + q3]
    vfmadd213ps ymm14, ymm13, [rip + p4]
    vfmadd213ps ymm15, ymm13, [rip + one]
    vmulps  \x, \x, ymm14
    vdivps  \x, \x, ymm15
    vmaxps  \x, \x, [rip + minus_one]
    vminps  \x, \x, [rip + one]
.endm

.macro SIGMOID x
    vmulps  \x, \x, [rip + half]
    TANH    \x
    vmulps  \x, \x, [rip + half]
    vaddps  \x, \x, [rip + half]
.endm

// void micro_tanh(float *x, size_t n): in place, n a multiple of 8.
EXPORT micro_tanh
1:  vmovups ymm0, [rdi]
    TANH    ymm0
    vmovups [rdi], ymm0
    add     rdi, 32
    sub     rsi, 8
    jnz     1b
    vzeroupper
    ret

// void micro_sigmoid(float *x, size_t n): in place, n a multiple of 8.
EXPORT micro_sigmoid
1:  vmovups ymm0, [rdi]
    SIGMOID ymm0
    vmovups [rdi], ymm0
    add     rdi, 32
    sub     rsi, 8
    jnz     1b
    vzeroupper
    ret

// rdi numbers from -1 to 1, rsi shorts they become, rdx how many, a multiple of 16.
.p2align 4
.globl core_quantize
.ifdef MACHO
.private_extern core_quantize
.endif
core_quantize:
    vmovaps ymm2, [rip + state_scale]
1:  vmulps  ymm0, ymm2, [rdi]
    vmulps  ymm1, ymm2, [rdi + 32]
    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vpackssdw ymm0, ymm0, ymm1
    vpermq  ymm0, ymm0, 0xd8                            // It packs each half by itself.
    vmovdqu [rsi], ymm0
    add     rdi, 64
    add     rsi, 32
    sub     rdx, 16
    jnz     1b
    ret

// rdi state (shorts), rsi wx, rdx rh, rcx width. The reset gate applies after the recurrent product. wx and rh hold a
// width of numbers each for update, reset and new.
.p2align 4
.globl core_gru
.ifdef MACHO
.private_extern core_gru
.endif
core_gru:
    lea     r8, [rcx * 4]
1:  vmovups ymm0, [rsi]
    vaddps  ymm0, ymm0, [rdx]
    vmovups ymm1, [rsi + r8]
    vaddps  ymm1, ymm1, [rdx + r8]
    SIGMOID ymm0                                        // how much of the old state stays
    SIGMOID ymm1
    vmulps  ymm2, ymm1, [rdx + 2 * r8]
    vaddps  ymm2, ymm2, [rsi + 2 * r8]
    TANH    ymm2
    vpmovsxwd ymm3, [rdi]
    vcvtdq2ps ymm3, ymm3
    vmulps  ymm3, ymm3, [rip + state_unscale]
    vmulps  ymm3, ymm3, ymm0
    vmovaps ymm4, [rip + one]
    vsubps  ymm4, ymm4, ymm0
    vmulps  ymm4, ymm4, ymm2
    vaddps  ymm3, ymm3, ymm4
    vmulps  ymm3, ymm3, [rip + state_scale]
    vcvtps2dq ymm3, ymm3
    vextracti128 xmm4, ymm3, 1
    vpackssdw xmm3, xmm3, xmm4
    vmovdqu [rdi], xmm3
    add     rdi, 16
    add     rsi, 32
    add     rdx, 32
    sub     rcx, 8
    jnz     1b
    ret
