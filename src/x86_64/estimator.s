// The network: 80 features, one dense layer, two GRUs and 16 outputs, once per 32 ms.
// The order of the packed layers matches `pack` in training/net.py.

.include "x86_64/platform.inc"
.include "layout.inc"

READ_ONLY
.p2align 5
EIGHT tiny, 0x3089705f                                  // 1e-9
EIGHT one, 0x3f800000                                   // Its bits are also log2(1) as an integer.
EIGHT mantissa, 0x32800000                              // 2^-26
EIGHT now, 0x3db851ec                                   // 0.09
EIGHT before, 0x38e8f5c3                                // 0.91 / 8192
EIGHT feature_scale, 0x45800000                         // 4096
EIGHT average_scale, 0x46000000                         // 8192
EIGHT half, 0x3f000000
EIGHT quarter, 0x3e800000
EIGHT eighth, 0x3e000000
EIGHT peak_fall, 0x3bc49ba6                             // 0.006
EIGHT most, 0x42fe0000                                  // 127
EIGHT magnitude, 0x7fffffff
EIGHT below_half, 0x3effffff                            // the largest number below 0.5
EIGHT ones, 0x00010001                                  // pairs of shorts
EIGHT highest, 0x7f7fffff                               // the largest finite number
EIGHT top_bits, 0x80808080                              // of every byte
maximum_fall:   .long 0x3b449ba6                        // 0.003
floor:          .long 0xc1200000                        // -10

.text

// ---------------------------------------------------------------------------------------------------- features

// The exponent gives the integer log2. Using the mantissa linearly avoids transcendental functions and exactly
// matches the feature used in training.
.macro LOG_ENERGY x
    vaddps  \x, \x, [rip + tiny]
    vpsubd  \x, \x, [rip + one]
    vcvtdq2ps \x, \x
    vmulps  \x, \x, [rip + mantissa]
    vaddps  \x, \x, [rip + one]
.endm

// The averages of 8 following fours at \from. Sums run from the first to the last.
.macro POOL_4 from
    vmovups xmm0, [\from]
    vinsertf128 ymm0, ymm0, [\from + 64], 1
    vmovups xmm1, [\from + 16]
    vinsertf128 ymm1, ymm1, [\from + 80], 1
    vmovups xmm2, [\from + 32]
    vinsertf128 ymm2, ymm2, [\from + 96], 1
    vmovups xmm3, [\from + 48]
    vinsertf128 ymm3, ymm3, [\from + 112], 1
    vunpcklps ymm4, ymm0, ymm1
    vunpckhps ymm5, ymm0, ymm1
    vunpcklps ymm6, ymm2, ymm3
    vunpckhps ymm7, ymm2, ymm3
    vunpcklpd ymm0, ymm4, ymm6
    vunpckhpd ymm1, ymm4, ymm6
    vunpcklpd ymm2, ymm5, ymm7
    vunpckhpd ymm3, ymm5, ymm7
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm0, ymm0, ymm2
    vaddps  ymm0, ymm0, ymm3
    vmulps  ymm0, ymm0, [rip + quarter]
.endm

// Eight numbers times \scale as shorts at \to. Loses \x and \t.
.macro STORE_SHORTS to, x, scale, t
    vmulps  \x, \x, [rip + \scale]
    vcvtps2dq \x, \x
    vextracti128 xmm15, \x, 1
    vpackssdw xmm15, \t, xmm15
    vmovdqu [\to], xmm15
.endm

// void micro_features(void *memory, const float power[128], int16_t features[80])
EXPORT micro_features
    ENTER   core_micro_features, 128                    // 32 bands
    // 16 bands of two bins, 8 of four and 8 of eight.
.irp i, 0, 1
    vmovups ymm0, [rsi + 64 * \i]
    vhaddps ymm0, ymm0, [rsi + 64 * \i + 32]
    vpermpd ymm0, ymm0, 0xd8
    vmulps  ymm0, ymm0, [rip + half]
    vmovaps [rsp + 32 * \i], ymm0
.endr
    POOL_4  rsi + 128
    vmovaps [rsp + 64], ymm0
.irp i, 0, 1, 2, 3, 4, 5, 6, 7
    vmovups ymm\i, [rsi + 256 + 32 * \i]
.endr
    TRANSPOSE
.irp i, 1, 2, 3, 4, 5, 6, 7
    vaddps  ymm0, ymm0, ymm\i
.endr
    vmulps  ymm0, ymm0, [rip + eighth]
    vmovaps [rsp + 96], ymm0

    // Features 0 to 31 are the bands, 32 to 63 the bands above their running average.
.irp i, 0, 1, 2, 3
    vmovaps ymm0, [rsp + 32 * \i]
    LOG_ENERGY ymm0
    vpmovsxwd ymm1, [rdi + MEM_AVERAGE + 16 * \i]
    vcvtdq2ps ymm1, ymm1
    vmulps  ymm1, ymm1, [rip + before]
    vmulps  ymm2, ymm0, [rip + now]
    vaddps  ymm1, ymm2, ymm1
    vsubps  ymm2, ymm0, ymm1
    STORE_SHORTS rdx + 16 * \i, ymm0, feature_scale, xmm0
    STORE_SHORTS rdi + MEM_AVERAGE + 16 * \i, ymm1, average_scale, xmm1
    STORE_SHORTS rdx + 64 + 16 * \i, ymm2, feature_scale, xmm2
.endr

    // Features 64 to 71 are 8 coarse bands below their own peaks, 72 to 79 the same below the highest peak.
    POOL_4  rsp
    LOG_ENERGY ymm0
    vextractf128 xmm1, ymm0, 1
    vmaxps  xmm1, xmm1, xmm0
    vmovhlps xmm2, xmm1, xmm1
    vmaxps  xmm1, xmm1, xmm2
    vmovshdup xmm2, xmm1
    vmaxss  xmm1, xmm1, xmm2
    vmovss  xmm2, [rdi + MEM_MAXIMUM]
    vsubss  xmm2, xmm2, [rip + maximum_fall]
    vmaxss  xmm2, xmm2, xmm1
    vmaxss  xmm2, xmm2, [rip + floor]
    vmovss  [rdi + MEM_MAXIMUM], xmm2
    vbroadcastss ymm2, xmm2
    vmovups ymm1, [rdi + MEM_PEAK]
    vsubps  ymm1, ymm1, [rip + peak_fall]
    vmaxps  ymm1, ymm1, ymm0
    vmovups [rdi + MEM_PEAK], ymm1
    vsubps  ymm1, ymm0, ymm1
    vsubps  ymm2, ymm0, ymm2
    STORE_SHORTS rdx + 128, ymm1, feature_scale, xmm1
    STORE_SHORTS rdx + 144, ymm2, feature_scale, xmm2
    vzeroupper
    LEAVE

// ---------------------------------------------------------------------------------------------- matrix products
//
// Weights lie in tiles of 16 outputs, each two vectors for a pair of inputs, or one if they are kept in 8 bits. Up to 6
// tiles are summed at the same time, because their 12 sums fit in the registers. They lie side by side, pair by pair,
// and the scales and offsets of their outputs follow them. So a step reads the whole network from front to back, once.
// Every sum fits 32 bits, and a test checks it, so its order does not matter and the results are exact.
//
//     rdi inputs (shorts), rsi weights, rdx number of inputs, a multiple of 16, rcx tiles, r8 outputs (floats)
//     On return rsi points behind this matrix. Keeps rdi. Uses rax, r9 and r10.

// The sum in ymm(4 + n) of one vector of weights, number \n of pair \p, times the pair in ymm0.
.macro MULTIPLY narrow, tiles, p, n, sum
.if \narrow
    vpmovsxbw ymm1, [rsi + 16 * (2 * \tiles * \p + \n)]
    vpmaddwd ymm1, ymm1, ymm0
.else
    vpmaddwd ymm1, ymm0, [rsi + 32 * (2 * \tiles * \p + \n)]
.endif
    vpaddd  ymm\sum, ymm\sum, ymm1
.endm

.macro OUTPUT tiles, n, sum
    vcvtdq2ps ymm\sum, ymm\sum
    vmovups ymm1, [rsi + 32 * \n]
    vfmadd213ps ymm\sum, ymm1, [rsi + 64 * \tiles + 32 * \n]
    vmovups [r8 + 32 * \n], ymm\sum
.endm

.macro KERNEL narrow, tiles, numbers:vararg
.irp n, \numbers
    KERNEL_CLEAR \n
.endr
    mov     r9, rdi
    mov     rax, rdx
.p2align 4
1:
.irp p, 0, 1, 2, 3
    vpbroadcastd ymm0, [r9 + 4 * \p]
.irp n, \numbers
    KERNEL_MULTIPLY \narrow, \tiles, \p, \n
.endr
.endr
    add     r9, 16
    add     rsi, 4 * 2 * \tiles * (32 - 16 * \narrow)
    sub     rax, 8
    jnz     1b
.irp n, \numbers
    KERNEL_OUTPUT \tiles, \n
.endr
    add     rsi, 128 * \tiles
    add     r8, 64 * \tiles
.endm

// The sum of vector n lies in register 4 + n.
.macro WITH_SUM operation, n, arguments:vararg
.if \n == 0
    \operation \arguments, \n, 4
.elseif \n == 1
    \operation \arguments, \n, 5
.elseif \n == 2
    \operation \arguments, \n, 6
.elseif \n == 3
    \operation \arguments, \n, 7
.elseif \n == 4
    \operation \arguments, \n, 8
.elseif \n == 5
    \operation \arguments, \n, 9
.elseif \n == 6
    \operation \arguments, \n, 10
.elseif \n == 7
    \operation \arguments, \n, 11
.elseif \n == 8
    \operation \arguments, \n, 12
.elseif \n == 9
    \operation \arguments, \n, 13
.elseif \n == 10
    \operation \arguments, \n, 14
.else
    \operation \arguments, \n, 15
.endif
.endm

.macro CLEAR unused, n, sum
    vpxor   xmm\sum, xmm\sum, xmm\sum
.endm

.macro KERNEL_CLEAR n
    WITH_SUM CLEAR, \n, 0
.endm

.macro KERNEL_MULTIPLY narrow, tiles, p, n
    WITH_SUM MULTIPLY, \n, \narrow, \tiles, \p
.endm

.macro KERNEL_OUTPUT tiles, n
    WITH_SUM OUTPUT, \n, \tiles
.endm

.macro LINEAR name, narrow
.p2align 4
\name:
    cmp     rcx, 6
    jb      2f
    KERNEL  \narrow, 6, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
    sub     rcx, 6
    jnz     \name
    ret
2:  cmp     rcx, 2
    jb      3f
    KERNEL  \narrow, 2, 0, 1, 2, 3
    sub     rcx, 2
    jnz     \name
    ret
3:  KERNEL  \narrow, 1, 0, 1
    ret
.endm

LINEAR linear_16, 0
LINEAR linear_8, 1

// The same as linear_8 for Intel's processors, where only one port can unpack 8-bit weights and is always busy. Here
// they stay packed. Other makers' processors keep linear_8, whose speed was measured on AMD.
// The 32 bytes of a tile and a pair of inputs hold a + 128 in the even bytes, where a belongs to outputs 0 to 7, and h
// in the odd bytes, for outputs 8 to 15. Read as shorts they are 256 h + a + 128, and shifted right by 8 they are h.
// With A the sum of the first and H the sum of the second, the outputs are H and A - 256 H - 128 (the sum of the
// inputs). Whatever overflows on the way cancels out, so this is exact too.

// \operation for each tile, with its number and the registers of its two sums.
.macro EACH_TILE tiles, operation, arguments:vararg
    \operation 0, 4, 5, \arguments
.if \tiles > 1
    \operation 1, 6, 7, \arguments
.endif
.if \tiles > 2
    \operation 2, 8, 9, \arguments
    \operation 3, 10, 11, \arguments
    \operation 4, 12, 13, \arguments
    \operation 5, 14, 15, \arguments
.endif
.endm

.macro CLEAR_PACKED t, a, h, tiles
    vpxor   xmm\a, xmm\a, xmm\a
    vpxor   xmm\h, xmm\h, xmm\h
.endm

.macro MULTIPLY_PACKED t, a, h, tiles, p
    vmovdqu ymm1, [rsi + 32 * (\tiles * \p + \t)]
    vpsraw  ymm2, ymm1, 8
    vpmaddwd ymm1, ymm1, ymm0
    vpmaddwd ymm2, ymm2, ymm0
    vpaddd  ymm\a, ymm\a, ymm1
    vpaddd  ymm\h, ymm\h, ymm2
.endm

.macro OUTPUT_PACKED t, a, h, tiles
    vpslld  ymm1, ymm\h, 8
    vpsubd  ymm\a, ymm\a, ymm1
    vpsubd  ymm\a, ymm\a, ymm3
    OUTPUT  \tiles, (2 * \t), \a
    OUTPUT  \tiles, (2 * \t + 1), \h
.endm

// How far ahead of the sums weights are fetched, in bytes. The network in 8 bits is micro-128, which is larger than the
// nearer caches. The processor fetches ahead by itself too, but not far enough. The smaller networks gain nothing.
.equ AHEAD, 6144

// The lines that begin within the weights of pair \p.
.macro FETCH tiles, p
.set line, (32 * \tiles * \p + 63) / 64 * 64
.rept 3
.if line < 32 * \tiles * (\p + 1)
    prefetcht0 [rsi + AHEAD + line]
.endif
.set line, line + 64
.endr
.endm

.macro KERNEL_PACKED tiles
    EACH_TILE \tiles, CLEAR_PACKED, \tiles
    mov     r9, rdi
    mov     rax, rdx
.p2align 4
1:
.irp p, 0, 1, 2, 3
    FETCH   \tiles, \p
    vpbroadcastd ymm0, [r9 + 4 * \p]
    EACH_TILE \tiles, MULTIPLY_PACKED, \tiles, \p
.endr
    add     r9, 16
    add     rsi, 128 * \tiles
    sub     rax, 8
    jnz     1b
    EACH_TILE \tiles, OUTPUT_PACKED, \tiles
    add     rsi, 128 * \tiles
    add     r8, 64 * \tiles
.endm

.p2align 4
linear_packed:
    vmovdqa ymm2, [rip + ones]                          // 128 times the sum of the inputs, for every group
    vpxor   xmm3, xmm3, xmm3
    xor     eax, eax
1:  vpmaddwd ymm1, ymm2, [rdi + 2 * rax]
    vpaddd  ymm3, ymm3, ymm1
    add     rax, 16
    cmp     rax, rdx
    jb      1b
    vextracti128 xmm1, ymm3, 1
    vpaddd  xmm3, xmm3, xmm1
    vpshufd xmm1, xmm3, 0x4e
    vpaddd  xmm3, xmm3, xmm1
    vpshufd xmm1, xmm3, 0xb1
    vpaddd  xmm3, xmm3, xmm1
    vpslld  xmm3, xmm3, 7
    vpbroadcastd ymm3, xmm3
2:  cmp     rcx, 6
    jb      3f
    KERNEL_PACKED 6
    sub     rcx, 6
    jnz     2b
    ret
3:  cmp     rcx, 2
    jb      4f
    KERNEL_PACKED 2
    sub     rcx, 2
    jnz     2b
    ret
4:  KERNEL_PACKED 1
    ret

// ------------------------------------------------------------------------------------------------------ one step

.equ WX, 0                          // 384 floats
.equ RH, 1536                       // 384 floats
.equ HIDDEN, 3072                   // 128 shorts
.equ FEATURES, 3328                 // 80 shorts
.equ OUT, 3488
.equ STEP_SIZE, 3520

// void micro_predict(const Network *network, void *memory, const float power[128], float out[16])
// r12 width, r13 the state, r14 weights still to come, r15 the matrix product, rbx a layer's input.
EXPORT micro_predict
    ENTER   core_micro_predict, STEP_SIZE
    mov     [rsp + OUT], rcx
    mov     r12d, [rdi + NET_WIDTH]
    lea     r14, [rdi + NET_WEIGHTS]
    lea     r13, [rsi + MEM_STATE]
    ADDRESS r15, linear_16
    cmp     r12d, 128
    jne     1f
    ADDRESS r15, linear_8
    ADDRESS rax, linear_packed
    cmp     dword ptr [rdi + NET_PACKED], 0
    cmovne  r15, rax
1:

    mov     rdi, rsi
    mov     rsi, rdx
    lea     rdx, [rsp + FEATURES]
    call    core_micro_features
    lea     rdi, [rsp + FEATURES]
    mov     rsi, r14
    mov     edx, 80
    mov     rcx, r12
    shr     rcx, 4
    lea     r8, [rsp + WX]
    call    r15
    mov     r14, rsi
    lea     rdi, [rsp + WX]
    mov     rsi, r12
    call    core_micro_tanh
    lea     rdi, [rsp + WX]
    lea     rsi, [rsp + HIDDEN]
    mov     rdx, r12
    call    core_quantize

    // Two GRUs. The input of the second is the state of the first.
    lea     rbx, [rsp + HIDDEN]
    lea     r13, [r13 + 2 * r12]
.rept 2
    mov     rdi, rbx
    mov     rsi, r14
    mov     rdx, r12
    lea     rcx, [r12 + 2 * r12]
    shr     rcx, 4
    lea     r8, [rsp + WX]
    call    r15
    mov     rdi, r13
    lea     rcx, [r12 + 2 * r12]
    shr     rcx, 4
    lea     r8, [rsp + RH]
    call    r15
    mov     r14, rsi
    mov     rdi, r13
    lea     rsi, [rsp + WX]
    lea     rdx, [rsp + RH]
    mov     rcx, r12
    call    core_gru
    mov     rbx, r13
    lea     r13, [r13 + 2 * r12]
.endr

    // The last layer still sees the embedding of the step before.
    lea     rax, [r12 + 2 * r12]
    sub     r13, rax
    sub     r13, rax
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [r12 + 2 * r12]
    mov     ecx, 1
    mov     r8, [rsp + OUT]
    call    r15
    mov     rdi, [rsp + OUT]
    mov     esi, 16
    call    core_micro_sigmoid
    lea     rsi, [rsp + HIDDEN]
1:  vmovdqu ymm0, [rsi]
    vmovdqu [r13], ymm0
    add     rsi, 32
    add     r13, 32
    sub     r12, 16
    jnz     1b
    vzeroupper
    LEAVE

// ------------------------------------------------------------------------------------------------- reading a file

// Files hold 16-bit weights in tiles of [pairs of inputs][2 halves of 8 outputs][output][2 inputs], for each layer
// followed by a scale and an offset for every output.

// One tile, weights kept as they are.
// rdi file, moves on; rsi where the tile goes; rdx inputs; rcx bytes from one pair to the next.
// Returns the change of each output's scale in ymm4 and ymm5.
.p2align 4
tile_16:
    vmovaps ymm4, [rip + one]
    vmovaps ymm5, ymm4
1:  vmovdqu ymm0, [rdi]
    vmovdqu ymm1, [rdi + 32]
    vmovdqu [rsi], ymm0
    vmovdqu [rsi + 32], ymm1
    add     rdi, 64
    add     rsi, rcx
    sub     rdx, 2
    jnz     1b
    ret

// One short of each pair in \x, which lies in the upper half, times 127 / the largest of its
// output, to the nearest and ties away from zero.
.macro COARSEN x, largest
    vpsrad  \x, \x, 16
    vcvtdq2ps \x, \x
    vmulps  \x, \x, [rip + most]
    vdivps  \x, \x, \largest
    vandnps ymm6, ymm7, \x                              // its sign
    vorps   ymm6, ymm6, [rip + below_half]
    vaddps  \x, \x, ymm6
    vcvttps2dq \x, \x
.endm

// Eight pairs at \from become eight pairs of bytes in \to.
.macro COARSE_HALF from, to, largest
    vmovdqu ymm0, [\from]
    vpslld  ymm1, ymm0, 16
    COARSEN ymm1, \largest
    COARSEN ymm0, \largest
    vpslld  ymm0, ymm0, 16
    vpblendw ymm0, ymm1, ymm0, 0xaa
    vextracti128 xmm1, ymm0, 1
    vpacksswb \to, xmm0, xmm1
.endm

// One tile in 8 bits: half the memory to read on every step, for a network that was trained with weights this coarse.
.p2align 4
tile_8:
    vmovdqa ymm2, [rip + ones]
    vmovdqa ymm3, ymm2
    mov     r9, rdi
    mov     r10, rdx
1:  vpabsw  ymm0, [r9]
    vpabsw  ymm1, [r9 + 32]
    vpmaxuw ymm2, ymm2, ymm0
    vpmaxuw ymm3, ymm3, ymm1
    add     r9, 64
    sub     r10, 2
    jnz     1b
    // The larger of each pair, as a number.
    vpsrld  ymm0, ymm2, 16
    vpsrld  ymm1, ymm3, 16
    vpmaxuw ymm2, ymm2, ymm0
    vpmaxuw ymm3, ymm3, ymm1
    vpslld  ymm2, ymm2, 16
    vpslld  ymm3, ymm3, 16
    vpsrld  ymm2, ymm2, 16
    vpsrld  ymm3, ymm3, 16
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vmovaps ymm7, [rip + magnitude]
2:  COARSE_HALF rdi, xmm9, ymm2
    COARSE_HALF rdi + 32, xmm10, ymm3
    cmp     dword ptr [rbx + NET_PACKED], 0
    je      3f
    vpxor   xmm9, xmm9, [rip + top_bits]                // The same as adding 128. See linear_packed.
    vpunpcklbw xmm0, xmm9, xmm10
    vpunpckhbw xmm10, xmm9, xmm10
    vmovdqa xmm9, xmm0
3:  vmovdqu [rsi], xmm9
    vmovdqu [rsi + 16], xmm10
    add     rdi, 64
    add     rsi, rcx
    sub     rdx, 2
    jnz     2b
    vdivps  ymm4, ymm2, [rip + most]
    vdivps  ymm5, ymm3, [rip + most]
    ret

// Adds to ymm8 which of the numbers in \x are not finite. One of them would make every sample full scale.
.macro CHECK_FINITE x
    vandps  ymm6, \x, [rip + magnitude]
    vpcmpgtd ymm6, ymm6, [rip + highest]
    vpor    ymm8, ymm8, ymm6
.endm

.equ SCALES, 8                      // where the next scales are in the file
.equ OFFSETS, 16
.equ STEP, 32                       // bytes from one pair of inputs to the next
.equ ADDRESS_OUT, 40
.equ LAYERS, 48
.equ LOAD_SIZE, 64

// One matrix of r14 inputs and r15 tiles, from r12 in the file to r13, with its scales and offsets.
// Inside micro_network_load, with its frame 8 bytes further away.
.p2align 4
matrix:
    mov     rax, r14
    imul    rax, r15
    shl     rax, 5
    add     rax, r12
    mov     [rsp + 8 + SCALES], rax
    mov     rdx, r15
    shl     rdx, 6
    add     rax, rdx
    mov     [rsp + 8 + OFFSETS], rax
1:  mov     r11d, 6                                     // tiles side by side
    cmp     r15, 6
    jae     2f
    mov     r11d, 2
    cmp     r15, 2
    jae     2f
    mov     r11d, 1
2:  mov     rcx, r11
    shl     rcx, 6
    cmp     dword ptr [rbx + NET_WIDTH], 128
    jne     3f
    shr     rcx, 1
3:  mov     [rsp + 8 + STEP], rcx
    xor     r8d, r8d                                    // this tile
4:  mov     rcx, [rsp + 8 + STEP]
    mov     rdi, r12
    mov     rdx, r14
    mov     rsi, r8
    cmp     dword ptr [rbx + NET_WIDTH], 128
    je      5f
    shl     rsi, 6
    add     rsi, r13
    call    tile_16
    jmp     6f
5:  shl     rsi, 5
    add     rsi, r13
    call    tile_8
6:  mov     r12, rdi
    // The scales of the group lie behind its weights, and its offsets behind those.
    mov     rax, [rsp + 8 + STEP]
    imul    rax, r14
    shr     rax, 1
    add     rax, r13
    mov     rdx, r8
    shl     rdx, 6
    add     rax, rdx
    mov     r9, [rsp + 8 + SCALES]
    vmovups ymm0, [r9]
    vmovups ymm1, [r9 + 32]
    add     qword ptr [rsp + 8 + SCALES], 64
    CHECK_FINITE ymm0
    CHECK_FINITE ymm1
    vmulps  ymm0, ymm0, ymm4
    vmulps  ymm1, ymm1, ymm5
    vmovups [rax], ymm0
    vmovups [rax + 32], ymm1
    mov     rdx, r11
    shl     rdx, 6
    add     rax, rdx
    mov     r9, [rsp + 8 + OFFSETS]
    vmovups ymm0, [r9]
    vmovups ymm1, [r9 + 32]
    add     qword ptr [rsp + 8 + OFFSETS], 64
    CHECK_FINITE ymm0
    CHECK_FINITE ymm1
    vmovups [rax], ymm0
    vmovups [rax + 32], ymm1
    inc     r8
    cmp     r8, r11
    jne     4b
    lea     r13, [rax + 64]
    sub     r15, r11
    jnz     1b
    mov     r12, [rsp + 8 + OFFSETS]
    ret

// Is this processor new enough? Sets the flag z if not. Everything else here needs AVX2 and FMA, and any call needs a
// network first.
.p2align 4
modern:
    push    rbx
    mov     eax, 1
    xor     ecx, ecx
    cpuid
    and     ecx, (1 << 12) | (1 << 27) | (1 << 28)      // FMA, XGETBV in use, AVX
    cmp     ecx, (1 << 12) | (1 << 27) | (1 << 28)
    jne     1f
    xor     ecx, ecx
    xgetbv
    and     eax, 6                                      // The system keeps the long registers.
    cmp     eax, 6
    jne     1f
    xor     eax, eax
    cpuid
    cmp     eax, 7
    jb      1f
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    test    ebx, 1 << 5                                 // AVX2
    pop     rbx
    ret
1:  xor     eax, eax
    pop     rbx
    ret

// int micro_network_load(Network **out, const void *bytes, size_t size)
// Reads a packed .nfw file. Its size says which network it is. Returns 0, or a number for micro_error.
EXPORT micro_network_load
    ENTER   core_micro_network_load, LOAD_SIZE
    mov     [rsp + ADDRESS_OUT], rdi
    mov     r12, rsi
    mov     r15, rdx
    call    modern
    mov     eax, 6
    jz      10f
    // A file has 24 width^2 + 360 width + 128 bytes.
    mov     r14d, 32
1:  imul    eax, r14d, 24
    add     eax, 360
    imul    eax, r14d
    add     eax, 128
    cmp     r15, rax
    je      2f
    add     r14d, r14d
    cmp     r14d, 128
    jbe     1b
    mov     eax, 1
    jmp     9f
2:  lea     rdi, [r15 + NET_WEIGHTS + 64]               // 8-bit weights need less.
    CALL_C  malloc
    test    rax, rax
    jnz     3f
    mov     eax, 3
    jmp     9f
3:  lea     rbx, [rax + 63]
    and     rbx, -64
    mov     [rbx + NET_BLOCK], rax
    mov     [rbx + NET_WIDTH], r14d
    mov     r13, rbx                                    // cpuid writes to rbx.
    xor     eax, eax
    cpuid
    xor     eax, eax
    cmp     ebx, 0x756e6547                             // "Genu", of "GenuineIntel"
    sete    al
    mov     rbx, r13
    mov     [rbx + NET_PACKED], eax
    lea     r13, [rbx + NET_WEIGHTS]
    vpxor   xmm8, xmm8, xmm8
    mov     r15, r14
    shr     r15, 4
    mov     r14d, 80
    call    matrix
    mov     qword ptr [rsp + LAYERS], 4                 // input and state of two GRUs
4:  mov     r14d, [rbx + NET_WIDTH]
    lea     r15, [r14 + 2 * r14]
    shr     r15, 4
    call    matrix
    dec     qword ptr [rsp + LAYERS]
    jnz     4b
    mov     r14d, [rbx + NET_WIDTH]
    lea     r14, [r14 + 2 * r14]
    mov     r15d, 1
    call    matrix
    vptest  ymm8, ymm8
    jz      5f
    mov     rdi, [rbx + NET_BLOCK]
    CALL_C  free
    mov     eax, 2
    jmp     9f
5:  mov     rax, [rsp + ADDRESS_OUT]
    mov     [rax], rbx
    xor     eax, eax
9:  vzeroupper
10: LEAVE

// int micro_network_width(const Network *network): units per layer, 32, 64 or 128.
EXPORT micro_network_width
    mov     eax, [rdi + NET_WIDTH]
    ret

// void micro_network_free(Network *network)
EXPORT micro_network_free
    ENTER   core_micro_network_free, 0
    test    rdi, rdi
    jz      1f
    mov     rdi, [rdi + NET_BLOCK]
    CALL_C  free
1:  LEAVE
