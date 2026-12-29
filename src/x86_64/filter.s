// Turns the network's estimates into sound: one gate for the caller and a gain for each of 8 bands.
//
// C callers declare:
//     typedef struct { float audible, share, low, high, release, mask; } MicroSettings;
//     typedef void (*MicroEmit)(void *context, const int16_t *samples, size_t n);
// Functions that return int give 0, or a number that micro_error turns into words.

.include "x86_64/platform.inc"
.include "layout.inc"

READ_ONLY
.p2align 5
early:          .long 0, 0x3f800000, 0x40000000, 0x40400000         // 0 to 3 and 8 to 11
                .long 0x41000000, 0x41100000, 0x41200000, 0x41300000
late:           .long 0x40800000, 0x40a00000, 0x40c00000, 0x40e00000 // 4 to 7 and 12 to 15
                .long 0x41400000, 0x41500000, 0x41600000, 0x41700000
EIGHT sixteen, 0x41800000
EIGHT ones, 0x00010001                                              // pairs of shorts
EIGHT minus_ten, 0xc1200000
one:            .long 0x3f800000
three:          .long 0x40400000
highest:        .long 0x7f7fffff                                    // the largest finite number
scored:         .long 0x3f4ccccd, 0x3e4ccccd, 0x3df5c28f            // audible 0.80, share 0.20, low 0.12
                .long 0x3f0f5c29, 0x3f428f5c, 0x3f733333            // high 0.56, release 0.76, mask 0.95
scored_mask_32: .long 0x3f5c28f6                                    // 0.86
rates:          .long 8000, 16000, 24000, 32000, 44100, 48000
error_1:        .asciz "not a Micro weights file"
error_2:        .asciz "damaged Micro weights file"
error_3:        .asciz "out of memory"
error_4:        .asciz "unsupported sample rate"
error_5:        .asciz "unusable settings"
error_6:        .asciz "this processor is too old: Micro needs AVX2 and FMA"
error_other:    .asciz "unknown error"

.text

// ----------------------------------------------------------------------------------------------- the short filter

// The sums of samples \a and \b after rsi, times a tap, added to the outputs in ymm0 (0 to 3 and 8 to 11) and ymm1
// (4 to 7 and 12 to 15). Sums of two samples convert exactly.
.macro ADD_PAIR a, b, early_tap, late_tap
    vmovdqu ymm2, [rsi + 2 * \a]
    vmovdqu ymm3, [rsi + 2 * \b]
    vpunpcklwd ymm4, ymm2, ymm3
    vpunpckhwd ymm5, ymm2, ymm3
    vpmaddwd ymm4, ymm4, ymm11
    vpmaddwd ymm5, ymm5, ymm11
    vcvtdq2ps ymm4, ymm4
    vcvtdq2ps ymm5, ymm5
    vmulps  ymm4, ymm4, \early_tap
    vmulps  ymm5, ymm5, \late_tap
    vaddps  ymm0, ymm0, ymm4
    vaddps  ymm1, ymm1, ymm5
.endm

// Sixteen samples from rsi on, filtered with a short symmetric FIR into rdi. No multiply-add here is fused, because
// none was in the scored filters. Taps are for the early and the late outputs.
.macro CONVOLVE t0, t1, t2, t3, u0, u1, u2, u3
    vmovdqu ymm2, [rsi + 6]
    vpunpcklwd ymm0, ymm2, ymm2
    vpunpckhwd ymm1, ymm2, ymm2
    vpsrad  ymm0, ymm0, 16
    vpsrad  ymm1, ymm1, 16
    vcvtdq2ps ymm0, ymm0
    vcvtdq2ps ymm1, ymm1
    vmulps  ymm0, ymm0, \t0
    vmulps  ymm1, ymm1, \u0
    ADD_PAIR 2, 4, \t1, \u1
    ADD_PAIR 1, 5, \t2, \u2
    ADD_PAIR 0, 6, \t3, \u3
    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vpackssdw ymm0, ymm0, ymm1
    vmovdqu [rdi], ymm0
    add     rsi, 32
    add     rdi, 32
.endm

// Every 32 ms a block of input is complete and gives a decision. A sample leaves at the latest `delay` samples after it
// came in, under the newest decision there is at that moment. With 48 ms that decision has always heard 16 ms or more
// beyond the sample.

// r12 is the filter. Gives the listener every sample the newest decision is meant for, as soon as the 3 samples behind it
// are here. In: edi when that decision was made, counted from the start of the block, r13 the most samples to give, r14
// the listener, r15 its context. Out: rax samples given.
.equ CHANGE, 0                      // 4 floats
.equ CHANGES, 32                    // 4 x 8 floats
.equ GLIDING, 160                   // the taps of 16 samples
.equ OUTPUT, 416                    // one block of samples
.equ GIVE_SIZE, 416 + 2 * MAX_HOP + 64
.p2align 4
give:
    ENTER   give, GIVE_SIZE
    mov     r8d, [r12 + F_HOP]
    mov     ecx, r8d
    add     ecx, edi
    sub     ecx, [r12 + F_DELAY]                        // from here on the next decision comes in time
    mov     eax, [r12 + F_FILLED]
    sub     eax, SIDE
    cmp     ecx, eax
    cmovg   ecx, eax
    movsxd  rdx, dword ptr [r12 + F_GIVEN]
    xor     eax, eax
    sub     ecx, edx                                    // samples to go
    jle     9f
    add     [r12 + F_GIVEN], ecx
    mov     ebx, ecx
    mov     r9d, edx
    add     r9d, [r12 + F_DELAY]
    sub     r9d, edi                                    // samples since the decision
    mov     eax, r8d
    shr     eax, 1
    add     rdx, rax
    lea     rsi, [r12 + 2 * rdx + F_INPUT]
    lea     rdi, [rsp + OUTPUT]
    vmovdqa ymm11, [rip + ones]
    vmovups xmm0, [r12 + F_NEW]

    // Glide from the taps before to these in the first quarter of 32 ms. Up to 15 samples too many are written, over
    // which the next ones go.
    shr     r8d, 2
    mov     edx, r8d
    sub     edx, r9d
    jle     2f
    cmp     edx, ecx
    cmovg   edx, ecx
    sub     ecx, edx
    lea     r10, [rsi + 2 * rdx]
    lea     r11, [rdi + 2 * rdx]
    vsubps  xmm2, xmm0, [r12 + F_OLD]
    vxorps  xmm3, xmm3, xmm3
    vcvtsi2ss xmm3, xmm3, r8d
    vbroadcastss xmm3, xmm3
    vdivps  xmm2, xmm2, xmm3                            // the change per sample
    vmovaps [rsp + CHANGE], xmm2
.irp k, 0, 1, 2, 3
    vbroadcastss ymm4, [rsp + CHANGE + 4 * \k]
    vmovaps [rsp + CHANGES + 32 * \k], ymm4
.endr
    vxorps  xmm4, xmm4, xmm4
    vcvtsi2ss xmm4, xmm4, r9d
    vbroadcastss ymm4, xmm4
    vaddps  ymm12, ymm4, [rip + early]
    vaddps  ymm13, ymm4, [rip + late]
.p2align 4
1:
.irp k, 0, 1, 2, 3
    vbroadcastss ymm8, [r12 + F_OLD + 4 * \k]
    vmulps  ymm9, ymm12, [rsp + CHANGES + 32 * \k]
    vmulps  ymm10, ymm13, [rsp + CHANGES + 32 * \k]
    vaddps  ymm9, ymm8, ymm9
    vaddps  ymm10, ymm8, ymm10
    vmovaps [rsp + GLIDING + 64 * \k], ymm9
    vmovaps [rsp + GLIDING + 64 * \k + 32], ymm10
.endr
    vaddps  ymm12, ymm12, [rip + sixteen]
    vaddps  ymm13, ymm13, [rip + sixteen]
    CONVOLVE [rsp + GLIDING], [rsp + GLIDING + 64], [rsp + GLIDING + 128], [rsp + GLIDING + 192], [rsp + GLIDING + 32], [rsp + GLIDING + 96], [rsp + GLIDING + 160], [rsp + GLIDING + 224]
    sub     edx, 16
    ja      1b
    mov     rsi, r10
    mov     rdi, r11
    test    ecx, ecx
    jz      7f

2:  vmovups xmm0, [r12 + F_NEW]
    vxorps  xmm1, xmm1, xmm1
    vcmpeqps xmm1, xmm0, xmm1
    vmovmskps eax, xmm1
    cmp     eax, 15
    je      5f
    vbroadcastss ymm12, xmm0
    vbroadcastss ymm13, [r12 + F_NEW + 4]
    vbroadcastss ymm14, [r12 + F_NEW + 8]
    vbroadcastss ymm15, [r12 + F_NEW + 12]
.p2align 4
3:  CONVOLVE ymm12, ymm13, ymm14, ymm15, ymm12, ymm13, ymm14, ymm15
    sub     ecx, 16
    ja      3b
    jmp     7f

    // A closed gate is silence.
5:  vpxor   xmm0, xmm0, xmm0
6:  vmovdqu [rdi], ymm0
    add     rdi, 32
    sub     ecx, 16
    ja      6b

7:  cmp     rbx, r13
    cmova   rbx, r13
    xor     eax, eax
    test    rbx, rbx
    jz      9f
    lea     rsi, [rsp + OUTPUT]
    mov     rdi, r15
    mov     rdx, rbx
    CALL_LISTENER r14
    mov     rax, rbx
9:  vzeroupper
    LEAVE

// r12 is the filter. A block of input is complete: decide, and give what the decision is meant for.
// In: r13 the most samples to give, r14 the listener, r15 its context. Out: rax samples given.
.equ PREDICTION, 0                  // 16 floats
.equ POWER, 64                      // 128 floats
.p2align 4
decide:
    ENTER   decide, POWER + 512
    mov     ebx, [r12 + F_HOP]
    mov     rax, rbx
    shr     rax, 1
    lea     rdi, [r12 + 2 * rax + F_INPUT + 2 * SIDE]
    mov     rsi, rbx
    lea     rdx, [rsp + POWER]
    call    core_micro_power
    mov     rdi, [r12 + F_NETWORK]
    lea     rsi, [r12 + F_MEMORY]
    lea     rdx, [rsp + POWER]
    lea     rcx, [rsp + PREDICTION]
    call    core_micro_predict

    // The gate: a smooth step between `low` and `high`.
    vmovss  xmm0, [r12 + F_SETTINGS + SET_AUDIBLE]
    vmulss  xmm0, xmm0, [rsp + PREDICTION]
    vmovss  xmm1, [r12 + F_SETTINGS + SET_SHARE]
    vmulss  xmm1, xmm1, [rsp + PREDICTION + 4]
    vaddss  xmm0, xmm0, xmm1
    vmovss  xmm1, [r12 + F_HOLD]
    vmulss  xmm1, xmm1, [r12 + F_SETTINGS + SET_RELEASE]
    vmaxss  xmm0, xmm0, xmm1
    vmovss  [r12 + F_HOLD], xmm0
    vmovss  xmm2, [r12 + F_SETTINGS + SET_LOW]
    vsubss  xmm0, xmm0, xmm2
    vmovss  xmm1, [r12 + F_SETTINGS + SET_HIGH]
    vsubss  xmm1, xmm1, xmm2
    vdivss  xmm0, xmm0, xmm1
    vxorps  xmm1, xmm1, xmm1
    vmaxss  xmm0, xmm0, xmm1
    vmovss  xmm3, [rip + one]
    vminss  xmm0, xmm0, xmm3
    vaddss  xmm1, xmm0, xmm0
    vmovss  xmm2, [rip + three]
    vsubss  xmm2, xmm2, xmm1
    vmulss  xmm0, xmm0, xmm0
    vmulss  xmm0, xmm0, xmm2                            // the gain

    // Fit the gains with four taps. The sound keeps its bandwidth, also above the 8 kHz the network hears.
    vmovss  xmm4, [r12 + F_SETTINGS + SET_MASK]
    vsubss  xmm3, xmm3, xmm4
    vbroadcastss ymm0, xmm0
    vbroadcastss ymm3, xmm3
    vbroadcastss ymm4, xmm4
    vmovups ymm1, [rsp + PREDICTION + 32]
    vmulps  ymm2, ymm4, ymm1
    vmulps  ymm2, ymm2, ymm1
    vaddps  ymm2, ymm3, ymm2
    vmulps  ymm2, ymm0, ymm2
    vmovups [rsp + PREDICTION + 32], ymm2
    mov     rax, [r12 + F_BASIS]
    vxorps  xmm0, xmm0, xmm0                            // the taps
.irp band, 0, 1, 2, 3, 4, 5, 6, 7
    vbroadcastss xmm1, [rsp + PREDICTION + 32 + 4 * \band]
    vmulps  xmm1, xmm1, [rax + 16 * \band]
    vaddps  xmm0, xmm0, xmm1
.endr
    vmovups xmm1, [r12 + F_NEW]
    cmp     dword ptr [r12 + F_FIRST], 0
    je      1f
    vmovaps xmm1, xmm0                                  // The first taps have nothing to come from.
1:  vmovups [r12 + F_OLD], xmm1
    vmovups [r12 + F_NEW], xmm0
    mov     dword ptr [r12 + F_FIRST], 0
    mov     edi, ebx
    call    give
    mov     r13, rax

    // The last half block and the filter's reach are enough for every delay up to 48 ms.
    mov     eax, ebx
    shr     eax, 1
    add     eax, SIDE
    lea     rdi, [r12 + F_INPUT]
    lea     rsi, [rdi + 2 * rbx]
8:  vmovdqu ymm0, [rsi]
    vmovdqu [rdi], ymm0
    add     rsi, 32
    add     rdi, 32
    sub     eax, 16
    ja      8b
    sub     [r12 + F_GIVEN], ebx
    mov     dword ptr [r12 + F_FILLED], 0
    mov     rax, r13
    vzeroupper
    LEAVE

// ------------------------------------------------------------------------------------------------------- the API

// void micro_process(Micro *filter, const int16_t *samples, size_t n, MicroEmit emit, void *context)
// Takes any number of samples. `emit` gets the filtered ones, aligned with the input, as they become ready. It must
// not keep the pointer.
.equ LEFT, 0
EXPORT micro_process
    ENTER   core_micro_process, 32
    mov     r12, rdi
    mov     rbx, rsi
    mov     [rsp + LEFT], rdx
    mov     r14, rcx
    mov     r15, r8
    mov     r13, -1
1:  mov     rdx, [rsp + LEFT]
    test    rdx, rdx
    jz      2f
    mov     eax, [r12 + F_HOP]
    mov     ecx, [r12 + F_FILLED]
    mov     r8d, eax
    sub     r8d, ecx
    cmp     rdx, r8
    cmova   rdx, r8                                     // samples to take now
    sub     [rsp + LEFT], rdx
    shr     eax, 1
    add     eax, ecx
    add     [r12 + F_FILLED], edx
    lea     rdi, [r12 + 2 * rax + F_INPUT + 2 * SIDE]
    mov     rsi, rbx
    add     rdx, rdx
    add     rbx, rdx
    CALL_C  memcpy
    xor     edi, edi
    call    give
    mov     eax, [r12 + F_FILLED]
    cmp     eax, [r12 + F_HOP]
    jne     1b
    call    decide
    jmp     1b
2:  LEAVE

// void micro_finish(Micro *filter, MicroEmit emit, void *context)
// Gives back the remaining samples and forgets the call.
EXPORT micro_finish
    ENTER   core_micro_finish, 0
    mov     r12, rdi
    mov     r14, rsi
    mov     r15, rdx
    call    core_micro_pending
    mov     r13, rax
1:  test    r13, r13
    jz      2f
    mov     eax, [r12 + F_HOP]
    mov     ecx, [r12 + F_FILLED]
    mov     edx, eax
    sub     edx, ecx
    add     edx, edx
    mov     r8d, eax
    shr     eax, 1
    add     eax, ecx
    lea     rdi, [r12 + 2 * rax + F_INPUT + 2 * SIDE]
    mov     [r12 + F_FILLED], r8d
    xor     esi, esi
    CALL_C  memset
    xor     edi, edi
    call    give
    sub     r13, rax
    call    decide
    sub     r13, rax
    jmp     1b
2:  mov     rdi, r12
    call    core_micro_reset
    LEAVE

// size_t micro_pending(const Micro *filter): samples taken in but not yet given back.
EXPORT micro_pending
    mov     eax, [rdi + F_FILLED]
    sub     eax, [rdi + F_GIVEN]
    ret

// size_t micro_delay_samples(const Micro *filter)
// Delay to allow for when the host needs one output sample per input sample.
EXPORT micro_delay_samples
    mov     eax, [rdi + F_DELAY]
    ret

// int micro_set_delay(Micro *filter, int ms)
// From 1 to 48 ms, which is what a new filter has. Less delay costs a few beginnings of words. Also forgets the call.
EXPORT micro_set_delay
    ENTER   core_micro_set_delay, 0
    mov     ecx, esi
    dec     ecx
    mov     eax, 5
    cmp     ecx, LONGEST_DELAY
    jae     9f
    mov     eax, [rdi + F_RATE]
    imul    eax, esi
    xor     edx, edx
    mov     ecx, 1000
    div     ecx
    mov     [rdi + F_DELAY], eax
    call    core_micro_reset
    xor     eax, eax
9:  LEAVE

// void micro_reset(Micro *filter): forgets the call. Use it before another person takes the microphone.
EXPORT micro_reset
    ENTER   core_micro_reset, 0
    mov     rbx, rdi
    lea     rdi, [rbx + F_FILLED]
    xor     esi, esi
    mov     edx, F_SIZE - F_FILLED
    CALL_C  memset
    mov     dword ptr [rbx + F_FIRST], 1
    vmovaps ymm0, [rip + minus_ten]
    vmovss  [rbx + F_MEMORY + MEM_MAXIMUM], xmm0
    vmovups [rbx + F_MEMORY + MEM_PEAK], ymm0
    vzeroupper
    LEAVE

// void micro_settings(MicroSettings *settings, int width): the settings each network was scored with.
EXPORT micro_settings
    movups  xmm0, [rip + scored]
    movups  [rdi], xmm0
    mov     rax, [rip + scored + 16]
    mov     [rdi + 16], rax
    cmp     esi, 32
    jne     1f
    mov     eax, [rip + scored_mask_32]
    mov     [rdi + SET_MASK], eax
1:  ret

// int micro_new(Micro **out, const Network *network, uint32_t rate, const MicroSettings *settings)
// One filter per microphone. Filters can share a network, which must outlive them.
// Rates: 8, 16, 24, 32, 44.1 and 48 kHz. Settings must be finite, with `low` below `high`, and the last two from 0
// to 1. NULL takes the settings the network was scored with.
EXPORT micro_new
    ENTER   core_micro_new, 32
    mov     r12, rdi
    mov     r13, rsi
    mov     r14d, edx
    mov     rbx, rcx
    test    rbx, rbx
    jnz     1f
    mov     rbx, rsp
    mov     rdi, rbx
    mov     esi, [r13 + NET_WIDTH]
    call    core_micro_settings
    // Each comparison also fails for a number that is none.
1:  mov     eax, 5
.irp i, 0, 4, 8, 12
    mov     ecx, [rbx + \i]
    and     ecx, 0x7fffffff
    cmp     ecx, [rip + highest]
    ja      9f
.endr
    vmovss  xmm0, [rbx + SET_HIGH]
    vucomiss xmm0, [rbx + SET_LOW]
    jbe     9f
    vxorps  xmm1, xmm1, xmm1
    vmovss  xmm2, [rip + one]
.irp i, SET_RELEASE, SET_MASK
    vmovss  xmm0, [rbx + \i]
    vucomiss xmm0, xmm1
    jb      9f
    vucomiss xmm2, xmm0
    jb      9f
.endr
    mov     eax, 4
    ADDRESS rcx, rates
    xor     r15d, r15d
2:  cmp     r14d, [rcx + 4 * r15]
    je      3f
    inc     r15d
    cmp     r15d, 6
    jne     2b
    jmp     9f
3:  mov     edi, F_SIZE
    CALL_C  malloc
    mov     rdi, rax
    mov     eax, 3
    test    rdi, rdi
    jz      9f
    mov     [r12], rdi
    mov     [rdi + F_NETWORK], r13
    shl     r15, 7
    ADDRESS rax, micro_basis
    add     rax, r15
    mov     [rdi + F_BASIS], rax
    vmovups xmm0, [rbx]
    vmovups [rdi + F_SETTINGS], xmm0
    mov     rax, [rbx + 16]
    mov     [rdi + F_SETTINGS + 16], rax
    imul    eax, r14d, 32                               // 32 ms, rounded to the nearest sample
    add     eax, 500
    xor     edx, edx
    mov     ecx, 1000
    div     ecx
    mov     [rdi + F_HOP], eax
    mov     [rdi + F_RATE], r14d
    mov     esi, LONGEST_DELAY
    call    core_micro_set_delay
9:  LEAVE

// void micro_free(Micro *filter)
EXPORT micro_free
    ENTER   core_micro_free, 0
    CALL_C  free
    LEAVE

// const char *micro_error(int error)
EXPORT micro_error
.irp n, 1, 2, 3, 4, 5, 6
    ADDRESS rax, error_\n
    cmp     edi, \n
    je      1f
.endr
    ADDRESS rax, error_other
1:  ret
