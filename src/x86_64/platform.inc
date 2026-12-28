// The files here use Intel's order (destination first) and the calling convention of Linux and macOS inside: arguments
// in rdi, rsi, rdx, rcx, r8, and rbx, rbp and r12 to r15 kept. On Windows a C caller comes in through a small door that
// EXPORT makes, and CALL_C and CALL_LISTENER translate on the way out.

.include "platform.inc"
.intel_syntax noprefix

// `name` for C callers and `core_name` for the files here.
.macro EXPORT name
    .p2align 4
.ifdef COFF
    .globl  \name
    .seh_proc \name
\name:
    push    rdi
    .seh_pushreg rdi
    push    rsi
    .seh_pushreg rsi
    sub     rsp, 168
    .seh_stackalloc 168
.irp n, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    movaps  [rsp + 16 * (\n - 6)], xmm\n
    .seh_savexmm xmm\n, 16 * (\n - 6)
.endr
    .seh_endprologue
    mov     rdi, rcx
    mov     rsi, rdx
    mov     rdx, r8
    mov     rcx, r9
    mov     r8, [rsp + 168 + 16 + 40]                   // a fifth argument, if there is one
    call    core_\name
.irp n, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    movaps  xmm\n, [rsp + 16 * (\n - 6)]
.endr
    add     rsp, 168
    pop     rsi
    pop     rdi
    ret
    .seh_endproc
    .p2align 4
.endif
.ifdef MACHO
    .globl  _\name
_\name:
    .private_extern core_\name
.endif
.ifdef ELF
    .globl  \name
    .type   \name, @function
\name:
    .hidden core_\name
.endif
    .globl  core_\name
core_\name:
.endm

// A frame of `size` bytes, aligned to 32. Below 4096 bytes, so no page of the stack is ever skipped.
.macro ENTER name, size
.ifdef COFF
    .seh_proc \name
.endif
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbp, rsp
.ifdef COFF
.irp r, rbp, rbx, r12, r13, r14, r15
    .seh_pushreg \r
.endr
    .seh_setframe rbp, 0
    .seh_endprologue
.endif
    sub     rsp, \size
    and     rsp, -32
.endm

.macro LEAVE
    mov     rsp, rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret
.ifdef COFF
    .seh_endproc
.endif
.endm

// Calls with up to four arguments. The stack must be aligned, as it is after ENTER.
.macro TO_WINDOWS
.ifdef COFF
    mov     r9, rcx
    mov     r8, rdx
    mov     rdx, rsi
    mov     rcx, rdi
    sub     rsp, 32
.endif
.endm

.macro CALL_C name
    vzeroupper
    TO_WINDOWS
.ifdef MACHO
    call    _\name
.endif
.ifdef ELF
    call    \name@PLT
.endif
.ifdef COFF
    call    \name
    add     rsp, 32
.endif
.endm

.macro CALL_LISTENER pointer
    vzeroupper
    TO_WINDOWS
    call    \pointer
.ifdef COFF
    add     rsp, 32
.endif
.endm

.macro ADDRESS register, name
    lea     \register, [rip + \name]
.endm

// Eight times the same 32-bit pattern.
.macro EIGHT name, bits
\name:
    .long   \bits, \bits, \bits, \bits, \bits, \bits, \bits, \bits
.endm

// Rows ymm0 to ymm7 become columns, in place. Uses ymm8 to ymm15.
.macro TRANSPOSE
    vunpcklps ymm8, ymm0, ymm1
    vunpckhps ymm9, ymm0, ymm1
    vunpcklps ymm10, ymm2, ymm3
    vunpckhps ymm11, ymm2, ymm3
    vunpcklps ymm12, ymm4, ymm5
    vunpckhps ymm13, ymm4, ymm5
    vunpcklps ymm14, ymm6, ymm7
    vunpckhps ymm15, ymm6, ymm7
    vunpcklpd ymm0, ymm8, ymm10
    vunpckhpd ymm1, ymm8, ymm10
    vunpcklpd ymm2, ymm9, ymm11
    vunpckhpd ymm3, ymm9, ymm11
    vunpcklpd ymm4, ymm12, ymm14
    vunpckhpd ymm5, ymm12, ymm14
    vunpcklpd ymm6, ymm13, ymm15
    vunpckhpd ymm7, ymm13, ymm15
    vperm2f128 ymm8, ymm0, ymm4, 0x20
    vperm2f128 ymm9, ymm1, ymm5, 0x20
    vperm2f128 ymm10, ymm2, ymm6, 0x20
    vperm2f128 ymm11, ymm3, ymm7, 0x20
    vperm2f128 ymm4, ymm0, ymm4, 0x31
    vperm2f128 ymm5, ymm1, ymm5, 0x31
    vperm2f128 ymm6, ymm2, ymm6, 0x31
    vperm2f128 ymm7, ymm3, ymm7, 0x31
    vmovaps ymm0, ymm8
    vmovaps ymm1, ymm9
    vmovaps ymm2, ymm10
    vmovaps ymm3, ymm11
.endm
