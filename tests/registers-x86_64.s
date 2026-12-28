// long registers_changed(void *function, a0, a1, a2, a3, a4)
// Calls the function with every register that a function must keep set to a pattern. Returns how many it changed.
// This follows the system's own calling convention, on Windows too, where more registers must be kept.
.include "x86_64/platform.inc"

.ifdef COFF
.equ LONG_REGISTERS, 160
.else
.equ LONG_REGISTERS, 0
.endif

.macro GENERAL operation
.irp r, rbx, rbp, r12, r13, r14, r15
    \operation \r
.endr
.ifdef COFF
    \operation rdi
    \operation rsi
.endif
.endm

.macro SAVE r
    push    \r
.endm

.macro FILL r
    mov     \r, 0x5a5a1234
.endm

.macro CHECK r
    cmp     \r, 0x5a5a1234
    setne   cl
    movzx   ecx, cl
    add     eax, ecx
.endm

.text
.p2align 4
.ifdef MACHO
.globl _registers_changed
_registers_changed:
.else
.globl registers_changed
registers_changed:
.endif
    GENERAL SAVE
    sub     rsp, 56 + LONG_REGISTERS + (LONG_REGISTERS / 20)    // The last term is 8 on Windows, which pushes 8.
.ifdef COFF
.irp n, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    movups  [rsp + 48 + 16 * (\n - 6)], xmm\n
.endr
    mov     rax, rcx
    mov     rcx, rdx
    mov     rdx, r8
    mov     r8, r9
    mov     r9, [rsp + 56 + 168 + 64 + 40]
    mov     r10, [rsp + 56 + 168 + 64 + 48]
    mov     [rsp + 32], r10
.else
    mov     rax, rdi
    mov     rdi, rsi
    mov     rsi, rdx
    mov     rdx, rcx
    mov     rcx, r8
    mov     r8, r9
.endif
    mov     [rsp + 40], rsp
    GENERAL FILL
.ifdef COFF
    movq    xmm6, rbx
    punpcklqdq xmm6, xmm6
.irp n, 7, 8, 9, 10, 11, 12, 13, 14, 15
    movdqa  xmm\n, xmm6
.endr
.endif
    call    rax
    xor     eax, eax
    cmp     [rsp + 40], rsp
    setne   al
    GENERAL CHECK
.ifdef COFF
    mov     ecx, 0x5a5a1234
    movq    xmm0, rcx
    punpcklqdq xmm0, xmm0
.irp n, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    pcmpeqb xmm\n, xmm0
    pmovmskb ecx, xmm\n
    xor     edx, edx
    cmp     ecx, 0xffff
    setne   dl
    add     eax, edx
.endr
.irp n, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    movups  xmm\n, [rsp + 48 + 16 * (\n - 6)]
.endr
.endif
    add     rsp, 56 + LONG_REGISTERS + (LONG_REGISTERS / 20)
.ifdef COFF
    pop     rsi
    pop     rdi
.endif
.irp r, r15, r14, r13, r12, rbp, rbx
    pop     \r
.endr
    ret
