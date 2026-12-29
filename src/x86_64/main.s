// micro WEIGHTS [rate=16000] [mask=0.95] [delay=48]: mono little-endian PCM16 on stdin and stdout.

.include "x86_64/platform.inc"

.equ LARGEST_FILE, 439424           // micro-128
.equ READ_BYTES, 8192
.equ READY_BYTES, 12288             // A read and what was waiting can release 3 blocks of 1536 samples at 48 kHz.
.equ EINTR, 4
.equ SIGPIPE, 13
.equ BINARY, 0x8000                 // Windows changes line ends in anything else.

READ_ONLY
usage:          .asciz "usage: micro WEIGHTS [rate=16000] [mask=0.95] [delay=48] <in.pcm >out.pcm"
unknown:        .asciz "unknown argument"
prefix:         .asciz "micro: "
colon:          .asciz ": "
newline:        .asciz "\n"
rate_key:       .asciz "rate="
mask_key:       .asciz "mask="
delay_key:      .asciz "delay="
standard_in:    .asciz "standard input"
standard_out:   .asciz "standard output"

.ifdef COFF
// Windows gives arguments in UTF-8 to a program that asks for it here, so a file can have any name.
    .section .rsrc$01,"dr"
.macro DIRECTORY id, to
    .long   0, 0, 0
    .short  0, 1
    .long   \id, \to
.endm
    DIRECTORY 24, 0x80000018                            // a manifest
    DIRECTORY 1, 0x80000030                             // of the program
    DIRECTORY 1033, 0x48
    .rva    manifest
    .long   manifest_end - manifest, 65001, 0
    .section .rsrc$02,"dr"
manifest:
    .ascii  "<assembly xmlns=\"urn:schemas-microsoft-com:asm.v1\" manifestVersion=\"1.0\"><application><windowsSettings>"
    .ascii  "<activeCodePage xmlns=\"http://schemas.microsoft.com/SMI/2019/WindowsSettings\">UTF-8</activeCodePage>"
    .ascii  "</windowsSettings></application></assembly>"
manifest_end:
.endif

ZEROED samples, READ_BYTES, 5
ZEROED ready, READY_BYTES, 5
ZEROED ready_end, 8, 3              // the end of what is ready

.text

// C's names on Windows, and what is different there.
.macro CALL_FILE name
.ifdef COFF
    CALL_C  _\name
    cdqe                                                // They return 32 bits.
.else
    CALL_C  \name
.endif
.endm

.macro CALL_ERRNO
.ifdef MACHO
    CALL_C  __error
.endif
.ifdef ELF
    CALL_C  __errno_location
.endif
.ifdef COFF
    CALL_C  _errno
.endif
.endm

// rax = read or write(edi, rsi, rdx), again if a signal interrupts it. Negative for an error.
.macro PATIENT name
.p2align 4
patient_\name:
    ENTER   patient_\name, 0
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
1:  mov     edi, ebx
    mov     rsi, r12
    mov     rdx, r13
    CALL_FILE \name
    test    rax, rax
    jns     2f
    CALL_ERRNO
    cmp     dword ptr [rax], EINTR
    je      1b
    mov     rax, -1
2:  LEAVE
.endm
PATIENT read
PATIENT write

// In main: r12 filter, r13 odd bytes held, r14 network, r15 the argument or file to name in an error, rbx a buffer.
.equ POINTER, 0                     // what comes back from the library
.equ SETTINGS, 16                   // 6 floats
.equ LEFT, 40                       // arguments
.equ NEXT, 48                       // the next one
.equ RATE, 56
.equ DELAY, 60
.equ MAIN_SIZE, 64
EXPORT main
    ENTER   core_main, MAIN_SIZE
    movsxd  rdi, edi
    mov     [rsp + LEFT], rdi
    mov     [rsp + NEXT], rsi
    xor     r15d, r15d
    ADDRESS rsi, usage
    cmp     rdi, 2
    jl      fail
.ifdef COFF
    xor     edi, edi
    mov     esi, BINARY
    CALL_C  _setmode
    mov     edi, 1
    mov     esi, BINARY
    CALL_C  _setmode
.else
    // A write to a reader that has gone is an error to report, not a signal.
    mov     edi, SIGPIPE
    mov     esi, 1
    CALL_C  signal
.endif

    mov     rax, [rsp + NEXT]
    mov     r15, [rax + 8]
    mov     rdi, r15
    xor     esi, esi
.ifdef COFF
    mov     esi, BINARY
.endif
    xor     eax, eax
    CALL_FILE open
    test    eax, eax
    js      fail_system
    mov     r12d, eax
    mov     edi, LARGEST_FILE + 1                       // One byte more than any network has shows a file is too long.
    CALL_C  malloc
    test    rax, rax
    jz      fail_system
    mov     rbx, rax
    xor     r13d, r13d
1:  mov     edi, r12d
    lea     rsi, [rbx + r13]
    mov     edx, LARGEST_FILE + 1
    sub     rdx, r13
    call    patient_read
    test    rax, rax
    js      fail_system
    jz      2f
    add     r13, rax
    cmp     r13, LARGEST_FILE + 1
    jne     1b
2:  mov     edi, r12d
    CALL_FILE close
    lea     rdi, [rsp + POINTER]
    mov     rsi, rbx
    mov     rdx, r13
    call    core_micro_network_load
    test    eax, eax
    jnz     fail_library
    mov     rdi, rbx
    CALL_C  free
    mov     r14, [rsp + POINTER]
    mov     rdi, r14
    call    core_micro_network_width
    lea     rdi, [rsp + SETTINGS]
    mov     esi, eax
    call    core_micro_settings

    mov     dword ptr [rsp + RATE], 16000
    mov     dword ptr [rsp + DELAY], 48
    add     qword ptr [rsp + NEXT], 16
    sub     qword ptr [rsp + LEFT], 2
3:  cmp     qword ptr [rsp + LEFT], 0
    je      6f
    dec     qword ptr [rsp + LEFT]
    mov     rax, [rsp + NEXT]
    mov     r15, [rax]
    add     qword ptr [rsp + NEXT], 8
    mov     rdi, r15
    ADDRESS rsi, rate_key
    mov     edx, 5
    CALL_C  strncmp
    lea     r13, [r15 + 5]
    lea     rbx, [rsp + RATE]
    test    eax, eax
    jz      5f
    mov     rdi, r15
    ADDRESS rsi, delay_key
    mov     edx, 6
    CALL_C  strncmp
    lea     r13, [r15 + 6]
    lea     rbx, [rsp + DELAY]
    test    eax, eax
    jnz     4f
5:  movzx   eax, byte ptr [r13]                         // A number starts with a digit. The library allows more.
    sub     eax, '0'
    cmp     eax, 9
    ja      fail_argument
    mov     rdi, r13
    lea     rsi, [rsp + POINTER]
    mov     edx, 10
    CALL_C  strtoull
    mov     rcx, [rsp + POINTER]
    cmp     byte ptr [rcx], 0
    jne     fail_argument
    mov     rcx, rax
    shr     rcx, 32
    jnz     fail_argument
    mov     [rbx], eax
    jmp     3b
4:  mov     rdi, r15
    ADDRESS rsi, mask_key
    mov     edx, 5
    CALL_C  strncmp
    test    eax, eax
    jnz     fail_argument
    cmp     byte ptr [r15 + 5], ' '
    jbe     fail_argument
    lea     rdi, [r15 + 5]
    lea     rsi, [rsp + POINTER]
    CALL_C  strtof
    mov     rcx, [rsp + POINTER]
    cmp     byte ptr [rcx], 0
    jne     fail_argument
    vmovss  [rsp + SETTINGS + 20], xmm0
    jmp     3b

6:  xor     r15d, r15d
    lea     rdi, [rsp + POINTER]
    mov     rsi, r14
    mov     edx, [rsp + RATE]
    lea     rcx, [rsp + SETTINGS]
    call    core_micro_new
    test    eax, eax
    jnz     fail_library
    mov     r12, [rsp + POINTER]
    mov     rdi, r12
    mov     esi, [rsp + DELAY]
    call    core_micro_set_delay
    test    eax, eax
    jnz     fail_library
    xor     r13d, r13d
    ADDRESS rbx, samples
    ADDRESS rax, ready
    mov     [rip + ready_end], rax

    // A read may end in the middle of a sample. Keep the odd byte for the next one.
.p2align 4
listen:
    xor     edi, edi
    lea     rsi, [rbx + r13]
    mov     edx, READ_BYTES
    sub     rdx, r13
    call    patient_read
    test    rax, rax
    js      fail_input
    jz      1f
    lea     r14, [r13 + rax]                            // bytes here
    mov     rdi, r12
    mov     rsi, rbx
    mov     rdx, r14
    shr     rdx, 1
    ADDRESS rcx, gather
    ADDRESS r8, ready_end
    call    core_micro_process
    mov     r13, r14
    and     r13d, 1
    jz      2f
    movzx   eax, byte ptr [rbx + r14 - 1]
    mov     [rbx], al
2:  call    send
    test    rax, rax
    js      fail_output
    jmp     listen
1:  mov     rdi, r12
    ADDRESS rsi, gather
    ADDRESS rdx, ready_end
    call    core_micro_finish
    call    send
    test    rax, rax
    js      fail_output
    xor     eax, eax
    jmp     done

// Each ends the program with "micro: r15: rsi", or without r15 where that is 0.
.p2align 4
fail_input:
    ADDRESS r15, standard_in
    jmp     fail_system
fail_output:
    ADDRESS r15, standard_out
fail_system:
    CALL_ERRNO
    mov     edi, [rax]
    CALL_C  strerror
    mov     rsi, rax
    jmp     fail
fail_library:
    mov     edi, eax
    call    core_micro_error
    mov     rsi, rax
    jmp     fail
fail_argument:
    ADDRESS rsi, unknown
fail:
    mov     rbx, rsi
    ADDRESS rdi, prefix
    call    say
    test    r15, r15
    jz      1f
    mov     rdi, r15
    call    say
    ADDRESS rdi, colon
    call    say
1:  mov     rdi, rbx
    call    say
    ADDRESS rdi, newline
    call    say
    mov     edi, 1
    CALL_C  _exit
done:
    LEAVE

.p2align 4
say:
    ENTER   say, 0
    mov     rbx, rdi
    CALL_C  strlen
    mov     edi, 2
    mov     rsi, rbx
    mov     rdx, rax
    call    patient_write
    LEAVE

// One write for everything a read made ready, so a live listener waits for nothing and wakes once. rax is negative
// for an error.
.p2align 4
send:
    ENTER   send, 0
    ADDRESS rbx, ready
    mov     r12, [rip + ready_end]
    mov     [rip + ready_end], rbx
1:  xor     eax, eax
    mov     rdx, r12
    sub     rdx, rbx
    jz      2f
    mov     edi, 1
    mov     rsi, rbx
    call    patient_write
    test    rax, rax
    js      2f
    add     rbx, rax
    jmp     1b
2:  LEAVE

// The filter's listener, called the way C calls: puts samples behind the ones that are ready. Its context says where
// that is.
.p2align 4
gather:
.ifdef COFF
    mov     rax, [rcx]
    lea     r9, [rax + 2 * r8]
    mov     [rcx], r9
    mov     rcx, rax
    add     r8, r8
    jmp     memcpy
.else
    mov     rax, [rdi]
    lea     rcx, [rax + 2 * rdx]
    mov     [rdi], rcx
    mov     rdi, rax
    add     rdx, rdx
.ifdef MACHO
    jmp     _memcpy
.else
    jmp     memcpy@PLT
.endif
.endif
