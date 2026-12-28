// micro WEIGHTS [rate=16000] [mask=0.95]: mono little-endian PCM16 on stdin and stdout.

.equ LARGEST_FILE, 439424           // micro-128
.equ READ_BYTES, 8192
.equ READY_BYTES, 12288             // A read and what was waiting can release 3 blocks of 1536 samples at 48 kHz.
.equ EINTR, 4
.equ SIGPIPE, 13

.section __TEXT,__const
usage:          .asciz "usage: micro WEIGHTS [rate=16000] [mask=0.95] <in.pcm >out.pcm"
unknown:        .asciz "unknown argument"
prefix:         .asciz "micro: "
colon:          .asciz ": "
newline:        .asciz "\n"
rate_key:       .asciz "rate="
mask_key:       .asciz "mask="
standard_in:    .asciz "standard input"
standard_out:   .asciz "standard output"

.zerofill __DATA,__bss,samples,READ_BYTES,4
.zerofill __DATA,__bss,ready,READY_BYTES,4
.zerofill __DATA,__bss,ready_end,8,3

.text

.macro ADDRESS register, name
    adrp    \register, \name\()@PAGE
    add     \register, \register, \name\()@PAGEOFF
.endm

// Calls read or write with x20, x21, x22 until no signal interrupts it. Leaves the result in x0 and its flags.
.macro PATIENTLY function
77: mov     w0, w20
    mov     x1, x21
    mov     x2, x22
    bl      \function
    cmp     x0, #0
    b.ge    78f
    bl      ___error
    ldr     w9, [x0]
    cmp     w9, #EINTR
    b.eq    77b
    mov     x0, #-1
    cmp     x0, #0
78:
.endm

// x19 filter, x23 odd bytes held, x24 where the end of what is ready is kept, x25 weights, x26 network, x27 arguments left, x28 next
// argument. On the stack: the two pointers that come back from the library and the settings.
.globl _main
.p2align 4
_main:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    sub     sp, sp, #64
    mov     x27, x0
    mov     x28, x1
    ADDRESS x1, usage
    mov     x0, #0
    cmp     x27, #2
    b.lt    fail
    // A write to a reader that has gone is an error to report, not a signal.
    mov     w0, #SIGPIPE
    mov     x1, #1
    bl      _signal

    ldr     x25, [x28, #8]
    mov     x0, x25
    mov     w1, #0
    bl      _open
    mov     w20, w0
    cmp     w0, #0
    b.lt    fail_weights
    mov     x0, #(LARGEST_FILE & 0xffff)
    movk    x0, #(LARGEST_FILE >> 16), lsl #16
    add     x0, x0, #1                                  // One byte more than any network has shows a file is too long.
    mov     x22, x0
    bl      _malloc
    cbz     x0, fail_weights
    mov     x21, x0
    mov     x26, x0
1:  PATIENTLY _read
    b.lt    fail_weights
    b.eq    2f
    add     x21, x21, x0
    subs    x22, x22, x0
    b.ne    1b
2:  mov     w0, w20
    bl      _close
    mov     x0, sp
    mov     x1, x26
    sub     x2, x21, x26
    bl      _micro_network_load
    cbnz    w0, fail_network
    mov     x0, x26
    bl      _free
    ldr     x26, [sp]
    mov     x0, x26
    bl      _micro_network_width
    mov     w1, w0
    add     x0, sp, #16
    bl      _micro_settings

    mov     w20, #16000
    add     x28, x28, #16
    sub     x27, x27, #2
3:  cbz     x27, 6f
    ldr     x25, [x28], #8
    sub     x27, x27, #1
    mov     x0, x25
    ADDRESS x1, rate_key
    mov     x2, #5
    bl      _strncmp
    cbnz    w0, 4f
    ldrb    w9, [x25, #5]                               // A number starts with a digit. The library allows more.
    sub     w9, w9, #'0'
    cmp     w9, #9
    b.hi    fail_argument
    add     x0, x25, #5
    add     x1, sp, #8
    mov     w2, #10
    bl      _strtoul
    ldr     x9, [sp, #8]
    ldrb    w9, [x9]
    cbnz    w9, fail_argument
    lsr     x9, x0, #32
    cbnz    x9, fail_argument
    mov     w20, w0
    b       3b
4:  mov     x0, x25
    ADDRESS x1, mask_key
    mov     x2, #5
    bl      _strncmp
    cbnz    w0, fail_argument
    ldrb    w9, [x25, #5]
    cmp     w9, #' '
    b.ls    fail_argument
    add     x0, x25, #5
    add     x1, sp, #8
    bl      _strtof
    ldr     x9, [sp, #8]
    ldrb    w9, [x9]
    cbnz    w9, fail_argument
    str     s0, [sp, #36]
    b       3b

6:  add     x0, sp, #8
    mov     x1, x26
    mov     w2, w20
    add     x3, sp, #16
    bl      _micro_new
    cbnz    w0, fail_filter
    ldr     x19, [sp, #8]
    mov     x23, #0
    ADDRESS x24, ready_end
    ADDRESS x9, ready
    str     x9, [x24]

    // A read may end in the middle of a sample. Keep the odd byte for the next one.
.p2align 4
listen:
    mov     w20, #0
    ADDRESS x25, samples
    add     x21, x25, x23
    mov     x22, #READ_BYTES
    sub     x22, x22, x23
    PATIENTLY _read
    b.lt    fail_input
    b.eq    1f
    add     x27, x23, x0                                // bytes here
    mov     x0, x19
    mov     x1, x25
    lsr     x2, x27, #1
    ADDRESS x3, gather
    mov     x4, x24
    bl      _micro_process
    and     x23, x27, #1
    cbz     x23, 2f
    add     x9, x25, x27
    ldurb   w9, [x9, #-1]
    strb    w9, [x25]
2:  bl      send
    b       listen
1:  mov     x0, x19
    ADDRESS x1, gather
    mov     x2, x24
    bl      _micro_finish
    bl      send
    mov     w0, #0
    mov     sp, x29
    ldp     x29, x30, [sp], #16
    ret

// The filter's listener: puts samples behind the ones that are ready. Its context says where that is.
.p2align 4
gather:
    mov     x9, x0
    ldr     x0, [x9]
    lsl     x2, x2, #1
    add     x10, x0, x2
    str     x10, [x9]
    b       _memcpy

// One write for everything a read made ready, so a live listener waits for nothing and wakes once.
.p2align 4
send:
    stp     x29, x30, [sp, #-16]!
    mov     w20, #1
    ADDRESS x21, ready
    ldr     x9, [x24]
    subs    x22, x9, x21
    b.eq    2f
1:  PATIENTLY _write
    b.lt    fail_output
    add     x21, x21, x0
    subs    x22, x22, x0
    b.ne    1b
    ADDRESS x9, ready
    str     x9, [x24]
2:  ldp     x29, x30, [sp], #16
    ret

// Each ends the program with "micro: x0: x1", or without x0 where that is 0.
fail_input:
    ADDRESS x25, standard_in
    b       fail_system
fail_output:
    ADDRESS x25, standard_out
    b       fail_system
fail_weights:
fail_system:
    bl      ___error
    ldr     w0, [x0]
    bl      _strerror
    mov     x1, x0
    mov     x0, x25
    b       fail
fail_network:
    bl      _micro_error
    mov     x1, x0
    mov     x0, x25
    b       fail
fail_filter:
    bl      _micro_error
    mov     x1, x0
    mov     x0, #0
    b       fail
fail_argument:
    mov     x0, x25
    ADDRESS x1, unknown
fail:
    mov     x19, x0
    mov     x20, x1
    ADDRESS x0, prefix
    bl      say
    cbz     x19, 1f
    mov     x0, x19
    bl      say
    ADDRESS x0, colon
    bl      say
1:  mov     x0, x20
    bl      say
    ADDRESS x0, newline
    bl      say
    mov     w0, #1
    bl      _exit

say:
    stp     x29, x30, [sp, #-32]!
    str     x0, [sp, #16]
    bl      _strlen
    mov     x2, x0
    ldr     x1, [sp, #16]
    mov     w0, #2
    bl      _write
    ldp     x29, x30, [sp], #32
    ret
