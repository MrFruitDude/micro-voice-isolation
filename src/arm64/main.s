// micro WEIGHTS [rate=16000] [mask=0.95] [delay=48]: mono little-endian PCM16 on stdin and stdout.

.equ LARGEST_FILE, 439424           // micro-128
.equ READ_BYTES, 8192
.equ READY_BYTES, 12288             // A read and what was waiting can release 3 blocks of 1536 samples at 48 kHz.
.equ EINTR, 4
.equ SIGPIPE, 13

.include "arm64/platform.inc"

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

ZEROED samples, READ_BYTES, 4
ZEROED ready, READY_BYTES, 4
ZEROED ready_end, 8, 3

.text

// Calls read or write with x20, x21, x22 until no signal interrupts it. Leaves the result in x0 and its flags.
.macro PATIENTLY function
77: mov     w0, w20
    mov     x1, x21
    mov     x2, x22
    CALL_C  \function
    cmp     x0, #0
    b.ge    78f
    CALL_ERRNO
    ldr     w9, [x0]
    cmp     w9, #EINTR
    b.eq    77b
    mov     x0, #-1
    cmp     x0, #0
78:
.endm

// x19 filter, x23 odd bytes held, x24 where the end of what is ready is kept, x25 weights, x26 network, x27 arguments left, x28 next
// argument. On the stack: the two pointers that come back from the library, the settings, the rate and the delay.
EXPORT main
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
    CALL_C  signal

    ldr     x25, [x28, #8]
    mov     x0, x25
    mov     w1, #0
    CALL_C  open
    mov     w20, w0
    cmp     w0, #0
    b.lt    fail_weights
    mov     x0, #(LARGEST_FILE & 0xffff)
    movk    x0, #(LARGEST_FILE >> 16), lsl #16
    add     x0, x0, #1                                  // One byte more than any network has shows a file is too long.
    mov     x22, x0
    CALL_C  malloc
    cbz     x0, fail_weights
    mov     x21, x0
    mov     x26, x0
1:  PATIENTLY read
    b.lt    fail_weights
    b.eq    2f
    add     x21, x21, x0
    subs    x22, x22, x0
    b.ne    1b
2:  mov     w0, w20
    CALL_C  close
    mov     x0, sp
    mov     x1, x26
    sub     x2, x21, x26
    bl      micro_network_load
    cbnz    w0, fail_network
    mov     x0, x26
    CALL_C  free
    ldr     x26, [sp]
    mov     x0, x26
    bl      micro_network_width
    mov     w1, w0
    add     x0, sp, #16
    bl      micro_settings

    mov     w9, #16000
    mov     w10, #48
    stp     w9, w10, [sp, #40]
    add     x28, x28, #16
    sub     x27, x27, #2
3:  cbz     x27, 6f
    ldr     x25, [x28], #8
    sub     x27, x27, #1
    mov     x0, x25
    ADDRESS x1, rate_key
    mov     x2, #5
    CALL_C  strncmp
    add     x21, x25, #5
    add     x22, sp, #40
    cbz     w0, 5f
    mov     x0, x25
    ADDRESS x1, delay_key
    mov     x2, #6
    CALL_C  strncmp
    add     x21, x25, #6
    add     x22, sp, #44
    cbnz    w0, 4f
5:  ldrb    w9, [x21]                                   // A number starts with a digit. The library allows more.
    sub     w9, w9, #'0'
    cmp     w9, #9
    b.hi    fail_argument
    mov     x0, x21
    add     x1, sp, #8
    mov     w2, #10
    CALL_C  strtoul
    ldr     x9, [sp, #8]
    ldrb    w9, [x9]
    cbnz    w9, fail_argument
    lsr     x9, x0, #32
    cbnz    x9, fail_argument
    str     w0, [x22]
    b       3b
4:  mov     x0, x25
    ADDRESS x1, mask_key
    mov     x2, #5
    CALL_C  strncmp
    cbnz    w0, fail_argument
    ldrb    w9, [x25, #5]
    cmp     w9, #' '
    b.ls    fail_argument
    add     x0, x25, #5
    add     x1, sp, #8
    CALL_C  strtof
    ldr     x9, [sp, #8]
    ldrb    w9, [x9]
    cbnz    w9, fail_argument
    str     s0, [sp, #36]
    b       3b

6:  add     x0, sp, #8
    mov     x1, x26
    ldr     w2, [sp, #40]
    add     x3, sp, #16
    bl      micro_new
    cbnz    w0, fail_filter
    ldr     x19, [sp, #8]
    mov     x0, x19
    ldr     w1, [sp, #44]
    bl      micro_set_delay
    cbnz    w0, fail_filter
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
    PATIENTLY read
    b.lt    fail_input
    b.eq    1f
    add     x27, x23, x0                                // bytes here
    mov     x0, x19
    mov     x1, x25
    lsr     x2, x27, #1
    ADDRESS x3, gather
    mov     x4, x24
    bl      micro_process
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
    bl      micro_finish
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
    JUMP_C  memcpy

// One write for everything a read made ready, so a live listener waits for nothing and wakes once.
.p2align 4
send:
    stp     x29, x30, [sp, #-16]!
    mov     w20, #1
    ADDRESS x21, ready
    ldr     x9, [x24]
    subs    x22, x9, x21
    b.eq    2f
1:  PATIENTLY write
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
    CALL_ERRNO
    ldr     w0, [x0]
    CALL_C  strerror
    mov     x1, x0
    mov     x0, x25
    b       fail
fail_network:
    bl      micro_error
    mov     x1, x0
    mov     x0, x25
    b       fail
fail_filter:
    bl      micro_error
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
    CALL_C  exit

say:
    stp     x29, x30, [sp, #-32]!
    str     x0, [sp, #16]
    CALL_C  strlen
    mov     x2, x0
    ldr     x1, [sp, #16]
    mov     w0, #2
    CALL_C  write
    ldp     x29, x30, [sp], #32
    ret
