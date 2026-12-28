.include "platform.inc"

.ifdef ELF
    .arch_extension dotprod                             // micro_network_load checks that the processor has it.
.endif

// A function for C and for the other files here.
.macro EXPORT name
    .p2align 4
.ifdef MACHO
    .globl  _\name
_\name:
    .private_extern \name
.endif
.ifdef ELF
    .type   \name, %function
.endif
    .globl  \name
\name:
.endm

.macro ADDRESS register, name
.ifdef MACHO
    adrp    \register, \name\()@PAGE
    add     \register, \register, \name\()@PAGEOFF
.else
    adrp    \register, \name
    add     \register, \register, :lo12:\name
.endif
.endm

// Loads \value from the start of \name. \base is lost.
.macro LOAD value, base, name
.ifdef MACHO
    adrp    \base, \name\()@PAGE
    ldr     \value, [\base, \name\()@PAGEOFF]
.else
    adrp    \base, \name
    ldr     \value, [\base, :lo12:\name]
.endif
.endm

.macro CALL_C name
.ifdef MACHO
    bl      _\name
.else
    bl      \name
.endif
.endm

.macro JUMP_C name
.ifdef MACHO
    b       _\name
.else
    b       \name
.endif
.endm

// The address of errno.
.macro CALL_ERRNO
.ifdef MACHO
    bl      ___error
.else
    bl      __errno_location
.endif
.endm
