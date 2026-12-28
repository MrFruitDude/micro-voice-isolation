// What differs between systems: section names, C's leading underscore on a Mac, and how to reach an address.
// The Makefile defines MACHO, ELF or COFF.

.macro READ_ONLY
.ifdef MACHO
    .section __TEXT,__const
.endif
.ifdef ELF
    .section .rodata,"a"
.endif
.ifdef COFF
    .section .rdata,"dr"
.endif
.endm

// Memory that starts as zeros. The alignment is a power of two.
.macro ZEROED name, size, align
.ifdef MACHO
    .zerofill __DATA,__bss,\name,\size,\align
.else
    .bss
    .p2align \align
\name:
    .zero   \size
.endif
.endm

// A table that other files read.
.macro TABLE name
.ifdef MACHO
    .private_extern \name
.endif
.ifdef ELF
    .hidden \name
.endif
    .globl  \name
    .p2align 6
\name:
.endm

.ifdef ELF
    .section .note.GNU-stack,"",%progbits               // The stack holds no code.
.endif
