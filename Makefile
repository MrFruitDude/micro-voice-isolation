# The whole program is assembly: ARM64 for Apple silicon and Linux, x86-64 for Linux, Windows and Intel Macs.
#
#     make                          for this computer, with clang
#     make TARGET=linux-x86_64      for another one, with zig, into build/linux-x86_64. Linux programs are then
#                                   static: one file that runs in any container.
TARGETS = macos-arm64 macos-x86_64 linux-x86_64 linux-arm64 windows-x86_64
HOST := $(subst darwin,macos,$(shell uname -s | tr A-Z a-z))-$(subst aarch64,arm64,$(shell uname -m))
TARGET = $(HOST)
ZIG = zig
PYTHON = python3

TRIPLE_macos-arm64 = arm64-apple-macos11
TRIPLE_macos-x86_64 = x86_64-apple-macos11
TRIPLE_linux-x86_64 = x86_64-linux-musl
TRIPLE_linux-arm64 = aarch64-linux-musl
TRIPLE_windows-x86_64 = x86_64-windows-gnu
TRIPLE = $(or $(TRIPLE_$(TARGET)),$(error TARGET must be one of $(TARGETS)))
SYSTEM = $(firstword $(subst -, ,$(TARGET)))
PROCESSOR = $(patsubst $(SYSTEM)-%,%,$(TARGET))

ifeq ($(TARGET),$(HOST))
B = build
else
B = build/$(TARGET)
endif

# Apple's clang builds for both kinds of Mac.
ifeq ($(SYSTEM),macos)
CC = clang --target=$(TRIPLE)
else ifeq ($(TARGET),$(HOST))
CC = clang
else
# -O2 is for zig's own start-up code, which is six times larger without it.
CC = $(ZIG) cc -target $(TRIPLE) -O2
AR = $(ZIG) ar
endif

FORMAT_macos = MACHO
FORMAT_linux = ELF
FORMAT_windows = COFF
PROGRAM_FLAGS_macos = -Wl,-dead_strip,-x
PROGRAM_FLAGS_linux = -s
PROGRAM_FLAGS_windows = -s
SHARED_FLAGS_macos = -dynamiclib
# Python already has a C library, and it may be another one than zig's.
SHARED_FLAGS_linux = -shared -nostdlib -Wl,-Bsymbolic
SHARED_FLAGS_windows = -shared -Wl,--export-all-symbols
PROGRAM_windows = $(B)/micro.exe
PROGRAM = $(or $(PROGRAM_$(SYSTEM)),$(B)/micro)

LIBRARY = $(patsubst %,$(B)/%.o,filter estimator spectrum math tables)
ASSEMBLE = @mkdir -p $(B) && $(CC) -Wa,-defsym,$(FORMAT_$(SYSTEM))=1 -I src -c $< -o $@
INCLUDES = src/layout.inc src/platform.inc src/$(PROCESSOR)/platform.inc Makefile

all: $(PROGRAM) $(B)/libmicro.a

$(B)/tables.o: src/tables.s $(INCLUDES)
	$(ASSEMBLE)

$(B)/%.o: src/$(PROCESSOR)/%.s $(INCLUDES)
	$(ASSEMBLE)

$(PROGRAM): $(B)/main.o $(LIBRARY)
	$(CC) $(PROGRAM_FLAGS_$(SYSTEM)) $^ -o $@

$(B)/libmicro.a: $(LIBRARY)
	rm -f $@
	$(AR) rcs $@ $^

# For the tests, which call the library from Python.
$(B)/registers.o: tests/registers-$(PROCESSOR).s $(INCLUDES)
	$(ASSEMBLE)

$(B)/micro-test.so: $(LIBRARY) $(B)/registers.o
	$(CC) $(SHARED_FLAGS_$(SYSTEM)) $^ -o $@

for-tests: all $(B)/micro-test.so

test: for-tests
	MICRO_BUILD=$(B) $(PYTHON) tests/test_micro.py

clean:
	rm -rf build

.PHONY: all for-tests test clean
