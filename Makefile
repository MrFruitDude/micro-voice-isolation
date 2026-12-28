# The whole program is ARM64 assembly for Apple silicon. `make` needs only Apple's command line tools.
SOURCES = main filter estimator spectrum math tables
LIBRARY = $(filter-out main,$(SOURCES))
FLAGS = -arch arm64 -mmacosx-version-min=11.0
B = build

all: $(B)/micro $(B)/libmicro.a

$(B)/%.o: src/%.s src/layout.inc Makefile
	@mkdir -p $(B)
	clang $(FLAGS) -I src -c $< -o $@

$(B)/micro: $(SOURCES:%=$(B)/%.o)
	clang $(FLAGS) -Wl,-dead_strip,-x $^ -o $@

$(B)/libmicro.a: $(LIBRARY:%=$(B)/%.o)
	rm -f $@
	ar -rcs $@ $^

# For the tests, which call the library from Python.
$(B)/registers.o: tests/registers.s
	@mkdir -p $(B)
	clang $(FLAGS) -c $< -o $@

$(B)/libmicro.dylib: $(LIBRARY:%=$(B)/%.o) $(B)/registers.o
	clang $(FLAGS) -dynamiclib $^ -o $@

test: all $(B)/libmicro.dylib
	python3 tests/test_micro.py

clean:
	rm -rf $(B)

.PHONY: all test clean
