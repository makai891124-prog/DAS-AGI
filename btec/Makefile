CXX      ?= clang++
CPU      ?= apple-m4
CXXFLAGS ?= -std=c++20 -O3 -mcpu=$(CPU) -Wall -Wextra -fPIC
OBJCFLAGS = $(CXXFLAGS) -fobjc-arc
LDLIBS    = -lz -framework Metal -framework Foundation
B         = build
SRC       = src/runtime
OBJS      = $(B)/loader.o $(B)/kernels.o $(B)/runner.o $(B)/metal.o

all: $(B)/btec_run $(B)/libbtec2.dylib

$(B):
	mkdir -p $(B)

$(B)/%.o: $(SRC)/%.cpp $(SRC)/btec2.hpp | $(B)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(B)/metal.o: $(SRC)/metal.mm $(SRC)/btec2.hpp | $(B)
	$(CXX) $(OBJCFLAGS) -c $< -o $@

$(B)/btec_run: $(OBJS) $(B)/main.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDLIBS)

$(B)/libbtec2.dylib: $(OBJS) $(B)/abi.o
	$(CXX) $(CXXFLAGS) -dynamiclib $^ -o $@ $(LDLIBS)

audit: $(B)/kernels.o
	python3 src/runtime/audit.py $(B)/kernels.o

clean:
	rm -rf $(B)

.PHONY: all audit clean
