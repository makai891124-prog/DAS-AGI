CXXFLAGS ?= -O3
FLAGS = -std=c++17 -Wall -Wextra -Werror -pthread $(CXXFLAGS)
BUILD ?= build
TARGET = $(BUILD)/btec
LIB = $(BUILD)/libbtec.so
LIBFLAGS = -shared -fPIC
ifeq ($(shell uname -s),Darwin)
METAL = metal.mm
PLATFORM = -DBTEC_METAL -fobjc-arc -framework Foundation -framework Metal
LIB = $(BUILD)/libbtec.dylib
LIBFLAGS = -dynamiclib -install_name @rpath/libbtec.dylib
endif

.PHONY: all test
all: $(TARGET) $(LIB)

$(TARGET): main.cpp btec.hpp $(METAL) Makefile
	mkdir -p $(BUILD)
	$(CXX) $(FLAGS) $(PLATFORM) main.cpp $(METAL) -o $@

$(LIB): abi.cpp btec.hpp Makefile
	mkdir -p $(BUILD)
	$(CXX) $(FLAGS) $(LIBFLAGS) abi.cpp -o $@

test: all
	BTEC_BIN="$(abspath $(TARGET))" BTEC_LIB="$(abspath $(LIB))" python3 test_btec.py

# Opt-in Apple arm64 target; keep SME2 instructions out of the NEON / host objects.
.PHONY: m4
m4: $(BUILD)/libdas_m4.dylib

$(BUILD)/sme.o: m4/sme.cpp Makefile
	mkdir -p $(BUILD)
	$(CXX) $(FLAGS) -arch arm64 -mcpu=apple-m4 -c $< -o $@

$(BUILD)/libdas_m4.dylib: m4/cpu.cpp m4/metal.mm $(BUILD)/sme.o Makefile
	$(CXX) $(FLAGS) -arch arm64 -fobjc-arc -framework Foundation -framework Metal \
		-dynamiclib -install_name @rpath/libdas_m4.dylib $(filter-out Makefile,$^) -o $@
