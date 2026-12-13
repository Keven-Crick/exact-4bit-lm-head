# Copyright 2026 Keven Crick
# Licensed under the Apache License, Version 2.0.

NVCC ?= nvcc
CUDA_ARCH ?= native
NVCC_FLAGS = -O3 -std=c++17 -arch=$(CUDA_ARCH) -Xcompiler -fPIC -lineinfo
LDFLAGS = -lcublas -lcudart

LIB_SRCS = csrc/workspace.cu csrc/path1_bf16_q4.cu csrc/path2_q8_nibble.cu csrc/path3_i8_peel.cu
LIB_OUT  = build/libexact_4bit_head.so
TEST_BIN = build/exact_4bit_test
BENCH_BIN = build/exact_4bit_bench

.PHONY: all clean test

all: $(LIB_OUT) $(TEST_BIN) $(BENCH_BIN)

build:
	@mkdir -p build

$(LIB_OUT): $(LIB_SRCS) csrc/exact_4bit_head.h csrc/common.cuh | build
	$(NVCC) $(NVCC_FLAGS) --shared $(LIB_SRCS) -o $@ $(LDFLAGS)

$(TEST_BIN): csrc/test_exact_4bit.cu $(LIB_OUT) | build
	$(NVCC) $(NVCC_FLAGS) csrc/test_exact_4bit.cu -Lbuild -lexact_4bit_head -Xlinker -rpath,'$$ORIGIN' -o $@ $(LDFLAGS)

$(BENCH_BIN): csrc/bench_exact_4bit.cu $(LIB_OUT) | build
	$(NVCC) $(NVCC_FLAGS) csrc/bench_exact_4bit.cu -Lbuild -lexact_4bit_head -Xlinker -rpath,'$$ORIGIN' -o $@ $(LDFLAGS)

test: $(TEST_BIN)
	./$(TEST_BIN)

clean:
	rm -rf build
