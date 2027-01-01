CXX ?= c++
NVCC ?= nvcc
PYTHON ?= python3
CUDA ?= 0
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic
CPPFLAGS += -Iinclude
COMMON = src/data.cpp src/model.cpp src/risk.cpp src/research.cpp
BUILD = build/cpu
BACKEND = src/cuda_stub.cpp
ifeq ($(CUDA),1)
BUILD = build/cuda
BACKEND = src/kernels.cu
CXX = $(NVCC)
CXXFLAGS = -O3 -std=c++17
endif

.PHONY: all test test-gpu demo benchmark clean
all: $(BUILD)/quantcuda
$(BUILD):
	mkdir -p $@
$(BUILD)/quantcuda: $(COMMON) $(BACKEND) src/main.cpp include/quantcuda/core.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(COMMON) $(BACKEND) src/main.cpp -o $@
$(BUILD)/test_core: $(COMMON) $(BACKEND) tests/test_core.cpp include/quantcuda/core.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(COMMON) $(BACKEND) tests/test_core.cpp -o $@
test: $(BUILD)/quantcuda $(BUILD)/test_core
	$(BUILD)/test_core
	$(PYTHON) tests/test_workflow.py --binary $(BUILD)/quantcuda
test-gpu: $(BUILD)/quantcuda $(BUILD)/test_core
	$(BUILD)/test_core --cuda
	$(PYTHON) tests/test_workflow.py --binary $(BUILD)/quantcuda --backend cuda
demo: all
	$(PYTHON) scripts/run_experiment.py --binary $(BUILD)/quantcuda --demo --output results/demo
benchmark: all
	$(BUILD)/quantcuda benchmark
clean:
	rm -rf build
