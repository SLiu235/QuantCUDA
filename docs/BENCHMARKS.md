# CUDA engineering and benchmark protocol

## Workload and implementation

For A assets, P portfolio candidates, and S scenarios, scenario evaluation performs
O(PAS) multiply-add work, plus O(P S log²S) comparison work for block-local bitonic
sorting. Each candidate gets one CUDA block with 128 threads. Threads traverse assets
together and own scenario indices. Returns use `[asset][scenario]` layout for adjacent
thread reads; portfolio weights use `[candidate][asset]`. Scenario P&L stays in shared
memory rather than materializing a P×S global buffer.

A shared-memory tree reduction computes mean P&L. Bitonic sorting orders P&L, with
positive infinity padding to the next power of two, and the block computes fractional
empirical expected shortfall. No floating-point atomics are needed. Maximum shared
memory per block is `(1024 + 128)*8 = 9,216 bytes`. All financial arithmetic uses FP64;
there is no `--use_fast_math`. FP64 throughput differs greatly across GPU models, so
architecture matters. No tensor-core acceleration is claimed.

A separate kernel performs the small tanh network's inference. Features are uploaded
in structure-of-arrays form and model parameters are passed by value. Neural training,
input validation, scenario resampling, candidate construction, and accounting remain
on CPU. The current inference batches are small; inference may be slower on GPU after
transfers. This is measurable overhead, not something to omit from the results.

The design follows the memory-access and shared-memory principles in NVIDIA's
[CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
and the execution model described in NVIDIA's
[CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html).
Those principles motivate the implementation; they are not evidence of its speed.

## Correctness gate on an NVIDIA machine

```bash
make CUDA=1 test-gpu
compute-sanitizer --tool memcheck --error-exitcode 1 build/cuda/test_core --cuda
compute-sanitizer --tool racecheck --error-exitcode 1 build/cuda/test_core --cuda
compute-sanitizer --tool synccheck --error-exitcode 1 build/cuda/test_core --cuda
```

Tests compare CUDA risk to the CPU reference over 2, 3, 31, 128, 257, and 1,024 scenarios;
several fractional/extreme confidence levels; signed positions and costs; and neural
inference batches that cross a block boundary. Core tolerance is
`abs(error) <= 1e-10*(1+abs(reference))`. Whole-workflow parity also compares forecasts,
positions, and net returns at 1e-8 absolute/relative tolerance. Discrete candidate
selection can amplify near ties; any parity failure must be inspected, not hidden by
indiscriminately increasing tolerance.

RAII wrappers free device buffers/events on exceptions. The host checks allocation,
copy, launch, and synchronization errors. A CPU-only build rejects explicit GPU calls.
No measured correctness or sanitizer result on NVIDIA hardware is recorded yet.

## Measurement boundaries

```bash
build/cuda/quantcuda benchmark --backend cuda \
  --assets 128 --candidates 512 --scenarios 256 --repeats 30
```

The command reports:

- CPU reference median and p95 wall time, including input validation and output allocation.
- CUDA-event kernel median, excluding transfers and allocation.
- GPU total median and p95 wall time, including input validation, allocation, upload,
  kernel, download, event setup/teardown, and device-buffer cleanup.
- Median end-to-end speedup versus the serial CPU reference and maximum absolute
  CPU/GPU output error. Kernel-only timing is never labeled end-to-end speedup.

One CPU and one GPU warm-up call precede measurement. Reported percentiles use
lower order statistics (`floor(q*(N-1))`); no interpolation. Host scenario construction
and model training are excluded from this microbenchmark, so use experiment wall time
for whole-pipeline throughput. Current GPU calls allocate and transfer on every request;
there is no persistent device-resident cache or asynchronous stream overlap.

The reference CPU is a contiguous-loop, single-thread implementation. **A speedup
from the supplied command alone is insufficient to claim superiority over optimized
multicore CPU or cuBLAS.** Establish those baselines before an application/paper claim.

## Scaling experiment

Run the Cartesian product of assets `{24,128,512}`, candidates `{32,512,4096}`, and
scenarios `{31,256,1024}`. Retain every shape, including cases where GPU loses. At least
30 warm measurements per shape; repeat across several processes to expose startup and
thermal variability. Record GPU model, memory, driver, CUDA toolkit, host compiler and
flags, CPU model/thread count, OS, clocks/power policy, commit/source hashes, and whether
the machine was otherwise busy. Do not benchmark under compute-sanitizer.

Archive `nvidia-smi`, `nvcc --version`, compiler version, raw CSVs, parity results, and
profiler exports. These tools must already be installed; the repository does not
provision or rent GPU infrastructure.

## Profiling questions

```bash
nsys profile -o results/quantcuda_systems \
  build/cuda/quantcuda benchmark --backend cuda --repeats 30
ncu --set full -o results/quantcuda_kernel \
  build/cuda/quantcuda benchmark --backend cuda --repeats 1
```

Inspect memory throughput, occupancy, register pressure, FP64 utilization, barrier
stalls during sorting, and allocation/transfer fraction. Compare actual memory bytes
with the O(PAS) return reads; neighboring blocks reread the same return matrix, whose
cache reuse should be measured. CUDA-event measurements include only the risk kernel,
not the separate inference path.

Candidate extensions, each requiring before/after evidence: persistent device buffers;
batching dates and policies; pinned asynchronous transfers; CUDA Graphs for repeated
shapes; a GEMM + segmented-tail library baseline; selection rather than full sorting;
FP32 versus FP64 error studies; and tail estimation above 1,024 scenarios. The current
project implements none of these optimizations. Choose the next one from a profiler
result rather than listing GPU technologies as if they were already demonstrated.
