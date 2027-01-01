# Local validation record

Recorded on 2026-09-06, Darwin 25.6.0 / Apple Silicon, Apple clang 21.0.0.
The machine had no `nvcc` or `cmake` on PATH. Existing sibling projects were inspected
for alignment and were not edited.

| Check | Observed result |
|---|---|
| `make test` | Passed: 317 C++ checks + 1,944 workflow checks |
| C++17 release build with `-Wall -Wextra -Wpedantic` | Passed without emitted warnings |
| C++ core with AddressSanitizer and UndefinedBehaviorSanitizer | Passed: 317 checks |
| Full CLI/workflow with AddressSanitizer and UndefinedBehaviorSanitizer | Passed: 1,944 checks |
| Seed-42 demo, 400 sessions × 24 assets | Completed; 240 OOS sessions for each of four models |
| Repeat-run determinism | Byte-identical CSVs in workflow fixtures |
| Future-data/current-label perturbations | Earlier decisions unchanged; current label changes leave current positions unchanged |
| Availability/schema failures | Late inputs, overlapping/inconsistent labels, duplicates, missing assets, nonfinite inputs, invalid credibility/costs rejected |
| Cost, position, turnover, drift, and equity reconstruction | Independent Python accounting checks passed |
| Fractional tails and degenerate metrics | Checked signed/constant/extreme-tail behavior; zero-outcome R² and cash Sharpe remain undefined |
| CUDA compilation / device tests / compute-sanitizer | **Not run: NVIDIA toolchain/device unavailable** |
| CMake / GitHub workflows | Supplied, **not executed locally** |
| Real-market hypothesis validation | **Not performed; supplied data is synthetic** |

The 2,261 checks are assertion/check evaluations across parameterized numerical and
workflow tests, not 2,261 independently authored test cases. Sanitizer reruns exercise
the same checks and are not added to that count.

## Saved evidence

- `results/verified_cpu/manifest.json`: source/input/executable/output SHA-256 hashes,
  platform, fixed settings, command, data labeling, elapsed time, and completion status.
- `results/verified_cpu/REPORT.md` and `summary.json`: the retained negative/null
  synthetic finding and descriptive paired bootstrap interval.
- `results/verified_cpu/{daily,predictions,positions,folds}.csv`: full research audit trail.
- `results/verified_cpu_benchmark.csv`: 128 assets × 512 candidates × 256 scenarios,
  30 repetitions; CPU median **4.049 ms**, p95 **4.265 ms** on this local run.
- `results/cpu_compiler.txt`: local compiler version.

The CPU timing is one local microbenchmark observation. It is not an optimized
multicore comparison, hardware-independent throughput claim, or GPU speedup. GPU
columns are explicitly `NA`.

## Reproduce the sanitizer checks

```bash
c++ -Iinclude -std=c++17 -O1 -g -fsanitize=address,undefined \
  -fno-omit-frame-pointer src/data.cpp src/model.cpp src/risk.cpp \
  src/research.cpp src/cuda_stub.cpp tests/test_core.cpp -o build/cpu/test_sanitized
build/cpu/test_sanitized

c++ -Iinclude -std=c++17 -O1 -g -fsanitize=address,undefined \
  -fno-omit-frame-pointer src/data.cpp src/model.cpp src/risk.cpp \
  src/research.cpp src/cuda_stub.cpp src/main.cpp -o build/cpu/quantcuda_sanitized
python3 tests/test_workflow.py --binary build/cpu/quantcuda_sanitized
```

Run `make all` first to create the build directory. GPU validation commands and the
evidence required before a performance claim are in `docs/BENCHMARKS.md`.
