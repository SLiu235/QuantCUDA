# QuantCUDA

**Credibility-aware neural return forecasting and GPU portfolio tail-risk research.**

QuantCUDA asks whether the credibility of financial information improves portfolio
decisions after trading costs and downside risk—and whether custom CUDA kernels can
make those decisions economical to evaluate at research scale.

It is a C++17 research implementation with a trained neural model, explicit baseline
comparisons, held-out residual scenarios, constrained portfolio candidate search,
and custom CUDA inference and expected-shortfall kernels. Python's standard library
handles fixtures, experiment manifests, and reporting. No Python ML library performs
the core research computation.

**Current evidence:** the CPU pipeline and adversarial tests run on Apple Silicon.
CUDA source, parity tests, and a GPU workflow are supplied but have **not** been
compiled or executed on NVIDIA hardware in this environment. The included experiment
is synthetic and does not establish alpha. Its credibility ablation interval includes
zero. No GPU speedup or real-market performance is claimed.

## How this completes the existing portfolio

| Existing project | Its research contribution | Connection to QuantCUDA |
|---|---|---|
| `QuantPipeline` | Momentum + filing sentiment and walk-forward return forecasts | Factor inputs and a linear baseline for nonlinear return prediction |
| `QuantKG` / SignalGraph | Sender credibility and Bayesian interpretation of financial information | Sentiment × credibility interaction; a controlled no-credibility ablation |
| `QuantTimeLearn` | LSTM/Transformer volatility forecasts and risk-scaled sizing | Ex-ante volatility conditions return targets, scenario scale, and portfolio weights |
| `sentiment_pipeline` | Aggregated AI sentiment from tracked companies and people | Point-in-time sentiment features with explicit availability timestamps |
| **QuantCUDA** | Native numerical computing and decisions under joint uncertainty | Tests whether these signals survive risk, implementation costs, and reproducible evaluation |

These are integration boundaries, not automatic imports. Existing projects use
different universes, horizons, and availability conventions. The engine accepts a
validated common panel; [DATA_CONTRACT.md](docs/DATA_CONTRACT.md) explains the mappings
and the information still required from each upstream project.

## Run locally

Requirements: a C++17 compiler, Make, and Python 3.9+. The CPU build has no external
library dependencies. Run these commands from this directory:

```bash
make test
make demo
# Outputs: results/demo/REPORT.md, summary.json, manifest.json, and auditable CSVs
```

Experiment output directories must be new or empty. To repeat a run without replacing
its evidence:

```bash
python3 scripts/run_experiment.py --binary build/cpu/quantcuda \
  --demo --seed 42 --output results/demo_repeat
```

To use an external panel:

```bash
python3 scripts/run_experiment.py --binary build/cpu/quantcuda \
  --input /absolute/path/to/panel.csv --output results/external_01 \
  --data-note "Describe data source, universe, timestamps, and upstream model vintages"
```

The runner hashes inputs, source files, executable, and output artifacts. External
data is labeled `external_unverified`; supplying a CSV does not establish provenance.

## CUDA build and verification

On a Linux host with an NVIDIA GPU, compatible driver, CUDA toolkit, and host compiler:

```bash
make CUDA=1 test-gpu
build/cuda/quantcuda benchmark --backend cuda \
  --assets 128 --candidates 512 --scenarios 256 --repeats 30
python3 scripts/run_experiment.py --binary build/cuda/quantcuda \
  --backend cuda --demo --output results/gpu_demo
```

An explicitly requested CUDA backend fails if unavailable; it never silently runs CPU.
The CPU and CUDA executables live in separate build directories. CMake is also supplied:

```bash
cmake -S . -B build/cmake -DCMAKE_BUILD_TYPE=Release -DQUANTCUDA_ENABLE_CUDA=ON
cmake --build build/cmake --parallel
ctest --test-dir build/cmake --output-on-failure
```

See [BENCHMARKS.md](docs/BENCHMARKS.md) for correctness gates, sanitizer commands,
profiling, timing boundaries, and fair comparison requirements. CMake and GitHub
workflows are provided; they were not executed locally.

## What is implemented

1. **A research question with a falsifiable ablation.** The full model receives source
   credibility and credibility-weighted sentiment; the matching neural ablation
   removes both channels. Momentum and ridge models provide simpler baselines.
2. **Native neural training.** A 5→16→1 tanh network is trained in C++ with squared-error
   loss and L2 regularization on volatility-normalized forward returns. Training runs
   on CPU; CUDA implements inference. All models use the same frozen fold boundaries.
3. **Held-out distribution construction.** Joint calibration-day residuals preserve
   cross-asset dependence when resampled. Common sampled days reduce Monte Carlo
   noise between model comparisons. These are conditional bootstrap scenarios, not
   independently generated Gaussian shocks or a trained generative model.
4. **Cost- and tail-risk-aware decisions.** Search a finite exposure/adjustment grid
   under position, gross exposure, and turnover caps. Score net scenario mean minus
   a downside-risk penalty. Charge spread and quadratic trade costs on drift-adjusted
   weight changes. Record positions and compound equity from one-period net returns.
5. **Custom CUDA numerical work.** Coalesced structure-of-arrays reads, fused portfolio
   P&L computation, shared-memory reduction and bitonic sorting, fractional empirical
   expected shortfall, FP64 arithmetic, RAII device memory, and CUDA-event timing.
6. **Reviewable evidence.** Determinism checks; future-data perturbation tests;
   malformed/late-input rejection; independent portfolio accounting checks; CPU/GPU
   parity tests; fold, prediction, position, cost, and result artifacts.

The project intentionally exposes limits: the GPU kernel supports 2–1,024 scenarios;
the candidate search is not a global optimizer; neural training is small and CPU-based;
the research horizon is one non-overlapping period; no live execution is included.

## Verified first experiment

The saved [report](results/verified_cpu/REPORT.md) uses 400 artificial sessions,
24 synthetic assets, and 240 out-of-sample sessions. Configuration was held fixed;
results were retained without searching for a favorable seed.

| Model | Net Sharpe, 252-session scaling | Cumulative net return |
|---|---:|---:|
| Momentum-only forecast + risk policy | undefined; stays in cash | 0.00% |
| Ridge + risk policy | −1.498 | −4.77% |
| Neural model without credibility | −0.398 | −0.91% |
| Neural model with credibility | −0.978 | −2.05% |

The full-minus-ablation mean return is **−0.483 bp/session**; its paired 95% moving-block
bootstrap interval is approximately **[−1.784, +0.638] bp/session**. The current fixture
therefore provides no reliable evidence for the economic hypothesis. All forecast R²
values relative to zero are negative. The momentum policy's cash allocation is a
decision outcome, not a positive performance result. A useful follow-up is to separate
forecast quality, scenario error, and turnover effects on a preregistered experiment.

## Research and application materials

- [RESEARCH.md](docs/RESEARCH.md): hypothesis, equations, temporal protocol, limitations,
  and the experiments required before an external performance claim.
- [DATA_CONTRACT.md](docs/DATA_CONTRACT.md): point-in-time schema and project mappings.
- [BENCHMARKS.md](docs/BENCHMARKS.md): GPU design, profiling questions, and benchmark protocol.
- [PORTFOLIO.md](docs/PORTFOLIO.md): accurate application description, interview walkthrough,
  and milestones that would make this a stronger quant research submission.
- [VALIDATION.md](docs/VALIDATION.md): local checks and unresolved hardware validation.

The strongest application story is the complete chain: an economic hypothesis,
an explicit model, a numerical implementation, adversarial validation, and an honest
account of where the evidence fails. Completing the real-data and NVIDIA validation
milestones is necessary before presenting this as a validated GPU quant research result.
