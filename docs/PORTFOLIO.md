# Application and interview material

## Project entry

**QuantCUDA — Credibility-Aware AI and GPU Portfolio Risk Research**  
C++17 · CUDA C++ · Numerical Methods · Neural Return Forecasting · Walk-Forward Evaluation

Built a native C++ research pipeline testing whether source credibility improves
sentiment-based portfolio decisions after transaction costs and expected shortfall.
Connected the research direction of my factor, financial knowledge-graph, and
volatility-forecasting projects through a common point-in-time data contract.

- Implemented a trained 5→16→1 neural return model, momentum and ridge comparators,
  held-out joint residual scenarios, and constrained exposure/turnover candidate search.
- Wrote CUDA kernels for neural inference and fused portfolio P&L/expected shortfall,
  using coalesced memory access, shared-memory sorting/reduction, FP64 arithmetic,
  and explicit CPU/GPU parity tests.
- Evaluated four model arms over 240 synthetic out-of-sample sessions and retained
  the null credibility result; added future-data perturbation tests, independent
  cost/accounting checks, paired block-bootstrap analysis, and hashed experiment records.

Use “wrote CUDA kernels” accurately at this stage. Do not change it to “validated CUDA
performance,” “achieved X× acceleration,” “generated alpha,” or “production deployment”
until the corresponding experiment is completed. These bullets describe the artifact;
an applicant should claim personal authorship or implementation ownership only to the
extent that it reflects their actual contribution and understanding.

## Sixty-second technical description

“My earlier projects studied financial sentiment, source credibility, and volatility.
I built QuantCUDA to test the missing link: whether those forecasts lead to better
portfolio decisions after costs and tail risk. It trains a small neural model in C++,
compares it against momentum and ridge, and constructs joint scenarios from a separate
historical calibration window. I wrote a CUDA kernel that computes portfolio P&L and
fractional expected shortfall within a block, plus a CPU reference. The current
synthetic experiment did not confirm a credibility benefit. The next evidence gates
are NVIDIA validation and a point-in-time market-data study. The contribution is a
testable bridge between an economic hypothesis and numerical systems engineering.”

## A strong interview walkthrough

| Topic | Demonstration | Question to be ready to answer |
|---|---|---|
| Economic hypothesis | Compare `mlp_full` with `mlp_no_cred` and ridge | Is credibility new information, an interaction feature, or a proxy for coverage? |
| Statistical discipline | Walk through a row of `folds.csv` | Why does calibration need its own historical window? What can timestamps fail to prove? |
| Neural implementation | Explain the tanh gradient and volatility-normalized target | Why such a small model? What does weighting by volatility do to the loss? |
| Numerical correctness | Hand-compute fractional CVaR for four observations | Why is “average losses above VaR” ambiguous with ties and finite samples? |
| CUDA | Trace adjacent threads through the return matrix and bitonic stages | When do shared-memory barriers or FP64 throughput dominate? |
| Portfolio accounting | Reconstruct one day from positions, prices, spread, and weight drift | Why do target-to-target weight changes mismeasure turnover? |
| Negative finding | Show the actual ablation confidence interval | What would falsify the hypothesis, and what would you change without mining the test set? |
| Performance honesty | Separate kernel, transfer, and whole-run times | Could a serial CPU comparison manufacture an impressive speedup? |

## What would distinguish the completed project

**First milestone: validated numerical systems.** Run CUDA parity and compute-sanitizer
on real hardware, profile the kernels, implement one optimization supported by the
profile, and retain raw before/after evidence. Add optimized multicore CPU and library
GPU baselines. Report the batch-size crossover, not just the best speedup.

**Second milestone: credible external research.** Build point-in-time upstream exports,
freeze the universe/horizon and final holdout, and compare the full model to stronger
baselines. Include failures, forecast-versus-portfolio tradeoffs, cost sensitivity,
and an untouched test. A credible negative result can support a strong research
discussion; synthetic profitability cannot substitute for this experiment.

**Third milestone: a concise research submission.** Package a 6–8 page paper, a one-page
experiment card, reproducible commands, a profiler walkthrough, and a short live demo.
Keep every quantitative claim linked to a saved artifact. Position the work as research
engineering at the interface of information quality, uncertainty, and portfolio
decisions. Its value depends on defensible evidence and the applicant's ability to
explain the implementation, not the number of technologies in the title.
