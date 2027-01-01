# Research protocol: from credible information to a portfolio decision

## Question and proposed contribution

Does financial-source credibility contribute information beyond sentiment and momentum
that improves net, risk-aware portfolio decisions out of sample? Does accelerating
joint scenario evaluation reduce end-to-end decision time at useful batch sizes?

These are separate hypotheses. A faster kernel does not establish better forecasts;
a higher backtest Sharpe does not establish computational efficiency. The project
tests an integrated pipeline connecting SignalGraph's source interpretation,
QuantPipeline's factors, and QuantTimeLearn's conditional risk scale. The novelty claim
is a portfolio research integration to be evaluated, not a claim of a new neural
architecture, new CVaR theory, or a publication-level contribution already established.

Nonlinear predictor interactions motivate a neural comparator alongside linear models;
they do not guarantee gains in this dataset. See Gu, Kelly, and Xiu,
[Empirical Asset Pricing via Machine Learning](https://www.nber.org/papers/w25398).
Expected shortfall uses the empirical tail-risk formulation associated with Rockafellar
and Uryasev, [Optimization of Conditional Value-at-Risk](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf).

## Models and targets

For asset i at decision t, available features are momentum m, sentiment s, credibility
c ∈ [0,1], and ex-ante one-period volatility σ > 0. The full feature vector is

`x[i,t] = [m, s, s*c, c, log(σ)]`.

Fit feature means and population standard deviations on training rows only. Constant
features receive a standard-deviation floor of 1e-8. Apply this frozen scaler to all
calibration/test rows, clipping standardized features to [−8,8]. The target is
`y = realized_forward_return / σ`. Forecast return is `μ = σ * f(x)`.

| Arm | Estimator | Purpose |
|---|---|---|
| momentum | Ridge regression using momentum and intercept only | Simple trained factor comparator |
| ridge | Ridge regression using all five features | Tests whether nonlinear learning adds value beyond engineered interactions |
| mlp_no_cred | 5→16→1 tanh neural network on `[m,s,s,0,log(σ)]` | Same parameter count; removes both credibility channels |
| mlp_full | Identical network on the full features | Credibility hypothesis |

The repeated sentiment column in the ablation keeps input dimensions equal, but does
change its effective parameterization and regularization. This is a limitation; add
constant-channel and shuffled-credibility controls in the confirmatory experiment.
Momentum is a trained return forecast, not a canonical rank-weighted momentum strategy.

The neural model has 113 trainable parameters: 80 input weights, 16 hidden biases,
16 output weights, and one output bias. Full-batch gradient descent uses 80 epochs,
`lr(epoch)=0.03/(1+0.01*epoch)`, weight L2 coefficient 0.002, unpenalized biases,
and fixed seeded initialization. Ridge solves penalized normal equations with pivoting
and penalty 10, with an unpenalized intercept. Fixed settings are a starting protocol,
not optimized or proven choices. The neural model predicts conditional mean only;
uncertainty comes from held-out residual resampling.

## Time and information discipline

Each 32-session outer evaluation block uses the immediately preceding 32 sessions for
residual calibration and the preceding 128 sessions for training:

`[128 train] → [32 calibration] → [up to 32 evaluation] → roll 32`.

At each refit:

- Training labels must be realized by calibration start.
- Calibration labels must be realized by evaluation start.
- Every input's availability timestamp must be no later than its decision timestamp.
- Every label interval ends by the next decision, so return periods cannot overlap.
- Scaling and model fitting use training rows only; calibration does not update weights.
- Model parameters and residual distribution stay frozen inside the evaluation block.
  New test features affect the current forecast, and realized past P&L affects weights.

Equality at a label boundary assumes that the closing outcome is available before the
next decision executes. Data needing processing latency must use later decision times.
This is a sequential train/calibration/test protocol, **not combinatorial purged CV**.
It rejects overlapping labels rather than claiming to support general multi-horizon
purging. Later folds may reuse earlier test observations after they become historical;
this is normal walk-forward behavior.

Availability validation only checks the supplied metadata. It cannot detect an upstream
forecast trained on future data, a retrospectively assigned credibility score, or a
timestamp that has been fabricated. Upstream training vintages and source records must
be audited separately.

## Joint scenarios and risk

For each calibration day u, compute asset residuals

`e[i,u] = (r[i,u] - μ[i,u]) / σ[i,u]`.

Sample an entire calibration-day vector, using the same day index for every asset and
every model. Center residuals by each asset's calibration mean. Current scenarios are

`R[i,s] = μ[i,t] + σ[i,t] * (e[i,u_s] - mean_calibration(e[i]))`.

This preserves observed cross-asset residual dependence at a single horizon. It does
not preserve multi-day serial dependence, estimate a changing covariance beyond the
volatility scale, or create new tail observations. **256 resamples of 32 calibration
days still contain only 32 distinct underlying observations.** A 95% tail estimate
from that window is noisy. Stress windows, larger calibration samples, and a residual
volatility model are prerequisites for stronger risk claims. Centering intentionally
removes calibration mean bias; that choice itself needs a comparison experiment.

For candidate weights w and drifted pretrade weights w_prev, scenario P&L is

`P_s(w) = Σ_i w_i R[i,s] - C(w,w_prev)`

`C = Σ_i half_spread_i * |Δw_i| + 0.001 * (Δw_i)^2`.

Sort P&L ascending. Let `q=(1-confidence)*S`, `k=floor(q)`, and `f=q-k`.
Empirical CVaR/expected shortfall is

`ES = -(Σ_{j=0}^{k-1} P_(j) + f*P_(k)) / q`.

This fractional weighting handles arbitrary scenario counts and tail probabilities,
including fewer than one observation's tail mass. ES can be negative when all tail
outcomes are profitable. The policy score uses

`score(w) = mean_s P_s(w) - 0.15 * max(ES(w), 0)`.

The clipped penalty means this is not exactly an unconstrained mean-minus-CVaR objective.
Costs are included once in scenario P&L, and once in realized P&L; they are not subtracted
again from the risk score outside P&L.

## Portfolio and accounting

Compute a signal direction from `μ/σ²`, remove its cross-sectional mean, scale to a
gross exposure budget, then cap positions. Clipping may introduce net exposure;
**dollar neutrality, sector neutrality, and beta neutrality are not enforced**.
Create 17 exposure scales × 3 adjustment fractions, plus a hold candidate when feasible.
Candidates must satisfy absolute per-asset weights ≤0.15, gross exposure ≤1, and
one-way summed absolute weight change ≤0.5. Grid duplicates are harmless and ties
favor the earliest candidate, including hold.

This selects the best admissible candidate under estimated scenario utility. It is
not a global CVaR optimizer and does not guarantee the continuous optimum. If drift
leaves no admissible candidate, the run fails with an explicit constraint error.

Realized equity and next pretrade weights are

`equity_next = equity * (1 + Σ_i w_i*r_i - C)`

`w_prev_next[i] = w_i*(1+r_i) / (1+Σ_i w_i*r_i-C)`.

Cash is implicit. Costs are charged against portfolio equity; the weights above assume
position notional at the pre-cost equity basis. Nonfinite P&L or a one-period net return
≤−100% aborts. Drawdown starts from the initial equity of 1, so an immediate loss is
counted. Holdings at the final observation are marked to market with no forced terminal
liquidation. Borrow costs, financing, commissions beyond the stated spread/impact,
partial fills, taxes, corporate actions, latency, ADV participation, and AUM-sensitive
market impact are not modeled. Quadratic weight-change cost is a sensitivity proxy,
not an empirically calibrated execution model or capacity estimate.

## What the current evaluation supports

Reports include return RMSE, R² relative to a zero forecast, cumulative net return,
Sharpe with explicitly assumed annualization and zero cash rate, maximum drawdown,
turnover, costs, and gross exposure. The neural credibility contrast uses date-paired
net returns and a 2,000-replicate moving-block bootstrap with block length 10.
This is a descriptive percentile interval, not a selection-adjusted significance test.

The supplied synthetic data has artificial momentum/sentiment/credibility structure,
correlated residuals, occasional joint negative shocks, and a volatility scale supplied
directly by the simulator. That scale is privileged synthetic information; it is not
an out-of-sample QuantTimeLearn forecast. Synthetic sessions do not follow an exchange
calendar. The input generator is a software fixture, not a model of 23/5 market dynamics.
Results cannot establish a genuine credibility premium, tradable alpha, future trading
hours, capacity, or production readiness.

## Confirmatory research plan and acceptance gates

1. **Data gate:** obtain point-in-time prices, historical membership/delistings, quote
   spreads, and first-seen source timestamps. Export out-of-sample sentiment,
   credibility, and volatility with training-cutoff metadata. Freeze the universe
   policy and one-period horizon before evaluation. Do not silently fill missing scores.
2. **Forecast gate:** add canonical momentum, elastic net, gradient-boosted trees,
   zero-return, sentiment-only, shuffled-credibility, and constant-credibility controls.
   Compare rank IC, forecast loss, calibration, and stability by time and liquidity.
3. **Decision gate:** compare EWMA versus neural volatility at a matched forecast
   horizon; no-risk and constant-exposure controls; 0.5×/1×/2× spread/impact;
   borrowing/funding; turnover constraints; held-out stress periods. Report the
   prediction-to-portfolio link even if return prediction improves and P&L worsens.
4. **Inference gate:** use nested chronological validation for hyperparameters and an
   untouched final holdout. Log every tested variant, seed, feature family, and cost
   assumption. Choose block length from dependence diagnostics; assess sensitivity.
   Correct comparisons for repeated selection or clearly label exploratory findings.
5. **Systems gate:** pass CPU/GPU parity and compute-sanitizer, benchmark across batch
   sizes and hardware, include transfers and allocation, and compare against optimized
   multicore CPU and a library GPU implementation before claiming a custom-kernel gain.
6. **Submission gate:** publish a concise paper with failed hypotheses, complete
   reproducibility instructions, raw artifacts, hardware metadata, profiler evidence,
   and a bounded statement of the contribution. A null financial result is acceptable;
   unsupported performance claims are not.
