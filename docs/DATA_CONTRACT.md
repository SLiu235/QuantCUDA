# Common panel and upstream integration

The C++ engine reads unquoted, comma-separated CSV with this exact header:

```csv
decision_ts,feature_available_ts,label_end_ts,ticker,momentum,sentiment,credibility,volatility,forward_return,half_spread
```

One row describes one asset at one decision. Timestamps are nonnegative integer Unix
seconds in UTC. All numerical values must be finite; column order is strict.

| Field | Meaning and unit |
|---|---|
| decision_ts | Time the completed features are used for a portfolio decision |
| feature_available_ts | Maximum availability time of **all** feature values in this row, including source processing and model inference |
| label_end_ts | Time the one-period forward simple return is fully realized |
| ticker | Stable asset identifier within this fixture; no commas or CSV quoting |
| momentum | A scalar momentum feature known at the decision; definition must be frozen and documented |
| sentiment | Scalar sentiment known at the decision; no claim that its magnitude is a return |
| credibility | Source credibility in [0,1], not multiplied into sentiment by the exporter |
| volatility | Strictly positive, **one-period return standard deviation**, in decimal return units |
| forward_return | Simple asset return over the declared label interval, ≥−1, in decimal units; used only after realization |
| half_spread | Nonnegative one-way half-spread in decimal return units (2 bp = 0.0002) |

The parser sorts by decision time and asset identifier. Every decision must contain
the same asset set, no duplicates, and a common label end. Labels must end no later
than the next decision. A changing universe is explicitly unsupported in this version;
build a documented fixed research cohort, and do not describe it as survivorship-free.
Missing rows are rejected instead of silently forward-filled or dropped.

## The temporal join rule

For each asset/decision, join each feature from the most recent source row with
`available_at <= decision_ts`. Join on **availability**, not the period a filing
describes or the date a transcript discusses. Apply a declared maximum staleness for
each source. `feature_available_ts` is the maximum of those joined availability times.

Upstream files must also retain original source IDs, first-seen timestamps, model
training cutoffs, feature code version, and vintage information in an external export
manifest. The compact C++ CSV stores the maximum timestamp only; it does not replace
a per-source provenance ledger or prove the truth of supplied timestamps.

Never convert a monthly forward-return prediction into a daily label by renaming it.
Never forward-fill realized future volatility as an ex-ante forecast. Never use a
post-event credibility posterior to score the event before it occurred.

## Mapping from the existing projects

| Project / inspected source | Available concept | Required export work |
|---|---|---|
| `QuantPipeline/quant_factor_pipeline/model/signals.py` | `date,ticker,signal`, derived from `pred`; factor momentum is computed earlier in `features/` | Export the actual momentum feature if using the momentum column. A model signal is an additional alpha input, not automatically momentum. Establish execution and label times; the existing strategy is monthly. |
| `sentiment_pipeline/predict/aggregate.py` | `ticker,net_score,conviction,last_date` | Map `net_score` to sentiment; retain source timestamps and the time the aggregate was computed. `conviction` is not automatically SignalGraph credibility. Day-only `last_date` is insufficient for an intraday availability claim. |
| `QuantKG/quant_signal_game/signaling/` | Per-signal sender credibility and per-company posterior confidence | Choose and document an as-of aggregation of **sender credibility**, map entity IDs to assets, and retain citations. Directional posterior confidence and credibility have different meanings. |
| `QuantTimeLearn/quant_vol_forecast/evaluation/walkforward.py` | Out-of-sample `session_id,model,mean_var` forecasts | Map sessions to actual decision/label timestamps and set `volatility=sqrt(mean_var)` for the matching one-period target; audit upstream train cutoffs and asset coverage. Do not square-root a volatility twice. |

The existing projects do not already provide a mutually compatible, complete,
point-in-time multi-asset panel. No automatic adapter is claimed. In particular,
single-instrument volatility forecasts, monthly equity signals, and day-level news
cannot be joined into a valid daily multi-asset experiment without explicit modeling
and timestamp decisions. The synthetic generator supplies a working fixture while
those exports are built.

## Operating assumptions to declare with external data

Record universe construction and delistings; price adjustment conventions; actual
execution prices; overnight/session boundaries; return horizon; whether volatility
includes gaps; spread source; data license; stale/missing-value policy; and upstream
training windows. Match `--periods-per-year` in the report runner to the declared
sampling frequency. For a 23/5 research extension, provide actual or explicitly
simulated session data; the current fixture makes no claim that such a regime exists
for the selected securities.

Validate this schema first with `build/cpu/quantcuda run`. For shareable experiments,
use `scripts/run_experiment.py`; the raw binary does not itself create a provenance
manifest and will replace its output CSVs at the requested path.
