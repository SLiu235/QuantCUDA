# QuantCUDA experiment

Data provenance is recorded in manifest.json. Synthetic runs establish software behavior only.

| Model | Net Sharpe* | Total return | Max drawdown | Daily turnover | Forecast R² vs zero |
|---|---:|---:|---:|---:|---:|
| mlp_full | -0.978 | -2.05% | -3.13% | 0.098 | -0.0082 |
| mlp_no_cred | -0.398 | -0.91% | -2.19% | 0.066 | -0.0083 |
| momentum | undefined | 0.00% | 0.00% | 0.000 | -0.0032 |
| ridge | -1.498 | -4.77% | -6.45% | 0.205 | -0.0125 |

*Annualized using 252 sessions/year and zero cash return. Cash has zero P&L and undefined Sharpe.

Credibility ablation mean difference: -0.4825 bp/session.
Paired moving-block-bootstrap 95% interval (return units): [-0.00017840173996453725, 6.382338825191804e-05].

The interval is descriptive. It does not establish real-market alpha or account for repeated strategy selection.

Trading assumptions: one-period returns, immediate execution at the stated spread, quadratic weight-change cost, zero borrow/funding and no final liquidation. See docs/RESEARCH.md.
