"""Descriptive OOS metrics and a paired moving-block-bootstrap mean-return interval."""
import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path


def records(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def paired_interval(difference, block=10, repetitions=2000, seed=314):
    """Noncircular overlapping blocks; report a percentile CI, not a selection-adjusted test."""
    n = len(difference)
    if n < 2 * block:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(repetitions):
        sample = []
        while len(sample) < n:
            start = rng.randrange(n - block + 1)
            sample.extend(difference[start:start + block])
        means.append(statistics.mean(sample[:n]))
    means.sort()
    return [means[int(0.025 * repetitions)], means[min(repetitions - 1, int(0.975 * repetitions))]]


def analyze(directory, periods_per_year=252):
    directory = Path(directory)
    daily = records(directory / "daily.csv")
    predictions = records(directory / "predictions.csv")
    models = sorted({row["model"] for row in daily})
    summary = {}
    by_model = {}
    for model in models:
        rows = [r for r in daily if r["model"] == model]
        values = [float(r["net_return"]) for r in rows]
        by_model[model] = {r["decision_ts"]: float(r["net_return"]) for r in rows}
        mean = statistics.mean(values)
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        peak = 1.0
        drawdown = 0.0
        for row in rows:
            equity = float(row["equity"])
            peak = max(peak, equity)
            drawdown = min(drawdown, equity / peak - 1.0)
        forecasts = [r for r in predictions if r["model"] == model]
        mse = statistics.mean((float(r["prediction"]) - float(r["realized"]))**2 for r in forecasts)
        baseline_mse = statistics.mean(float(r["realized"])**2 for r in forecasts)
        summary[model] = {
            "oos_sessions": len(rows), "mean_net_return": mean,
            "net_sharpe_zero_cash_rate": math.sqrt(periods_per_year) * mean / std if std > 0 else None,
            "compounded_return": float(rows[-1]["equity"]) - 1,
            "max_drawdown": drawdown, "mean_daily_turnover": statistics.mean(float(r["turnover"]) for r in rows),
            "mean_gross_exposure": statistics.mean(float(r["gross_exposure"]) for r in rows),
            "total_cost_return_units": sum(float(r["cost"]) for r in rows),
            "forecast_rmse": math.sqrt(mse),
            "forecast_r2_vs_zero": 1 - mse / baseline_mse if baseline_mse > 0 else None,
        }
    # Dates must align; never silently compare different subsets.
    full, ablation = by_model["mlp_full"], by_model["mlp_no_cred"]
    if full.keys() != ablation.keys():
        raise ValueError("unpaired model outcomes")
    difference = [full[d] - ablation[d] for d in sorted(full, key=int)]
    comparisons = {
        "contrast": "mlp_full minus mlp_no_cred, paired net return per session",
        "mean_difference": statistics.mean(difference),
        "percentile_95_interval": paired_interval(difference),
        "block_length": 10, "bootstrap_repetitions": 2000, "bootstrap_seed": 314,
        "interpretation": "Descriptive paired interval; not corrected for model/hyperparameter selection."
    }
    report = {"periods_per_year_assumption": periods_per_year, "models": summary, "credibility_ablation": comparisons}
    (directory / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = ["# QuantCUDA experiment", "", "Data provenance is recorded in manifest.json. Synthetic runs establish software behavior only.", "",
             "| Model | Net Sharpe* | Total return | Max drawdown | Daily turnover | Forecast R² vs zero |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, metrics in summary.items():
        sharpe = metrics["net_sharpe_zero_cash_rate"]
        sharpe_text = f"{sharpe:.3f}" if sharpe is not None else "undefined"
        r2 = metrics["forecast_r2_vs_zero"]
        r2_text = f"{r2:.4f}" if r2 is not None else "undefined"
        lines.append(f"| {name} | {sharpe_text} | {metrics['compounded_return']:.2%} | {metrics['max_drawdown']:.2%} | {metrics['mean_daily_turnover']:.3f} | {r2_text} |")
    lines += ["", f"*Annualized using {periods_per_year} sessions/year and zero cash return. Cash has zero P&L and undefined Sharpe.", "",
              f"Credibility ablation mean difference: {comparisons['mean_difference'] * 10000:.4f} bp/session.",
              f"Paired moving-block-bootstrap 95% interval (return units): {comparisons['percentile_95_interval']}.", "",
              "The interval is descriptive. It does not establish real-market alpha or account for repeated strategy selection.", "",
              "Trading assumptions: one-period returns, immediate execution at the stated spread, quadratic weight-change cost, zero borrow/funding and no final liquidation. See docs/RESEARCH.md."]
    (directory / "REPORT.md").write_text("\n".join(lines) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--periods-per-year", type=int, default=252)
    args = parser.parse_args()
    analyze(args.directory, args.periods_per_year)
