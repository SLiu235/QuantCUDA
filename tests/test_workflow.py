"""Adversarial point-in-time, portfolio accounting, determinism and backend checks."""
import argparse
import csv
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from generate_demo import generate, HEADER
from analyze import analyze, paired_interval


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=HEADER)
        out.writeheader()
        out.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--backend", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    binary = str(args.binary.resolve())
    checks = 0
    def require(value, reason):
        nonlocal checks
        checks += 1
        if not value:
            raise AssertionError(reason)

    with tempfile.TemporaryDirectory(prefix="quantcuda-tests-") as tmp:
        root = Path(tmp)
        panel = generate(root / "panel.csv", days=48, assets=8)
        def run(input_path, output, backend=args.backend, ok=True):
            process = subprocess.run([binary, "run", "--input", str(input_path), "--output", str(output),
                                      "--train", "16", "--calibration", "8", "--refit", "8", "--epochs", "12",
                                      "--scenarios", "31", "--backend", backend], capture_output=True, text=True)
            require((process.returncode == 0) == ok, process.stderr)
        run(panel, root / "base")
        run(panel, root / "repeat")
        for file in ["daily.csv", "predictions.csv", "positions.csv", "folds.csv"]:
            require((root / "base" / file).read_bytes() == (root / "repeat" / file).read_bytes(), "nondeterministic artifacts")
        original = read(panel)
        changed = [dict(r) for r in original]
        cutoff = int(original[32 * 8]["decision_ts"])
        for row in changed:
            if int(row["decision_ts"]) >= cutoff:
                row["forward_return"] = str(-float(row["forward_return"]) + 0.002)
                row["sentiment"] = str(float(row["sentiment"]) + 100)
        write(root / "future.csv", changed)
        run(root / "future.csv", root / "changed")
        for file in ["daily.csv", "predictions.csv", "positions.csv"]:
            a = [r for r in read(root / "base" / file) if int(r["decision_ts"]) < cutoff]
            b = [r for r in read(root / "changed" / file) if int(r["decision_ts"]) < cutoff]
            require(a == b, "future observations changed earlier decisions")
        # Change the current outcome, and verify current forecasts and positions stay fixed.
        changed = [dict(r) for r in original]
        current = int(original[24 * 8]["decision_ts"])
        for row in changed:
            if int(row["decision_ts"]) == current:
                row["forward_return"] = "0.02"
        write(root / "current.csv", changed)
        run(root / "current.csv", root / "current")
        a = [r for r in read(root / "base" / "positions.csv") if int(r["decision_ts"]) == current]
        b = [r for r in read(root / "current" / "positions.csv") if int(r["decision_ts"]) == current]
        require(a == b, "current labels leaked into position selection")
        for field, value in [("feature_available_ts", str(current + 1)), ("volatility", "0"),
                             ("sentiment", "nan"), ("label_end_ts", str(current + 172800)),
                             ("credibility", "1.1"), ("half_spread", "-0.01")]:
            bad = [dict(r) for r in original]
            bad[24 * 8][field] = value
            write(root / "bad.csv", bad)
            run(root / "bad.csv", root / "bad", ok=False)
        write(root / "bad.csv", original + [original[0]])
        run(root / "bad.csv", root / "bad", ok=False)
        write(root / "bad.csv", original[1:])
        run(root / "bad.csv", root / "bad", ok=False)
        require(paired_interval([0.0] * 30) == [0.0, 0.0], "constant bootstrap mismatch")
        require(paired_interval([0.0] * 10) is None, "undersized bootstrap accepted")
        zero = [dict(row, forward_return="0") for row in original]
        write(root / "zero.csv", zero)
        run(root / "zero.csv", root / "zero")
        zero_summary = analyze(root / "zero")
        require(all(m["forecast_r2_vs_zero"] is None for m in zero_summary["models"].values()),
                "zero-return R2 should be undefined")
        positions = read(root / "base" / "positions.csv")
        daily = read(root / "base" / "daily.csv")
        equity, prior = {}, {}
        source = {(r["decision_ts"], r["ticker"]): r for r in original}
        for day in daily:
            model, date = day["model"], day["decision_ts"]
            equity[model] = equity.get(model, 1.0) * (1 + float(day["net_return"]))
            require(math.isclose(equity[model], float(day["equity"]), abs_tol=1e-12), "compounding mismatch")
            rows = [r for r in positions if r["model"] == model and r["decision_ts"] == date]
            cost = realized = gross = turnover = 0.0
            for row in rows:
                ticker = row["ticker"]
                w, prev = float(row["target_weight"]), float(row["pretrade_weight"])
                require(math.isclose(prev, prior.get((model, ticker), 0), abs_tol=1e-12), "weight drift mismatch")
                data = source[date, ticker]
                trade = abs(w - prev)
                cost += float(data["half_spread"]) * trade + 0.001 * trade**2
                realized += w * float(data["forward_return"])
                gross += abs(w)
                turnover += trade
                require(abs(w) <= 0.15 + 1e-10, "position cap exceeded")
                prior[model, ticker] = w * (1 + float(data["forward_return"])) / (1 + float(day["net_return"]))
            require(math.isclose(cost, float(day["cost"]), abs_tol=1e-12), "cost mismatch")
            require(math.isclose(realized - cost, float(day["net_return"]), abs_tol=1e-12), "realized P&L mismatch")
            require(gross <= 1 + 1e-10 and turnover <= 0.5 + 1e-10, "portfolio cap exceeded")
        if args.backend == "cuda":
            run(panel, root / "cpu", backend="cpu")
            for file, columns in [("daily.csv", ["net_return", "predicted_cvar"]),
                                  ("predictions.csv", ["prediction"]), ("positions.csv", ["target_weight"])]:
                cpu, gpu = read(root / "cpu" / file), read(root / "base" / file)
                require(len(cpu) == len(gpu), "backend row count mismatch")
                for a, b in zip(cpu, gpu):
                    for column in columns:
                        require(math.isclose(float(a[column]), float(b[column]), abs_tol=1e-8, rel_tol=1e-8), "backend workflow mismatch")
    print(f"{checks} workflow checks passed ({args.backend})")


if __name__ == "__main__":
    main()
