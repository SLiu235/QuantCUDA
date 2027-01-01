"""Offline integration fixture; artificial features/returns, never market evidence."""
import argparse
import csv
import math
import random
from pathlib import Path

HEADER = ["decision_ts", "feature_available_ts", "label_end_ts", "ticker",
          "momentum", "sentiment", "credibility", "volatility", "forward_return", "half_spread"]


def generate(path, days=400, assets=24, seed=42):
    if days < 1 or assets < 2:
        raise ValueError("need positive days and at least two assets")
    rng = random.Random(seed)
    history = [[] for _ in range(assets)]
    sentiment = [0.0] * assets
    volatility_state = 0.0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(HEADER)
        for d in range(days):
            # Synthetic sessions at one-day intervals, not an exchange calendar.
            decision = 1_600_000_000 + d * 86400
            volatility_state = 0.94 * volatility_state + rng.gauss(0, 0.08)
            market_shock = rng.gauss(0, 1)
            sector_shock = [rng.gauss(0, 1) for _ in range(4)]
            for a in range(assets):
                sigma = 0.012 * math.exp(volatility_state + (a % 4) * 0.08)
                past = history[a][-20:]
                momentum = sum(past) / (sigma * math.sqrt(max(1, len(past))))
                sentiment[a] = 0.65 * sentiment[a] + rng.gauss(0, 0.5)
                credibility = rng.uniform(0.15, 0.95)
                normalized_alpha = (0.06 * math.tanh(momentum)
                                    + 0.12 * sentiment[a] * credibility
                                    + 0.04 * math.tanh(sentiment[a]) * math.tanh(momentum))
                # Occasional joint downside shock makes Gaussian risk insufficient.
                shock = (0.40 * market_shock + 0.25 * sector_shock[a % 4]
                         + math.sqrt(1 - 0.40**2 - 0.25**2) * rng.gauss(0, 1))
                if d % 97 == 71:
                    shock -= 2.5
                realized = sigma * (normalized_alpha + shock)
                out.writerow([decision, decision - 1, decision + 86400, f"SYN{a:03}",
                              momentum, sentiment[a], credibility, sigma, realized, 0.0002])
                history[a].append(realized)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/demo_panel.csv")
    parser.add_argument("--days", type=int, default=400)
    parser.add_argument("--assets", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.output, args.days, args.assets, args.seed)
