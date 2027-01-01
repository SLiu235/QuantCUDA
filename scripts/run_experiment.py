"""Run an auditable, dependency-free experiment with input/source/binary hashes."""
import argparse
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from analyze import analyze
from generate_demo import generate

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="build/cpu/quantcuda")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--input", type=Path)
    parser.add_argument("--data-note", default="User-supplied panel; provenance requires independent review.")
    parser.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--periods-per-year", type=int, default=252)
    args = parser.parse_args()
    if args.periods_per_year < 1 or args.seed < 0:
        parser.error("positive annualization and nonnegative seed required")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("output directory is nonempty; use a new directory to preserve the audit trail")
    output.mkdir(parents=True, exist_ok=True)
    binary = Path(args.binary).resolve()
    panel = generate(output / "panel.csv", seed=args.seed) if args.demo else args.input.resolve()
    command = [str(binary), "run", "--input", str(panel), "--output", str(output),
               "--backend", args.backend, "--seed", str(args.seed)]
    sources = sorted(p for folder in ["src", "include", "scripts", "tests"] for p in (ROOT / folder).rglob("*")
                     if p.suffix in {".cpp", ".cu", ".hpp", ".py"})
    sources += [ROOT / "Makefile", ROOT / "CMakeLists.txt"]
    manifest = {
        "status": "running", "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_kind": "synthetic" if args.demo else "external_unverified",
        "data_note": "Artificial conditional-scale fixture; no market observations." if args.demo else args.data_note,
        "input_path": str(panel), "input_sha256": digest(panel), "binary_sha256": digest(binary),
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sources},
        "command": command, "platform": platform.platform(), "python": platform.python_version(),
        "backend": args.backend, "seed": args.seed, "periods_per_year": args.periods_per_year,
        "gpu_status": "requested; execution must succeed" if args.backend == "cuda" else "not exercised",
        "fixed_settings": {"train_sessions": 128, "calibration_sessions": 32, "refit_sessions": 32,
                           "epochs": 80, "scenarios": 256, "confidence": 0.95, "risk_aversion": 0.15,
                           "quadratic_impact": 0.001, "position_cap": 0.15, "gross_cap": 1.0, "turnover_cap": 0.5},
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    start = time.perf_counter()
    try:
        run = subprocess.run(command, capture_output=True, text=True, check=True)
        (output / "run.log").write_text(run.stdout + run.stderr)
        analyze(output, args.periods_per_year)
        manifest["status"] = "complete"
        if args.backend == "cuda":
            manifest["gpu_status"] = "executed; run make CUDA=1 test-gpu for parity validation"
        manifest["artifact_sha256"] = {p.name: digest(p) for p in sorted(output.iterdir())
                                        if p.is_file() and p.name != "manifest.json"}
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = str(error)
        if isinstance(error, subprocess.CalledProcessError):
            (output / "run.log").write_text((error.stdout or "") + (error.stderr or ""))
        raise
    finally:
        manifest["elapsed_seconds"] = time.perf_counter() - start
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Experiment complete: {output / 'REPORT.md'}")


if __name__ == "__main__":
    main()
