"""Run real experiments, then derive samples, benchmark and report evidence."""

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from bigram import run_baseline
from train import LOG_COLUMNS, train


def failure_recorded(root, config):
    """Retain a terminal failed run when the Colab session is restarted."""
    summary, trajectory = Path(root) / "runs.csv", Path(root) / f'logs/{config["run_id"]}.csv'
    if not summary.exists() or not trajectory.exists():
        return False
    with summary.open(newline="", encoding="utf-8") as stream:
        row = next((r for r in csv.DictReader(stream) if r["run_id"] == config["run_id"]), None)
    if row is None or any(str(config[k]) != row[k] for k in config if k in row):
        return False
    with trajectory.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return bool(rows) and not math.isfinite(float(rows[-1]["train_loss"])) and not math.isfinite(float(row["final_train_loss"]))


def header_only_run(root, run_id):
    """A disconnect before the first evaluation leaves only a CSV header."""
    root = Path(root)
    path = root / f"logs/{run_id}.csv"
    if not path.exists() or any((root / f"checkpoints/{run_id}_{kind}.pt").exists() for kind in ["last", "best"]):
        return False
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames == LOG_COLUMNS and next(reader, None) is None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. In Colab select Runtime > Change runtime type > T4 GPU.")
    run_baseline(ROOT)
    failed = []
    for run_id in ["S", "M", "L", "A1", "A2", "A3", "A4", "A5"]:
        config = json.loads((ROOT / f"configs/{run_id}.json").read_text(encoding="utf-8"))
        if failure_recorded(ROOT, config):
            print(f"{run_id}: retaining the recorded failed run", flush=True)
            failed.append(run_id)
            continue
        checkpoint = ROOT / f"checkpoints/{run_id}_last.pt"
        try:
            train(config, ROOT, args.device, resume=checkpoint.exists(), overwrite=header_only_run(ROOT, run_id))
        except FloatingPointError as exc:
            print(str(exc), flush=True)
            failed.append(run_id)
    subprocess.run([sys.executable, str(ROOT / "tools/build_artifacts.py"), "--device", args.device],
                   cwd=ROOT, check=True)
    print("Experiments finished. Review report.pdf and ai_disclosure.md before submission.", flush=True)
    if failed:
        print("Diverged runs retained: " + ", ".join(failed), flush=True)


if __name__ == "__main__":
    main()

