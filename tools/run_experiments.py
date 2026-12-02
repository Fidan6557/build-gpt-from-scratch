"""Run real experiments, then derive samples, benchmark and report evidence."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from bigram import run_baseline
from train import train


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
        checkpoint = ROOT / f"checkpoints/{run_id}_last.pt"
        try:
            train(config, ROOT, args.device, resume=checkpoint.exists())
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

