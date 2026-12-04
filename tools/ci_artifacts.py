"""Export and collect experiments with source, configuration and data checks."""

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from train import LOG_COLUMNS, RUN_COLUMNS, write_run

RUN_IDS = ["S", "M", "L", "A1", "A2", "A3", "A4", "A5"]


def git_head(root):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def read_rows(path, fields):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != fields:
            raise ValueError(f"Unexpected CSV schema: {path}")
        return list(reader)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_result(config, row, logs):
    run_id = config["run_id"]
    if not logs:
        raise ValueError(f"{run_id}: evaluation log is empty")
    for key in RUN_COLUMNS:
        if key not in config:
            continue
        expected = config[key]
        value = row[key] if isinstance(expected, str) else float(row[key])
        if value != expected:
            raise ValueError(f"{run_id}: summary/config mismatch for {key}")
    if int(logs[-1]["step"]) != config["max_steps"] and math.isfinite(float(logs[-1]["train_loss"])):
        raise ValueError(f"{run_id}: training is incomplete")
    steps = [int(r["step"]) for r in logs]
    if steps != sorted(set(steps)):
        raise ValueError(f"{run_id}: duplicate or unordered evaluation steps")
    for item in logs:
        expected_tokens = int(item["step"]) * config["block_size"] * config["batch_size"]
        if int(item["tokens_seen"]) != expected_tokens:
            raise ValueError(f"{run_id}: token count does not match the configuration")
    finite = [float(r["val_loss"]) for r in logs if math.isfinite(float(r["val_loss"]))]
    best = min(finite) if finite else float("inf")
    if not math.isclose(best, float(row["best_val_loss"]), rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"{run_id}: best validation loss does not match the log")
    dim = config["n_embd"]
    expected = 1024 * dim + config["block_size"] * dim + config["n_layer"] * (12 * dim**2 + 4 * dim) + 2 * dim
    if config["ablation"] == "no_position":
        expected -= config["block_size"] * dim
    if int(row["params"]) != expected:
        raise ValueError(f"{run_id}: unique parameter count is incorrect")


def export_run(root, run_id, output):
    root, output = Path(root), Path(output)
    config_path = root / f"configs/{run_id}.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    rows = read_rows(root / "runs.csv", RUN_COLUMNS)
    row = next((r for r in rows if r["run_id"] == run_id), None)
    if row is None:
        raise ValueError(f"{run_id}: no completed or diverged run summary")
    log_path = root / f"logs/{run_id}.csv"
    validate_result(config, row, read_rows(log_path, LOG_COLUMNS))
    output.mkdir(parents=True, exist_ok=True)
    for name in [f"configs/{run_id}.json", f"logs/{run_id}.csv"]:
        target = output / name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(root / name, target)
    write_run(output, row)
    manifest = {"run_id": run_id, "source_commit": git_head(root), "config": config,
                "data_meta": json.loads((root / "data/cache_meta.json").read_text(encoding="utf-8")),
                "tokenizer_sha256": file_hash(root / "tokenizer.json")}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    # Only M/L weights are needed for the required speed benchmark and samples.
    # Optimizer and RNG state remain in the runner's resumable last checkpoint.
    weight_path = root / f"checkpoints/{run_id}_best.pt"
    if run_id in {"M", "L"} and weight_path.exists():
        original = torch.load(weight_path, map_location="cpu", weights_only=False)
        inference = {key: original[key] for key in ["model", "model_config", "step", "best_val_loss", "data_meta", "training_config"]}
        (output / "checkpoints").mkdir(exist_ok=True)
        torch.save(inference, output / f"checkpoints/{run_id}_best.pt")


def collect_runs(root, inputs, run_ids=RUN_IDS):
    root, inputs = Path(root), Path(inputs)
    source_commit = git_head(root)
    meta = json.loads((root / "data/cache_meta.json").read_text(encoding="utf-8"))
    tokenizer_hash = file_hash(root / "tokenizer.json")
    checked = []
    for run_id in run_ids:
        folder = inputs / f"run-{run_id}"
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        config = json.loads((root / f"configs/{run_id}.json").read_text(encoding="utf-8"))
        if manifest["source_commit"] != source_commit or manifest["run_id"] != run_id:
            raise ValueError(f"{run_id}: source commit or run ID does not match")
        if manifest["config"] != config:
            raise ValueError(f"{run_id}: configuration does not match")
        if manifest["data_meta"] != meta or manifest["tokenizer_sha256"] != tokenizer_hash:
            raise ValueError(f"{run_id}: corpus or tokenizer identity does not match")
        rows = read_rows(folder / "runs.csv", RUN_COLUMNS)
        if len(rows) != 1 or rows[0]["run_id"] != run_id:
            raise ValueError(f"{run_id}: expected exactly one run summary")
        validate_result(config, rows[0], read_rows(folder / f"logs/{run_id}.csv", LOG_COLUMNS))
        checked.append((run_id, folder, rows[0]))
    # Verify every bundle before replacing any project result.
    for run_id, folder, row in checked:
        (root / "logs").mkdir(exist_ok=True)
        shutil.copyfile(folder / f"logs/{run_id}.csv", root / f"logs/{run_id}.csv")
        write_run(root, row)
        weights = folder / f"checkpoints/{run_id}_best.pt"
        if weights.exists():
            (root / "checkpoints").mkdir(exist_ok=True)
            shutil.copyfile(weights, root / f"checkpoints/{run_id}_best.pt")
    print(f"Collected {len(checked)} verified run bundles from source {source_commit}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export")
    export.add_argument("--run-id", required=True, choices=RUN_IDS)
    export.add_argument("--output", required=True)
    collect = sub.add_parser("collect")
    collect.add_argument("--inputs", required=True)
    args = parser.parse_args()
    if args.command == "export":
        export_run(ROOT, args.run_id, args.output)
    else:
        collect_runs(ROOT, args.inputs)


if __name__ == "__main__":
    main()

