"""Reproducible training, cached data, CSV evidence and resumable checkpoints."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from model import GPT, GPTConfig
from tokenizer import BPETokenizer


LOG_COLUMNS = ["step", "train_loss", "val_loss", "lr", "tokens_seen"]
RUN_COLUMNS = ["run_id", "n_layer", "n_head", "n_embd", "block_size", "max_lr",
               "max_steps", "ablation", "params", "best_val_loss", "final_train_loss",
               "tokens_per_sec", "wall_time_min"]
DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def atomic_json(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def prepare_data(root):
    """Character split first; all merges are fitted to the training split only."""
    root = Path(root)
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    source = data_dir / "input.txt"
    if not source.exists():
        with urllib.request.urlopen(DATA_URL, timeout=90) as response:
            raw = response.read()
        raw.decode("utf-8")
        temporary = source.with_suffix(".tmp")
        temporary.write_bytes(raw)
        temporary.replace(source)
    raw = source.read_bytes()
    text = raw.decode("utf-8")
    split = int(0.9 * len(text))
    train_text, val_text = text[:split], text[split:]
    identity = {"source_sha256": hashlib.sha256(raw).hexdigest(),
                "split_char": split, "vocab_size": 1024,
                "algorithm": "byte-bpe-lexical-v1"}
    meta_path = data_dir / "cache_meta.json"
    tokenizer_path = root / "tokenizer.json"
    train_path, val_path = data_dir / "train.npy", data_dir / "val.npy"
    if meta_path.exists() and tokenizer_path.exists() and train_path.exists() and val_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        actual_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
        if all(meta.get(k) == v for k, v in identity.items()) and meta.get("tokenizer_sha256") == actual_hash:
            return np.load(train_path), np.load(val_path), meta
    print("Fitting 768 BPE merges on training characters only...", flush=True)
    tokenizer = BPETokenizer()
    tokenizer.train(train_text, 1024)
    tokenizer.save(str(tokenizer_path))
    # Training already applied exactly these merges to the training byte stream.
    train_ids = np.array(tokenizer._training_ids, dtype=np.int64)
    val_ids = np.array(tokenizer.encode(val_text), dtype=np.int64)
    np.save(train_path, train_ids)
    np.save(val_path, val_ids)
    meta = {**identity, "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
            "train_chars": len(train_text), "val_chars": len(val_text),
            "train_bytes": len(train_text.encode("utf-8")),
            "val_bytes": len(val_text.encode("utf-8")),
            "train_tokens": len(train_ids), "val_tokens": len(val_ids)}
    atomic_json(meta_path, meta)
    return train_ids, val_ids, meta


def sample_batch(ids, block_size, batch_size, generator, device):
    if len(ids) <= block_size:
        raise ValueError("Split must contain more than block_size tokens")
    starts = torch.randint(len(ids) - block_size, (batch_size,), generator=generator)
    positions = starts[:, None] + torch.arange(block_size)[None, :]
    x = ids[positions].to(device)
    y = ids[positions + 1].to(device)
    return x, y


def learning_rate(step, config):
    warmup = config["warmup_steps"]
    max_steps = config["max_steps"]
    maximum = config["max_lr"]
    if warmup > 0 and step < warmup:
        return maximum * step / warmup
    minimum = 0.1 * maximum
    if step >= max_steps - 1:
        return minimum
    progress = min(1.0, max(0.0, (step - warmup) / max(1, max_steps - 1 - warmup)))
    return minimum + 0.5 * (maximum - minimum) * (1 + math.cos(math.pi * progress))


def make_optimizer(model, max_lr):
    decay, no_decay = [], []
    for parameter in model.parameters():
        (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=max_lr, betas=(0.9, 0.95))


def evaluate(model, ids, config, generator, device):
    was_training = model.training
    model.eval()
    total = 0.0
    try:
        with torch.inference_mode():
            for _ in range(50):
                x, y = sample_batch(ids, config["block_size"], config["batch_size"], generator, device)
                _, loss = model(x, y)
                total += float(loss)
    finally:
        model.train(was_training)
    return total / 50


def write_run(root, row):
    """Replace a matching run_id; never duplicate a resumed/completed run."""
    path = Path(root) / "runs.csv"
    rows = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != RUN_COLUMNS:
                raise ValueError("runs.csv has an unexpected schema")
            rows = [r for r in reader if r["run_id"] != row["run_id"]]
    rows.append(row)
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=RUN_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def validate_config(config):
    for key in ["run_id", "n_layer", "n_head", "n_embd", "block_size", "dropout", "batch_size",
                "max_steps", "max_lr", "warmup_steps", "eval_interval", "seed", "ablation"]:
        if key not in config:
            raise ValueError(f"Missing configuration key: {key}")
    if not 0 <= config["warmup_steps"] < config["max_steps"]:
        raise ValueError("Require 0 <= warmup_steps < max_steps")
    if min(config["batch_size"], config["eval_interval"], config["max_lr"]) <= 0:
        raise ValueError("Batch size, evaluation interval and maximum LR must be positive")
    if not config["run_id"] or Path(config["run_id"]).name != config["run_id"]:
        raise ValueError("run_id must be a simple filename component")


def train(config, root, device="auto", resume=False, overwrite=False):
    validate_config(config)
    # Set before model arithmetic initializes cuBLAS; keep imports side-effect free.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    root = Path(root)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    # Warn-only avoids platform-specific failures while retaining deterministic
    # data sampling. Exact cross-device floating-point equality is not promised.
    torch.use_deterministic_algorithms(True, warn_only=True)
    train_np, val_np, data_meta = prepare_data(root)
    train_ids, val_ids = torch.from_numpy(train_np), torch.from_numpy(val_np)
    model_config = GPTConfig(**{k: config[k] for k in
        ["n_layer", "n_head", "n_embd", "block_size", "dropout", "ablation"]})
    model = GPT(model_config).to(device)
    optimizer = make_optimizer(model, config["max_lr"])
    train_rng = torch.Generator().manual_seed(config["seed"])
    val_rng = torch.Generator().manual_seed(config["seed"] + 1)
    logs, checkpoints = root / "logs", root / "checkpoints"
    logs.mkdir(exist_ok=True)
    checkpoints.mkdir(exist_ok=True)
    log_path = logs / f'{config["run_id"]}.csv'
    last_path = checkpoints / f'{config["run_id"]}_last.pt'
    best_path = checkpoints / f'{config["run_id"]}_best.pt'
    start_step, best, previous_time = 0, float("inf"), 0.0
    if resume:
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        if state["training_config"] != config or state["data_meta"] != data_meta:
            raise ValueError("Resume config/data differ from checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step, best, previous_time = state["step"], state["best_val_loss"], state["elapsed"]
        # A disconnect can happen after the last checkpoint is saved but before
        # its identical best-checkpoint copy is written. Recover that copy.
        saved_row = state.get("log_row", {})
        if saved_row.get("val_loss") == best and math.isfinite(best):
            save_checkpoint(best_path, state)
        elif not best_path.exists() and math.isfinite(best):
            raise FileNotFoundError("The earlier best checkpoint is missing; restore it before resuming")
        train_rng.set_state(state["train_rng"])
        val_rng.set_state(state["val_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        if not log_path.exists():
            raise ValueError("Cannot resume without the corresponding evaluation log")
        with log_path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != LOG_COLUMNS:
                raise ValueError("Evaluation log has an unexpected schema")
            rows = [r for r in reader if int(r["step"]) <= start_step]
        if state.get("log_row") and (not rows or int(rows[-1]["step"]) < start_step):
            rows.append(state["log_row"])
        with log_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=LOG_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
    else:
        if not overwrite and any(p.exists() for p in [log_path, last_path, best_path]):
            raise FileExistsError("Run exists; use --resume or explicitly --overwrite")
        with log_path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(LOG_COLUMNS)
        if overwrite:
            for p in [last_path, best_path]:
                p.unlink(missing_ok=True)
    if start_step >= config["max_steps"]:
        if "final_train_loss" in state:
            elapsed = state["elapsed"]
            write_run(root, {**{k: config[k] for k in RUN_COLUMNS if k in config},
                "params": model.num_params(), "best_val_loss": best,
                "final_train_loss": state["final_train_loss"],
                "tokens_per_sec": start_step * config["batch_size"] * config["block_size"] / elapsed,
                "wall_time_min": elapsed / 60})
        print(f'{config["run_id"]}: already complete', flush=True)
        return
    model.train()
    started = time.perf_counter()
    train_losses = []
    print(f'{config["run_id"]}: {model.num_params():,} parameters on {device}', flush=True)
    for step in range(start_step + 1, config["max_steps"] + 1):
        # A completed-step log row n records the LR of update n-1.
        lr = learning_rate(step - 1, config)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = sample_batch(train_ids, config["block_size"], config["batch_size"], train_rng, device)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        if not torch.isfinite(loss):
            # Preserve the failed evaluation and a summary; do not invent a
            # completed 3000-step trajectory for a diverged experiment.
            elapsed = previous_time + time.perf_counter() - started
            with log_path.open("a", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow([step, float(loss), float("nan"), lr,
                    step * config["batch_size"] * config["block_size"]])
            write_run(root, {**{k: config[k] for k in RUN_COLUMNS if k in config},
                "params": model.num_params(), "best_val_loss": best,
                "final_train_loss": float(loss), "tokens_per_sec":
                step * config["batch_size"] * config["block_size"] / elapsed,
                "wall_time_min": elapsed / 60})
            raise FloatingPointError(f'{config["run_id"]} diverged at step {step}; evidence retained')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        train_losses.append(float(loss.detach()))
        if step % config["eval_interval"] == 0 or step == config["max_steps"]:
            train_loss = sum(train_losses) / len(train_losses)
            train_losses.clear()
            val_loss = evaluate(model, val_ids, config, val_rng, device)
            elapsed = previous_time + time.perf_counter() - started
            improved = math.isfinite(val_loss) and val_loss < best
            if improved:
                best = val_loss
            log_row = dict(zip(LOG_COLUMNS, [step, train_loss, val_loss, lr,
                step * config["batch_size"] * config["block_size"]]))
            payload = {"model": model.state_dict(), "model_config": asdict(model_config),
                "training_config": config, "optimizer": optimizer.state_dict(), "step": step,
                "best_val_loss": best, "elapsed": elapsed, "data_meta": data_meta,
                "train_rng": train_rng.get_state(), "val_rng": val_rng.get_state(),
                "torch_rng": torch.get_rng_state(), "cuda_rng":
                torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "final_train_loss": train_loss, "log_row": log_row}
            save_checkpoint(last_path, payload)
            if improved:
                save_checkpoint(best_path, payload)
            with log_path.open("a", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow([step, train_loss, val_loss, lr,
                    step * config["batch_size"] * config["block_size"]])
            print(f'{config["run_id"]} step {step}: train={train_loss:.4f} val={val_loss:.4f} '
                  f'best={best:.4f} elapsed={elapsed / 60:.1f} min', flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = previous_time + time.perf_counter() - started
    tokens_seen = config["max_steps"] * config["batch_size"] * config["block_size"]
    write_run(root, {**{k: config[k] for k in RUN_COLUMNS if k in config},
        "params": model.num_params(), "best_val_loss": best, "final_train_loss": train_loss,
        "tokens_per_sec": tokens_seen / elapsed, "wall_time_min": elapsed / 60})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite are mutually exclusive")
    torch.set_num_threads(args.threads)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.prepare_only:
        prepare_data(Path(args.root))
    else:
        train(config, Path(args.root), args.device, args.resume, args.overwrite)


if __name__ == "__main__":
    main()

