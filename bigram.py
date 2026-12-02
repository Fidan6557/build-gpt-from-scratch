"""Count-based next-token model with add-one smoothing (natural logarithms)."""

import argparse
import time
from pathlib import Path

import numpy as np

from train import prepare_data, write_run


class BigramModel:
    def __init__(self, vocab_size=1024):
        self.vocab_size = vocab_size
        self.counts = np.zeros((vocab_size, vocab_size), dtype=np.int64)

    def fit(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        self.counts.fill(0)
        np.add.at(self.counts, (ids[:-1], ids[1:]), 1)
        return self

    def loss(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        if len(ids) < 2:
            raise ValueError("Need at least two tokens to measure next-token loss")
        totals = self.counts.sum(axis=1) + self.vocab_size
        negative_log_probs = (np.log(totals[ids[:-1]])
                              - np.log(self.counts[ids[:-1], ids[1:]] + 1))
        return float(negative_log_probs.mean())


def run_baseline(root):
    train_ids, val_ids, _ = prepare_data(root)
    started = time.perf_counter()
    baseline = BigramModel().fit(train_ids)
    train_loss, val_loss = baseline.loss(train_ids), baseline.loss(val_ids)
    elapsed = time.perf_counter() - started
    write_run(root, {"run_id": "bigram", "n_layer": 0, "n_head": 0, "n_embd": 0,
        "block_size": 1, "max_lr": 0, "max_steps": 0, "ablation": "none",
        "params": 1024 * 1024, "best_val_loss": val_loss, "final_train_loss": train_loss,
        "tokens_per_sec": (len(train_ids) - 1) / elapsed, "wall_time_min": elapsed / 60})
    print(f"bigram validation loss: {val_loss:.8f} nats/token", flush=True)
    return val_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()
    run_baseline(Path(args.root))


if __name__ == "__main__":
    main()

