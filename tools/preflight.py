"""Exercise the selected device on real cached data without altering official runs."""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train import prepare_data, train
import torch
from generate import generate
from model import GPT, GPTConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select a GPU runtime in Colab before running this cell.")
    torch.set_num_threads(2)
    prepare_data(ROOT)
    config = dict(run_id="preflight", n_layer=1, n_head=2, n_embd=16,
                  block_size=16, dropout=.1, batch_size=2, max_steps=4,
                  max_lr=.001, warmup_steps=1, eval_interval=2, seed=42, ablation="none")
    # Local temporary storage avoids touching official logs, configs or weights.
    with tempfile.TemporaryDirectory(prefix="hw1-preflight-") as folder:
        sandbox = Path(folder)
        shutil.copyfile(ROOT / "tokenizer.json", sandbox / "tokenizer.json")
        (sandbox / "data").mkdir()
        for name in ["input.txt", "train.npy", "val.npy", "cache_meta.json"]:
            shutil.copyfile(ROOT / "data" / name, sandbox / "data" / name)
        train(config, sandbox, args.device)
        checkpoint = torch.load(sandbox / "checkpoints/preflight_best.pt", map_location="cpu", weights_only=False)
        model = GPT(GPTConfig(**checkpoint["model_config"])).to(args.device).eval()
        model.load_state_dict(checkpoint["model"])
        assert generate(model, [82, 79], 12, temperature=0, use_cache=True) == generate(
            model, [82, 79], 12, temperature=0, use_cache=False), "Greedy cache mismatch"
        before = (sandbox / "logs/preflight.csv").read_bytes()
        train(config, sandbox, args.device, resume=True)
        assert before == (sandbox / "logs/preflight.csv").read_bytes(), "Completed resume changed trajectory"
    label = torch.cuda.get_device_name(0) if args.device == "cuda" else "CPU"
    print(f"Preflight PASS on {label}: training, validation, checkpoint, resume and greedy KV cache.", flush=True)
    print("Official experiment configs and result files were not modified.", flush=True)


if __name__ == "__main__":
    main()
