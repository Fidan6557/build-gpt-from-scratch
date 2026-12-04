"""Independent interface, algorithm and training regression checks."""

import contextlib
from collections import Counter
import csv
import io
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from bigram import BigramModel
from generate import filter_logits, generate
from model import GPT, GPTConfig
from tokenizer import BPETokenizer
import train
from tools.run_experiments import failure_recorded, header_only_run


class TokenizerTests(unittest.TestCase):
    def test_lexical_tie_and_overlap(self):
        tok = BPETokenizer()
        tok.train("zabc", 257)
        self.assertEqual(tok.merges, [(97, 98)])
        tok.train("aaaaa", 257)
        self.assertEqual(tok.encode("aaaaa"), [256, 256, 97])

    def test_round_trip_and_serialization(self):
        tok = BPETokenizer()
        tok.train("banana bandana\n" * 20, 264)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "tokenizer.json")
            tok.save(path)
            restored = BPETokenizer.load(path)
        self.assertEqual(tok.merges, restored.merges)
        for text in ["", "banana", "Hello, Fidan!", "\u0259\u015f\u00e7\u011f\u0131\u00f6\u00fc \U0001f680", "a\x00b", "\u4e2d\u6587"]:
            self.assertEqual(restored.decode(restored.encode(text)), text)
            self.assertEqual(restored.encode(text), tok.encode(text))

    def test_exhausted_corpus_is_explicit(self):
        with self.assertRaises(ValueError):
            BPETokenizer().train("a", 257)

    def test_vectorized_bpe_matches_plain_reference(self):
        rng = np.random.default_rng(29)
        for _ in range(15):
            text = "".join(chr(97 + int(i)) for i in rng.integers(0, 4, size=90))
            ids, expected = list(text.encode()), []
            for token in range(256, 268):
                counts = Counter(zip(ids, ids[1:]))
                pair = min(counts, key=lambda p: (-counts[p], p))
                expected.append(pair)
                merged, pos = [], 0
                while pos < len(ids):
                    if pos + 1 < len(ids) and tuple(ids[pos:pos+2]) == pair:
                        merged.append(token)
                        pos += 2
                    else:
                        merged.append(ids[pos])
                        pos += 1
                ids = merged
            tok = BPETokenizer()
            tok.train(text, 268)
            self.assertEqual(tok.merges, expected)
            self.assertEqual(tok.encode(text), ids)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.cfg = GPTConfig(vocab_size=17, block_size=12, n_layer=2, n_head=2, n_embd=16, dropout=0.1)
        self.model = GPT(self.cfg).eval()

    def test_counts_tying_and_initialization(self):
        for layers, heads, dim in [(2, 2, 64), (4, 4, 128), (6, 6, 192)]:
            cfg = GPTConfig(n_layer=layers, n_head=heads, n_embd=dim)
            m = GPT(cfg)
            expected = 1024 * dim + 128 * dim + layers * (12 * dim**2 + 4 * dim) + 2 * dim
            self.assertEqual(m.num_params(), expected)
            self.assertIs(m.lm_head.weight, m.token_embedding.weight)
            self.assertLess(abs(float(m.token_embedding.weight.detach().std()) - .02), .001)
        for module in self.model.modules():
            if isinstance(module, torch.nn.LayerNorm):
                torch.testing.assert_close(module.weight, torch.ones_like(module.weight))
                torch.testing.assert_close(module.bias, torch.zeros_like(module.bias))

    def test_causality_and_loss(self):
        x = torch.randint(17, (2, 8))
        targets = torch.randint(17, (2, 8))
        logits, loss = self.model(x, targets)
        self.assertEqual(logits.shape, (2, 8, 17))
        torch.testing.assert_close(loss, F.cross_entropy(logits.reshape(-1, 17), targets.flatten()))
        changed = x.clone()
        changed[:, 4:] = (changed[:, 4:] + 3) % 17
        torch.testing.assert_close(self.model(changed)[0][:, :4], logits[:, :4], rtol=0, atol=0)
        self.assertIsNone(self.model(x)[1])

    def test_chunked_cache_matches_full(self):
        x = torch.randint(17, (2, 10))
        full = self.model(x)[0]
        a, _, cache = self.model(x[:, :3], use_cache=True)
        b, _, cache = self.model(x[:, 3:7], past_kv=cache, use_cache=True)
        c, _, cache = self.model(x[:, 7:], past_kv=cache, use_cache=True)
        torch.testing.assert_close(torch.cat([a, b, c], 1), full, atol=2e-7, rtol=1e-5)
        self.assertEqual(cache[0][0].shape, (2, 2, 10, 8))

    def test_greedy_and_sampling(self):
        self.model.train()
        a = generate(self.model, [3, 2], 10, temperature=0, use_cache=True)
        b = generate(self.model, [3, 2], 10, temperature=0, use_cache=False)
        self.assertEqual(a, b)
        self.assertTrue(self.model.training)
        a = generate(self.model, [3], 8, temperature=.8, top_k=7, top_p=.8, seed=23)
        b = generate(self.model, [3], 8, temperature=.8, top_k=7, top_p=.8, seed=23)
        self.assertEqual(a, b)
        self.assertEqual(generate(self.model, [2], 0), [2])
        with self.assertRaises(ValueError):
            generate(self.model, [2], 12)

    def test_architecture_ablations_and_cache(self):
        for ablation in ["no_position", "post_ln"]:
            cfg = GPTConfig(vocab_size=17, block_size=12, n_layer=2, n_head=2, n_embd=16,
                            dropout=0.1, ablation=ablation)
            model = GPT(cfg).eval()
            expected = self.model.num_params() - (12 * 16 if ablation == "no_position" else 0)
            self.assertEqual(model.num_params(), expected)
            self.assertEqual(generate(model, [2, 3], 8, 0, use_cache=True),
                             generate(model, [2, 3], 8, 0, use_cache=False))


class SamplingTests(unittest.TestCase):
    def test_top_k_exact_count_even_on_ties(self):
        scores = filter_logits(torch.zeros(7), top_k=3)
        self.assertEqual(int(torch.isfinite(scores).sum()), 3)

    def test_nucleus_exact_boundary(self):
        scores = filter_logits(torch.zeros(2, dtype=torch.float64), top_p=.5)
        self.assertEqual(int(torch.isfinite(scores).sum()), 1)

    def test_nucleus_crossing_and_combination(self):
        scores = torch.tensor([.4, .3, .2, .1], dtype=torch.float64).log()
        out = filter_logits(scores, top_p=.6)
        self.assertEqual(torch.isfinite(out).tolist(), [True, True, False, False])
        out = filter_logits(scores, top_k=2, top_p=.55)
        self.assertEqual(torch.isfinite(out).tolist(), [True, False, False, False])
        self.assertEqual(int(torch.isfinite(filter_logits(scores, top_p=1.)).sum()), 4)


class PipelineTests(unittest.TestCase):
    def test_header_only_interruption_can_restart_without_discarding_results(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "logs").mkdir()
            path = root / "logs/M.csv"
            with path.open("w", newline="") as stream:
                csv.writer(stream).writerow(train.LOG_COLUMNS)
            self.assertTrue(header_only_run(root, "M"))
            with path.open("a", newline="") as stream:
                csv.writer(stream).writerow([100, 4.5, 4.6, .0005, 409600])
            self.assertFalse(header_only_run(root, "M"))

    def test_failed_run_is_retained_only_for_matching_config(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "logs").mkdir()
            train.write_run(root, {"run_id": "A3", "max_steps": 3000, "final_train_loss": float("nan")})
            with (root / "logs/A3.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(train.LOG_COLUMNS)
                writer.writerow([23, "nan", "nan", .01, 23 * 4096])
            self.assertTrue(failure_recorded(root, {"run_id": "A3", "max_steps": 3000}))
            self.assertFalse(failure_recorded(root, {"run_id": "A3", "max_steps": 4000}))

    def test_lr_endpoints_and_optimizer_groups(self):
        cfg = {"warmup_steps": 200, "max_steps": 3000, "max_lr": .001}
        self.assertEqual(train.learning_rate(0, cfg), 0)
        self.assertEqual(train.learning_rate(100, cfg), .0005)
        self.assertEqual(train.learning_rate(200, cfg), .001)
        self.assertAlmostEqual(train.learning_rate(3000, cfg), .0001)
        self.assertAlmostEqual(train.learning_rate(2999, cfg), .0001)
        model = GPT(GPTConfig(vocab_size=17, block_size=8, n_layer=1, n_head=1, n_embd=8))
        optimizer = train.make_optimizer(model, .001)
        self.assertEqual(optimizer.defaults["betas"], (.9, .95))
        for group in optimizer.param_groups:
            for p in group["params"]:
                self.assertEqual(group["weight_decay"], .1 if p.ndim >= 2 else 0.)
        all_params = [p for g in optimizer.param_groups for p in g["params"]]
        self.assertEqual(len({id(p) for p in all_params}), len(all_params))

    def test_batch_shift(self):
        ids = torch.arange(40)
        x, y = train.sample_batch(ids, 8, 3, torch.Generator().manual_seed(7), "cpu")
        torch.testing.assert_close(x + 1, y)

    def test_bigram_smoothing(self):
        model = BigramModel(3).fit([0, 1, 0, 1])
        expected = -(math.log(3 / 5) + math.log(2 / 4)) / 2
        self.assertAlmostEqual(model.loss([0, 1, 0]), expected)
        self.assertTrue(math.isfinite(model.loss([2, 2])))

    def test_training_resume_matches_uninterrupted(self):
        cfg = dict(run_id="check", n_layer=1, n_head=1, n_embd=8, block_size=8,
                   dropout=.1, batch_size=2, max_steps=4, max_lr=.001,
                   warmup_steps=1, eval_interval=1, seed=42, ablation="none")
        arrays = (np.arange(200, dtype=np.int64) % 17, np.arange(80, dtype=np.int64) % 17, {"test": True})
        with tempfile.TemporaryDirectory() as folder, patch.object(train, "prepare_data", return_value=arrays):
            complete, interrupted = Path(folder) / "complete", Path(folder) / "interrupted"
            complete.mkdir()
            interrupted.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):
                train.train(cfg, complete, "cpu")
                real_save = train.save_checkpoint
                def break_at_three(path, state):
                    if state["step"] == 3:
                        raise InterruptedError("simulated interruption")
                    real_save(path, state)
                with patch.object(train, "save_checkpoint", side_effect=break_at_three):
                    with self.assertRaises(InterruptedError):
                        train.train(cfg, interrupted, "cpu")
                train.train(cfg, interrupted, "cpu", resume=True)
            self.assertEqual((complete / "logs/check.csv").read_text(),
                             (interrupted / "logs/check.csv").read_text())
            one = torch.load(complete / "checkpoints/check_last.pt", weights_only=False)
            two = torch.load(interrupted / "checkpoints/check_last.pt", weights_only=False)
            for key in one["model"]:
                torch.testing.assert_close(one["model"][key], two["model"][key], rtol=0, atol=0)
            with (complete / "runs.csv").open(newline="") as stream:
                self.assertEqual(csv.DictReader(stream).fieldnames, train.RUN_COLUMNS)

    def test_resume_recovers_disconnect_between_last_best_and_log(self):
        cfg = dict(run_id="recover", n_layer=1, n_head=1, n_embd=8, block_size=8,
                   dropout=.1, batch_size=2, max_steps=2, max_lr=.001,
                   warmup_steps=1, eval_interval=2, seed=42, ablation="none")
        arrays = (np.arange(200, dtype=np.int64) % 17, np.arange(80, dtype=np.int64) % 17, {"test": True})
        with tempfile.TemporaryDirectory() as folder, patch.object(train, "prepare_data", return_value=arrays):
            root = Path(folder)
            original = train.save_checkpoint
            def disconnect_before_best(path, state):
                if path.name.endswith("_best.pt"):
                    raise InterruptedError("disconnect after saving last, before saving best/log/summary")
                original(path, state)
            with contextlib.redirect_stdout(io.StringIO()):
                with patch.object(train, "save_checkpoint", side_effect=disconnect_before_best):
                    with self.assertRaises(InterruptedError):
                        train.train(cfg, root, "cpu")
                self.assertFalse((root / "checkpoints/recover_best.pt").exists())
                train.train(cfg, root, "cpu", resume=True)
            best = torch.load(root / "checkpoints/recover_best.pt", weights_only=False)
            last = torch.load(root / "checkpoints/recover_last.pt", weights_only=False)
            for key in last["model"]:
                torch.testing.assert_close(best["model"][key], last["model"][key], rtol=0, atol=0)
            with (root / "logs/recover.csv").open(newline="") as stream:
                self.assertEqual([int(row["step"]) for row in csv.DictReader(stream)], [2])
            with (root / "runs.csv").open(newline="") as stream:
                self.assertEqual([row["run_id"] for row in csv.DictReader(stream)], ["recover"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()

