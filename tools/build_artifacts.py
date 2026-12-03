"""Build evidence-based report; missing training is explicitly marked incomplete."""

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                               TableStyle, PageBreak, Image)

from generate import generate
from model import GPT, GPTConfig
from tokenizer import BPETokenizer
from train import prepare_data


RUN_IDS = ["S", "M", "L", "A1", "A2", "A3", "A4", "A5"]


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_model(run_id, device):
    path = ROOT / f"checkpoints/{run_id}_best.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return model, checkpoint


def collect_evidence(device):
    _, _, meta = prepare_data(ROOT)
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    tok = BPETokenizer.load(str(ROOT / "tokenizer.json"))
    stats = {"merge_count": len(tok.merges), "train_chars": meta["train_chars"],
             "val_chars": meta["val_chars"], "val_bytes": meta["val_bytes"],
             "val_tokens": meta["val_tokens"], "val_bytes_per_token": meta["val_bytes"] / meta["val_tokens"]}
    write_csv(logs / "tokenizer_stats.csv", list(stats), [stats])
    vocab = {i: bytes([i]) for i in range(256)}
    merges = []
    for k, (left, right) in enumerate(tok.merges):
        vocab[256 + k] = vocab[left] + vocab[right]
        if k < 10:
            merges.append({"rank": k, "token_id": 256 + k, "left_id": left, "right_id": right,
                           "text": repr(vocab[256 + k].decode("utf-8", errors="backslashreplace"))})
    write_csv(logs / "tokenizer_merges.csv", list(merges[0]), merges)
    prompt_text = "ROMEO:\n"
    prompt = tok.encode(prompt_text)
    if len(prompt) + 120 > 128:
        raise ValueError("Sample prompt leaves insufficient context")
    sample_rows = []
    if (ROOT / "checkpoints/L_best.pt").exists():
        model, ckpt = load_model("L", device)
        chunks = []
        for number, seed in enumerate([1234, 1235, 1236], start=1):
            ids = generate(model, prompt, 120, temperature=.8, use_cache=True, seed=seed)
            sample_rows.append({"sample": number, "run_id": "L", "checkpoint_step": ckpt["step"],
                               "temperature": .8, "new_tokens": 120, "seed": seed,
                               "prompt_ids": json.dumps(prompt), "generated_ids": json.dumps(ids[len(prompt):])})
            chunks.append(f"Sample {number} | L best checkpoint at step {ckpt['step']} | temperature=0.8 | "
                          f"new_tokens=120 | seed={seed}\n{tok.decode(ids)}")
        (ROOT / "samples.txt").write_text("\n\n".join(chunks) + "\n", encoding="utf-8")
        write_csv(logs / "samples.csv", list(sample_rows[0]), sample_rows)
    else:
        (ROOT / "samples.txt").write_text(
            "PENDING: run L has not been trained. No generated samples are claimed.\n"
            "tools/build_artifacts.py will write three real 120-token samples at temperature 0.8.\n",
            encoding="utf-8")
    benchmark = []
    if (ROOT / "checkpoints/M_best.pt").exists():
        model, ckpt = load_model("M", device)
        def synchronize():
            if device.type == "cuda":
                torch.cuda.synchronize()
        # Warm up both paths with the actual prompt and generation length.
        for cache in [False, True]:
            generate(model, prompt, 120, temperature=0, use_cache=cache)
        outputs = {}
        for repeat in range(1, 4):
            for cache in ([False, True] if repeat % 2 else [True, False]):
                synchronize()
                started = time.perf_counter()
                result = generate(model, prompt, 120, temperature=0, use_cache=cache)
                synchronize()
                seconds = time.perf_counter() - started
                outputs[cache] = result
                benchmark.append({"run_id": "M", "checkpoint_step": ckpt["step"],
                    "mode": "cached" if cache else "uncached", "repeat": repeat,
                    "new_tokens": 120, "seconds": seconds, "tokens_per_sec": 120 / seconds,
                    "device": str(device), "temperature": 0})
            if outputs[False] != outputs[True]:
                raise AssertionError("Cached and uncached greedy generation differ")
        write_csv(logs / "inference.csv", list(benchmark[0]), benchmark)
    return stats, merges, sample_rows, benchmark


def make_figures(rows):
    destination = ROOT / "output/figures"
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.2, 2.9), constrained_layout=True)
    found = False
    for run_id in RUN_IDS:
        logs = read_csv(ROOT / f"logs/{run_id}.csv")
        if logs:
            ax.plot([int(x["step"]) for x in logs], [float(x["val_loss"]) for x in logs],
                    label=run_id, linewidth=1.5)
            found = True
    if found:
        ax.legend(ncol=4, frameon=False)
    else:
        ax.text(.5, .5, "Pending: no GPT training runs completed", ha="center", va="center", transform=ax.transAxes)
    ax.set(xlabel="Training step", ylabel="Validation loss (nats/token)")
    ax.grid(alpha=.15)
    fig.savefig(destination / "validation_curves.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.2, 2.5), constrained_layout=True)
    scale = [rows[r] for r in ["S", "M", "L"] if r in rows]
    if scale:
        ax.plot([int(r["params"]) for r in scale], [float(r["best_val_loss"]) for r in scale], "o-", color="#2563eb")
        for r in scale:
            ax.annotate(r["run_id"], (int(r["params"]), float(r["best_val_loss"])), xytext=(6, 6), textcoords="offset points")
    else:
        ax.text(.5, .5, "Pending: scaling results for S, M and L", ha="center", va="center", transform=ax.transAxes)
    ax.set_xscale("log")
    ax.set(xlabel="Unique trainable parameters (log scale)", ylabel="Best validation loss")
    ax.grid(alpha=.15)
    fig.savefig(destination / "scaling.png", dpi=180)
    plt.close(fig)
    return destination


def export_git_evidence():
    result = subprocess.run(["git", "log", "--stat", "--date=iso"], cwd=ROOT,
                            text=True, capture_output=True, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError("A real git repository is required to export git_log.txt")
    (ROOT / "git_log.txt").write_text(result.stdout, encoding="utf-8")
    dates = subprocess.check_output(["git", "log", "--format=%ad", "--date=short"], cwd=ROOT,
                                    text=True, encoding="utf-8").splitlines()
    evidence = {"commits": len(dates), "distinct_author_days": len(set(dates)),
                "minimum_commits": 10, "minimum_days": 5}
    write_csv(ROOT / "logs/git_history.csv", list(evidence), [evidence])
    return evidence


def build_report(rows, stats, merges, samples, benchmark, figures, history):
    notes_path = ROOT / "reflection_notes.json"
    notes = json.loads(notes_path.read_text(encoding="utf-8")) if notes_path.exists() else {}
    reflections_complete = notes.get("reviewed_by_student") is True and all(
        str(notes.get(key, "")).strip() for key in ["R1_personal_debugging",
        "R2_prior_expectation_and_explanation", "R4_observed_failure_and_design_connection"])
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="BodySmall", fontName="Helvetica", fontSize=9.2,
                             leading=13, spaceAfter=7, textColor=colors.HexColor("#243247")))
    styles.add(ParagraphStyle(name="SmallNote", fontSize=8, leading=10.5, spaceAfter=5,
                             textColor=colors.HexColor("#526176")))
    styles["Title"].fontSize = 24
    styles["Title"].leading = 28
    styles["Title"].alignment = TA_LEFT
    for heading in ["Heading1", "Heading2"]:
        styles[heading].textColor = colors.HexColor("#142b4d")
    complete = all(r in rows for r in RUN_IDS)
    ready = complete and reflections_complete and history["commits"] >= 10 and history["distinct_author_days"] >= 5
    story = []
    def p(text, style="BodySmall"):
        story.append(Paragraph(text, styles[style]))
    def table(data, widths=None):
        converted = [[Paragraph(escape(str(c)), styles["SmallNote"]) for c in row] for row in data]
        t = Table(converted, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e4ecf7")),
                              ("VALIGN", (0, 0), (-1, -1), "TOP"),
                              ("LEFTPADDING", (0, 0), (-1, -1), 7),
                              ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                              ("TOPPADDING", (0, 0), (-1, -1), 5),
                              ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                              ("LINEBELOW", (0, 0), (-1, 0), .6, colors.HexColor("#8da4c1")),
                              ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7fa")])]))
        story.append(t)
        story.append(Spacer(1, 7))
    p("Fidan Baghirova", "Heading2")
    p("Build a GPT from Scratch", "Title")
    p("Implementation, controlled experiments and reflection", "Heading2")
    if not ready:
        p("<b>DRAFT - required experiments, personal review or multi-day history are incomplete. "
          "This is not a submission-ready report.</b>")
    p("What was built", "Heading1")
    p("A byte-level BPE encoder, a decoder-only GPT with explicit causal attention, a reproducible training pipeline, "
      "and autoregressive inference with per-layer key/value caches. The output projection shares its weight with the token embedding. "
      "The baseline uses add-one-smoothed token bigram counts.")
    p("Data and training protocol", "Heading2")
    p("Tiny Shakespeare is decoded as UTF-8 and split by character before byte encoding. "
      "BPE is fitted exclusively on the training prefix. The validation suffix is used for loss measurement. "
      "Both token arrays are cached with source and tokenizer hashes. "
      "AdamW applies decay only to matrix parameters; LayerNorm parameters have no decay. "
      "The learning rate follows the configured linear warm-up and cosine decay, and gradients are globally clipped. "
      "Evaluation uses independent random windows in evaluation mode with gradients disabled. "
      "The training-loss column is the mean optimization loss since the previous evaluation. "
      "Throughput counts training tokens and includes evaluation and checkpoint overhead; preprocessing is excluded.")
    p("Evidence and reproducibility", "Heading2")
    p("Run settings are stored in configs/ and results in runs.csv; each training trajectory is in logs/&lt;run_id&gt;.csv. "
      "LR in a log row refers to the preceding zero-based optimizer update. "
      "Separate RNGs isolate training windows, validation windows and generation. "
      "Checkpoints preserve optimizer and RNG states for restart without changing the CPU trajectory.")
    p(f"The exported history currently has <b>{history['commits']} commits on {history['distinct_author_days']} distinct author day(s)</b> "
      "(logs/git_history.csv). The required multi-day history must be earned through real work; no dates were fabricated.")
    p("AI assistance is disclosed in ai_disclosure.md. Generated code and analysis must be reviewed and understood before submission.", "SmallNote")
    story.append(PageBreak())
    p("Experimental results", "Heading1")
    values = [["Run", "Change from reference", "Parameters", "Best val."]]
    changes = {"S": "smaller depth/width", "M": "reference", "L": "larger depth/width",
               "A1": "remove positions", "A2": "Post-LN", "A3": "higher learning rate",
               "A4": "zero dropout", "A5": "one attention head", "bigram": "count baseline"}
    for run_id in ["bigram"] + RUN_IDS:
        row = rows.get(run_id)
        values.append([run_id, changes[run_id], row["params"] if row else "pending",
                       f'{float(row["best_val_loss"]):.4f}' if row else "pending"])
    table(values, [42, 235, 86, 80])
    p("Source: runs.csv, identified by run_id. Losses are natural-log nats per token. "
      "The bigram count-table size is shown for context; it is excluded from the GPT scaling plot.", "SmallNote")
    if "bigram" in rows and any(r in rows for r in RUN_IDS):
        available = [rows[r] for r in RUN_IDS if r in rows and math.isfinite(float(rows[r]["best_val_loss"]))]
        if available:
            best = min(available, key=lambda r: float(r["best_val_loss"]))
            reduction = 100 * (1 - float(best["best_val_loss"]) / float(rows["bigram"]["best_val_loss"]))
            p(f"Best available GPT: {best['run_id']}, {reduction:.2f}% below the bigram validation loss "
              "(derived from the two runs.csv rows). " +
              ("The required baseline improvement is met." if reduction >= 10 else "The required baseline improvement is not yet met."))
    else:
        p("The GPT-versus-bigram target cannot be assessed before a GPT run finishes.")
    story.append(Image(str(figures / "validation_curves.png"), width=165*mm, height=66.5*mm))
    p("Figure 1. Validation trajectories. Sources: logs/S.csv through logs/A5.csv. Missing runs are not plotted.", "SmallNote")
    story.append(PageBreak())
    p("Scaling, inference and reflections", "Heading1")
    story.append(Image(str(figures / "scaling.png"), width=165*mm, height=57.3*mm))
    p("Figure 2. Best validation loss against unique trainable parameter count, with logarithmic horizontal axis. Source: runs.csv, S/M/L.", "SmallNote")
    p("Inference benchmark", "Heading2")
    if benchmark:
        cached = statistics.median(float(r["tokens_per_sec"]) for r in benchmark if r["mode"] == "cached")
        uncached = statistics.median(float(r["tokens_per_sec"]) for r in benchmark if r["mode"] == "uncached")
        p(f"Run M generated {benchmark[0]['new_tokens']} new tokens greedily after one warm-up per path. "
          f"Median throughput: uncached {uncached:.2f} tokens/s, cached {cached:.2f} tokens/s; "
          f"speed-up {cached / uncached:.2f}x. Each path was measured three times in alternating order on "
          f"{escape(benchmark[0]['device'])}, with synchronization at timing boundaries. "
          "Greedy outputs were checked for equality. Source: logs/inference.csv; speed-up is the ratio of medians.")
    else:
        p("Pending: the speed-up must be measured on the trained M checkpoint. No runtime figure is estimated or invented.")
    p("R1 - Debugging evidence", "Heading2")
    if notes.get("R1_personal_debugging"):
        p(escape(notes["R1_personal_debugging"]))
    else:
        p("A regression test exposed an exact-threshold error in nucleus sampling: when the first token already reached "
      "the requested probability mass, the original comparison kept an unnecessary extra token. "
      "The test test_nucleus_exact_boundary failed before commit <b>0d90294</b> and passed after it. "
      "The fix removes entries after the first cumulative mass greater than or equal to the threshold. "
          "This is an observed implementation bug; the student should confirm their own most time-consuming issue before submission.")
    p("R2 - Most surprising result", "Heading2")
    if complete:
        base = float(rows["M"]["best_val_loss"])
        chosen = max(["A1", "A2", "A3", "A4", "A5"], key=lambda r: abs(float(rows[r]["best_val_loss"]) - base))
        p(f"The largest absolute ablation difference is {chosen}: {float(rows[chosen]['best_val_loss']):.4f}, "
          f"versus M: {base:.4f} (runs.csv).")
        if notes.get("R2_prior_expectation_and_explanation"):
            p(escape(notes["R2_prior_expectation_and_explanation"]))
        else:
            p("Personal explanation pending: supply the prior expectation and explanation in reflection_notes.json.")
    else:
        p("Pending: an actual surprising result and explanation require completed experiments; no personal reaction is fabricated.")
    p("R3 - Largest single-change effect", "Heading2")
    if complete:
        base = float(rows["M"]["best_val_loss"])
        chosen = max(["A1", "A2", "A3", "A4", "A5"], key=lambda r: abs(float(rows[r]["best_val_loss"]) - base))
        diff = float(rows[chosen]["best_val_loss"]) - base
        p(f"Compare {chosen} with M: the signed validation-loss change is {diff:+.4f} nats/token. "
          f"This ablation changes {changes[chosen]}. Only the M ablations are eligible for this single-change comparison; "
          "S and L change several architecture dimensions. Source: runs.csv, " + chosen + " and M.")
    else:
        p("Pending: compare M with A1-A5 after those runs finish.")
    story.append(PageBreak())
    p("Text generation and tokenizer analysis", "Heading1")
    p("R4 - Samples and a failure pattern", "Heading2")
    if samples:
        p(f"The three real samples in samples.txt use run L's best checkpoint at step {samples[0]['checkpoint_step']}, "
          "temperature 0.8 and 120 new tokens each. Seeds and token IDs are recorded in logs/samples.csv. "
          "These files preserve the exact continuation IDs so the decoded samples can be verified.")
        if notes.get("R4_observed_failure_and_design_connection"):
            p(escape(notes["R4_observed_failure_and_design_connection"]))
        else:
            p("Personal analysis pending: read all samples and supply an observed failure pattern and design connection "
              "in reflection_notes.json.")
    else:
        p("Pending: L has no trained checkpoint. samples.txt explicitly records the missing samples. "
          "No untrained output is presented as a trained-model result.")
    p("R5 - First merges and compression", "Heading2")
    table([["Merge rank", "New token ID", "Merged text (escaped)"]] +
          [[m["rank"], m["token_id"], m["text"]] for m in merges], [85, 95, 263])
    p(f"The validation suffix contains {stats['val_bytes']} UTF-8 bytes and {stats['val_tokens']} tokens, "
      f"giving <b>{stats['val_bytes_per_token']:.6f} bytes/token</b>. Sources: logs/tokenizer_stats.csv and "
      "logs/tokenizer_merges.csv. Early merges favor repeated English character pairs and whitespace combinations "
      "because these maximize adjacent-pair counts in the training prefix. Equal counts are resolved lexicographically, "
      "independently of the pair's first occurrence.")
    if not reflections_complete:
        p("Personal review pending: R1 must reflect the student's debugging experience, R2 their prior expectation, "
          "and R4 an observed sample failure. Update reflection_notes.json after inspecting the actual results.", "SmallNote")
    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#d6dfe9"))
        canvas.line(18*mm, 16*mm, 192*mm, 16*mm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#617086"))
        canvas.drawString(18*mm, 11*mm, "Fidan Baghirova | HW1 | " + ("DRAFT" if not ready else "Reviewed report"))
        canvas.drawRightString(192*mm, 11*mm, str(doc.page))
        canvas.restoreState()
    document = SimpleDocTemplate(str(ROOT / "report.pdf"), pagesize=(210*mm, 297*mm),
        rightMargin=18*mm, leftMargin=18*mm, topMargin=16*mm, bottomMargin=21*mm,
        title="Build a GPT from Scratch - Fidan Baghirova", author="Fidan Baghirova")
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    selected = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(selected)
    stats, merges, samples, benchmark = collect_evidence(device)
    rows = {r["run_id"]: r for r in read_csv(ROOT / "runs.csv")}
    figures = make_figures(rows)
    history = export_git_evidence()
    complete = build_report(rows, stats, merges, samples, benchmark, figures, history)
    notes = json.loads((ROOT / "reflection_notes.json").read_text(encoding="utf-8"))
    from tools.package_submission import validate
    remaining = validate()
    status = {"experiments_complete": complete, "missing_runs": [r for r in RUN_IDS if r not in rows],
              "samples_ready": bool(samples), "benchmark_ready": bool(benchmark),
              "git_history": history,
              "personal_reflections_reviewed": notes.get("reviewed_by_student") is True,
              "submission_ready": not remaining,
              "remaining_requirements": remaining}
    (ROOT / "output/status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(status, indent=2), flush=True)


if __name__ == "__main__":
    main()

