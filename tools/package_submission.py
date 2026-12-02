"""Validate final requirements, or explicitly export a development workspace."""

import argparse
import ast
import csv
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
NAME = "HW1_Fidan_Baghirova"
SOURCES = ["tokenizer.py", "model.py", "train.py", "bigram.py", "generate.py"]
FILES = SOURCES + ["tokenizer.json", "runs.csv", "samples.txt", "git_log.txt", "report.pdf", "ai_disclosure.md"]
RUNS = ["S", "M", "L", "A1", "A2", "A3", "A4", "A5"]


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def validate():
    errors = []
    for name in FILES:
        if not (ROOT / name).is_file():
            errors.append(f"Missing {name}")
    # Scan only the five Python files actually included in the submission.
    disallowed = ["MultiheadAttention", "scaled_dot_product_attention", "nn.Transformer",
                  "transformers", "tiktoken", "tokenizers", "sentencepiece", "minbpe"]
    for name in SOURCES:
        source = (ROOT / name).read_text(encoding="utf-8")
        ast.parse(source)
        for term in disallowed:
            if term in source:
                errors.append(f"Disallowed source term {term!r} in {name}")
    rows = {r["run_id"]: r for r in read_csv(ROOT / "runs.csv")}
    for run_id in ["bigram"] + RUNS:
        if run_id not in rows:
            errors.append(f"Missing completed/failed experiment {run_id}")
    for run_id in RUNS:
        path = ROOT / f"configs/{run_id}.json"
        if not path.exists():
            errors.append(f"Missing config {run_id}")
            continue
        config = json.loads(path.read_text(encoding="utf-8"))
        trajectory = read_csv(ROOT / f"logs/{run_id}.csv")
        if not trajectory:
            errors.append(f"Missing real evaluation trajectory for {run_id}")
        elif int(trajectory[-1]["step"]) != config["max_steps"]:
            # An actual nonfinite loss is a valid failed/diverged experiment.
            import math
            if math.isfinite(float(trajectory[-1]["train_loss"])):
                errors.append(f"Incomplete training trajectory for {run_id}")
    if "bigram" in rows and any(r in rows for r in RUNS):
        best = min(float(rows[r]["best_val_loss"]) for r in RUNS if r in rows)
        if best > .9 * float(rows["bigram"]["best_val_loss"]):
            errors.append("No GPT yet beats the bigram baseline by at least 10%")
    dates = subprocess.check_output(["git", "log", "--format=%ad", "--date=short"], cwd=ROOT,
                                    text=True, encoding="utf-8").splitlines()
    if len(dates) < 10:
        errors.append(f"Only {len(dates)} real commits; at least 10 required")
    if len(set(dates)) < 5:
        errors.append(f"Only {len(set(dates))} real author day(s); at least 5 required")
    notes = json.loads((ROOT / "reflection_notes.json").read_text(encoding="utf-8"))
    for key in ["R1_personal_debugging", "R2_prior_expectation_and_explanation",
                "R4_observed_failure_and_design_connection"]:
        if not str(notes.get(key, "")).strip():
            errors.append(f"Personal reflection is still empty: {key}")
    if notes.get("reviewed_by_student") is not True:
        errors.append("Student review has not been recorded")
    if not (ROOT / "logs/inference.csv").exists():
        errors.append("Trained-M inference benchmark is missing")
    samples = read_csv(ROOT / "logs/samples.csv")
    if len(samples) != 3 or any(int(s["new_tokens"]) != 120 or float(s["temperature"]) != .8 for s in samples):
        errors.append("Three logged 120-token L samples at temperature 0.8 are required")
    path = ROOT / "report.pdf"
    if path.exists():
        with fitz.open(path) as doc:
            if len(doc) > 4:
                errors.append(f"Report has {len(doc)} pages; main report limit is 4")
            text = "\n".join(p.get_text() for p in doc)
            first_line = doc[0].get_text(sort=True).splitlines()[0]
            if first_line.strip() != "Fidan Baghirova":
                errors.append("Report must start with the student's full name")
            if re.search(r"\b(pending|DRAFT)\b", text, re.IGNORECASE):
                errors.append("Report still contains draft/pending content; rebuild after completing requirements")
    return errors


def export_workspace():
    """Portable editable handoff; not presented as the final homework archive."""
    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    bundle = output / "development_history.bundle"
    subprocess.run(["git", "bundle", "create", str(bundle), "--all"], cwd=ROOT, check=True)
    destination = output / f"{NAME}_workspace.zip"
    allowed = FILES + [".gitignore", ".gitattributes", "README.md", "REQUIREMENTS_AUDIT.md", "requirements.txt", "reflection_notes.json",
                       "HW1_Fidan_Baghirova_Colab.ipynb"]
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in allowed:
            path = ROOT / name
            if path.is_file():
                archive.write(path, f"{NAME}/{name}")
        for folder, extension in [("configs", "*.json"), ("logs", "*.csv"),
                                  ("tools", "*.py"), ("tests", "*.py")]:
            for path in sorted((ROOT / folder).glob(extension)):
                archive.write(path, f"{NAME}/{path.relative_to(ROOT).as_posix()}")
        archive.write(bundle, f"{NAME}/development_history.bundle")
        if (output / "status.json").exists():
            archive.write(output / "status.json", f"{NAME}/output/status.json")
    print(f"Development workspace: {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", action="store_true", help="Export editable handoff, allowing explicit pending items")
    args = parser.parse_args()
    if args.workspace:
        export_workspace()
        return
    errors = validate()
    if errors:
        print("Final submission was NOT created:", flush=True)
        for error in errors:
            print("- " + error, flush=True)
        raise SystemExit(1)
    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    destination = output / f"{NAME}.zip"
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.write(ROOT / name, f"{NAME}/{name}")
        for folder, extension in [("configs", "*.json"), ("logs", "*.csv")]:
            for path in sorted((ROOT / folder).glob(extension)):
                archive.write(path, f"{NAME}/{path.relative_to(ROOT).as_posix()}")
    print(f"Validated submission: {destination}", flush=True)


if __name__ == "__main__":
    main()

