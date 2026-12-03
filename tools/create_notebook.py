"""Create the Colab execution companion; no model output is pre-populated."""

from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def main():
    nbf = nbformat.v4
    cells = [
        nbf.new_markdown_cell("""# Build a GPT from Scratch

Repository: [Fidan6557/build-gpt-from-scratch](https://github.com/Fidan6557/build-gpt-from-scratch).
The homework deliverables retain the required student name.

This notebook runs the actual eight 3000-step experiments on a Colab T4, then builds evidence-based artifacts. It contains no fabricated or precomputed GPT results.

Choose **Runtime > Change runtime type > T4 GPU**, then **Runtime > Run all**. The public repository is cloned directly from GitHub. No source ZIP or GitHub login is needed. Google Drive authorization stores your resumable checkpoints.

The final ZIP will remain blocked until real multi-day Git history and personal reflection requirements are complete. Do not backdate commits. `README.md` explains all remaining work.
"""),
        nbf.new_code_cell("""from google.colab import drive, files
from pathlib import Path
import os, subprocess, sys

drive.mount('/content/drive')
REPO_URL = 'https://github.com/Fidan6557/build-gpt-from-scratch.git'
WORKSPACE = Path('/content/drive/MyDrive/HW1_Fidan_Baghirova_work')
ROOT = WORKSPACE / 'HW1_Fidan_Baghirova'
# Keep the same source while resuming an experiment. Enable only when you want
# to update an existing checkout before training; Git will preserve local edits.
UPDATE_CODE = False
WORKSPACE.mkdir(parents=True, exist_ok=True)
git_env = dict(os.environ, GIT_TERMINAL_PROMPT='0')

if not (ROOT / '.git').exists():
    if ROOT.exists() and any(ROOT.iterdir()):
        raise RuntimeError('This folder contains files without Git history. Choose a new WORKSPACE to preserve them.')
    subprocess.run(['git', '-c', 'credential.helper=', 'clone', REPO_URL, str(ROOT)],
                   env=git_env, check=True)
else:
    origin = subprocess.run(['git', 'remote', 'get-url', 'origin'], cwd=ROOT,
                            capture_output=True, text=True, env=git_env)
    if origin.returncode != 0:
        # Support Drive workspaces created by the earlier ZIP/bundle notebook.
        subprocess.run(['git', 'remote', 'add', 'origin', REPO_URL], cwd=ROOT, check=True)
    elif origin.stdout.strip().removesuffix('.git') != REPO_URL.removesuffix('.git'):
        raise RuntimeError('Existing workspace belongs to a different repository. Choose another WORKSPACE.')
    if UPDATE_CODE:
        subprocess.run(['git', '-c', 'credential.helper=', 'pull', '--ff-only', 'origin', 'master'],
                       cwd=ROOT, env=git_env, check=True)

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.chdir(ROOT)
if not (ROOT / 'tools/preflight.py').is_file():
    raise RuntimeError('This checkout predates preflight. Set UPDATE_CODE=True and rerun before training.')
revision = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], text=True).strip()
print('Source commit:', revision)
print(ROOT)
"""),
        nbf.new_code_cell("""# Colab already supplies a CUDA-capable PyTorch; keep that installation.
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                'numpy', 'matplotlib', 'reportlab', 'pymupdf', 'nbformat'], check=True)
import torch
assert torch.cuda.is_available(), 'Select T4 GPU in Runtime settings, then reconnect.'
print(torch.cuda.get_device_name(0))
subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], check=True)
subprocess.run([sys.executable, 'tools/preflight.py', '--device', 'cuda'], check=True)
"""),
        nbf.new_markdown_cell("""## Train and measure

This is the long-running cell. It uses the untouched official configs. Checkpoints and CSV logs remain in Drive; rerunning resumes from the latest saved evaluation. Keep failed runs as evidence. Timings and samples are generated from actual trained checkpoints.
"""),
        nbf.new_code_cell("""subprocess.run([sys.executable, 'tools/run_experiments.py', '--device', 'cuda'], check=True)
"""),
        nbf.new_markdown_cell("""## Review and personal reflection

Inspect `runs.csv`, the plots and `samples.txt`. Open `reflection_notes.json` in the Colab file browser and fill in your own answers. Each must cite your run/log/commit evidence. Set `reviewed_by_student` to true only after reviewing and understanding the work. Update `ai_disclosure.md` honestly. Make real commits during work on at least five different days; this notebook does not fabricate history.

Rerun the next cell after editing notes. Inspect all report pages for layout and numerical consistency before trying final packaging.
"""),
        nbf.new_code_cell("""subprocess.run([sys.executable, 'tools/build_artifacts.py', '--device', 'cuda'], check=True)
from IPython.display import display, Image, IFrame
display(Image(filename=str(ROOT / 'output/figures/validation_curves.png')))
display(Image(filename=str(ROOT / 'output/figures/scaling.png')))
import fitz
doc = fitz.open(ROOT / 'report.pdf')
print('Report pages:', len(doc))
assert len(doc) <= 4, 'Shorten personal notes to keep the main report within four pages.'
for page in doc:
    display(Image(data=page.get_pixmap(matrix=fitz.Matrix(1.2, 1.2)).tobytes('png')))
doc.close()
"""),
        nbf.new_markdown_cell("""## Download the real results

Download this workspace after training, even if personal reflection or multi-day history is unfinished. It includes actual logs, samples and the report. Checkpoints remain in Drive for restarts. The final homework ZIP is a separate step below.
"""),
        nbf.new_code_cell("""subprocess.run([sys.executable, 'tools/package_submission.py', '--workspace'], check=True)
files.download(str(ROOT / 'output/HW1_Fidan_Baghirova_workspace.zip'))
"""),
        nbf.new_code_cell("""# Remaining personal/history requirements are shown without failing the training notebook.
result = subprocess.run([sys.executable, 'tools/package_submission.py'])
if result.returncode == 0:
    files.download(str(ROOT / 'output/HW1_Fidan_Baghirova.zip'))
else:
    print('Training results are saved. Complete the listed requirements before final submission.')
"""),
    ]
    notebook = nbf.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "accelerator": "GPU", "colab": {"name": "HW1_Fidan_Baghirova_Colab.ipynb"}})
    nbformat.write(notebook, ROOT / "HW1_Fidan_Baghirova_Colab.ipynb")


if __name__ == "__main__":
    main()

