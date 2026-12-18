import json
import subprocess
import sys

from biomedqa.config import REPO_ROOT


def test_summary_in_kernel_without_editable_install(tmp_path):
    notebook = REPO_ROOT / "notebooks/02_llm_colab.ipynb"
    cells = json.loads(notebook.read_bytes())["cells"]
    index = next(i for i, c in enumerate(cells) if c["source"][0].startswith("## Step 10:"))
    summary = "".join(cells[index + 1]["source"])
    script = (
        f"REPO_DIR = {str(REPO_ROOT)!r}\n"
        f"RUN_DIR = {str(REPO_ROOT / 'results/llm')!r}\n"
        "PROMPT_VERSION = 'v1'\n" + summary + "\nassert len(artifacts) == 6\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", script], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
