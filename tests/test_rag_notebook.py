import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from biomedqa.config import resolve
from biomedqa.fileio import read_json, write_json
from biomedqa.hashing import sha256_file
from biomedqa.systems.rag import CONDITIONS


def test_rag_export_without_model(tmp_path):
    cells = read_json(resolve("notebooks/06_rag_dev_colab.ipynb"))["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    assert len(code) == 7
    for src in code:
        compile(src, "colab", "exec")
    out = tmp_path / "results"
    report = {"files": {}, "references": {}, "runs": {}, "selected_hybrid_k": 1}
    for method, k in CONDITIONS:
        name = f"{method}_k{k}"
        metrics = {
            "n": 100,
            "split": "dev",
            "accuracy": 0,
            "macro_f1": 0,
            "per_class": {},
            "llm": {"n_fabricated_citations": 0},
        }
        report["runs"][name] = {
            **metrics,
            "packing": {"gold_included": 0, "wrong_with_gold": 0},
            "vs_closed": {"macro_f1_delta_pp": 0, "ci95_pp": {"macro_f1": [0, 0]}},
        }
        for suffix in ("dev_metrics.json", "dev_run.json", "dev_predictions.jsonl", "packing.json"):
            f = out / name / suffix
            write_json(f, metrics if suffix == "dev_metrics.json" else {})
            report["files"][name + "/" + suffix] = sha256_file(f)
    write_json(out / "comparison.json", report)
    write_json(out / "review/key.json", {})
    downloads = []
    env = dict(
        OUT=out,
        hashlib=hashlib,
        json=json,
        ZipFile=ZipFile,
        ZIP_DEFLATED=ZIP_DEFLATED,
        Path=lambda name: tmp_path / Path(name).name,
        files=SimpleNamespace(download=downloads.append),
    )
    exec(code[4], env)
    exec(code[5], env)
    with ZipFile(downloads[0]) as archive:
        assert len(archive.namelist()) == 21
        assert not any("review" in name for name in archive.namelist())
    (out / "dense_k3/packing.json").write_text("corrupt")
    with pytest.raises(ValueError, match="Changed result"):
        exec(code[5], env)
