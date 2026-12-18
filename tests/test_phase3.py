import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest

from biomedqa import phase3
from biomedqa.config import resolve
from biomedqa.data.pubmedqa import example_from_row
from biomedqa.data.splits import Splits, write_splits
from biomedqa.fileio import read_json
from biomedqa.llm import likelihood
from biomedqa.llm.cache import ResponseCache
from biomedqa.llm.fake import FakeClient
from biomedqa.retrieval import BM25, build_corpus, dense_search, evaluate, fuse, ranked_evidence
from biomedqa.scoring.report import gold_labels
from biomedqa.systems.controls import ORDERS, calibrate, prompt, run_controls


class Projected:
    def __init__(self, ids):
        self.ids = ids

    def select(self, positions):
        selected = [self.ids[i] for i in positions]
        assert 999 not in selected
        return Projected(selected)

    def select_columns(self, columns):
        if columns == "pubid":
            return {"pubid": self.ids}
        assert columns == ["pubid", "context"]
        return [
            {"pubid": p, "context": {"contexts": ["  topic   ", str(min(p, 4))]}} for p in self.ids
        ]


def test_corpus_projects_and_deduplicates():
    splits = Splits(("1",), ("2",), ("999",))
    docs = build_corpus(Projected([1, 2, 999]), Projected([1, 3, 4, 5, 999]), splits, 2)
    assert list(docs.values()) == ["topic 1", "topic 2", "topic 3", "topic 4"]
    with pytest.raises(ValueError, match="duplicate"):
        build_corpus(Projected([1, 2, 2]), Projected([]), splits, 0)


def test_search_and_metrics():
    idx = BM25({"11": "Beta alpha", "2": "alpha beta", "5": "gamma"})
    assert [p for p, _ in idx.search("ALPHA?", 2)] == ["2", "11"]
    assert idx.search("absent", 1) == []
    assert fuse([("2", 4), ("5", 3)], [("5", 1)], 2, 60)[0][0] == "5"
    report = evaluate({"2": [("5", 4), ("2", 3)], "3": []}, {"2", "5"})
    assert report["coverage"] == report["recall@3"] == 0.5
    assert report["mrr@100"] == 0.25 and not report["recall@1"]


def test_dense_order():
    pytest.importorskip("faiss")
    result = dense_search(
        ["9", "3", "1"],
        np.array([[1, 0], [1, 0], [0, 1]], dtype="f"),
        np.array([[1, 0]], dtype="f"),
        1,
    )
    assert result == [[("3", 1.0)]]


def test_evidence_respects_rank_and_budget():
    ex = SimpleNamespace(pmid="1", question="Question")
    tokenizer = SimpleNamespace(apply_chat_template=lambda msgs, **kw: list(msgs[1]["content"]))
    docs = {"1": "target", "2": "first", "3": "x" * 4096}
    rankings = {"1": [("2", 9), ("3", 8), ("1", 7)]}
    assert ranked_evidence(rankings, docs, tokenizer, 3)(ex) == (["2"], ["first"])
    assert ranked_evidence({"1": []}, docs, tokenizer, 1)(ex) == ([], [])
    with pytest.raises(ValueError, match="exceeds"):
        ranked_evidence(rankings, docs, tokenizer, 1, budget=513)(ex)


def test_controls_calibration_and_order():
    assert len(set(ORDERS)) == 6
    assert len({prompt("test", o)[1]["content"] for o in ORDERS}) == 6
    row = {"yes": 0.1, "no": 0.1, "maybe": 0.8}
    assert calibrate(row, row) == pytest.approx(dict.fromkeys(row, 1 / 3))


def test_dev_pipeline(tmp_path, row_factory, monkeypatch):
    pytest.importorskip("faiss")
    dev = [example_from_row(row_factory(p, ORDERS[0][p % 3])) for p in range(100, 200)]
    path = tmp_path / "split.json"
    write_splits(path, Splits(("1",), tuple(e.pmid for e in dev), ("999",)), {})
    client = FakeClient()
    client.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=4096))
    calls = []

    def tokenize(msgs, **kwargs):
        assert "CONCLUSION" not in str(msgs) and "Background" not in str(msgs)
        return [1, 2]

    client.tokenizer = SimpleNamespace(
        encode=lambda y, **kw: list(y), decode="".join, apply_chat_template=tokenize
    )

    def predict(model, prefix, options):
        calls.append(options)
        return {y: -float(i) for i, y in enumerate(options)}

    monkeypatch.setattr(likelihood, "sequence_scores", predict)
    monkeypatch.setattr(phase3, "encode", lambda texts, *a, **kw: np.eye(len(texts), dtype="f"))
    cfg = {
        "models": dict.fromkeys(phase3.MODELS, client.identity),
        "revision": "rev",
        "depth": 100,
        "batch_size": 2,
        "article": {},
        "query": {},
        "rrf_offset": 60,
    }
    out = tmp_path / "out"
    docs = {e.pmid: e.context_text for e in dev}
    phase3.retrieve(docs, {e.pmid: e.question for e in dev}, cfg, tmp_path / "vectors", out)
    cache = ResponseCache(tmp_path / "cache")
    for model in phase3.MODELS:
        preds = run_controls(client, dev, cache, out / model, "rev", path)
        assert preds["abc"][0].predicted == "yes"
        assert len(preds["permuted"][0].extra["by_order"]) == 6
        assert preds["calibrated"][0].extra["probabilities"] == pytest.approx(
            dict.fromkeys(ORDERS[0], 1 / 3)
        )
    assert len(calls) == 718
    with pytest.raises(ValueError, match="dev IDs"):
        run_controls(client, dev[:1], cache, out, "rev", path)
    with pytest.raises(ValueError, match="configuration"):
        run_controls(client, dev, cache, out / "qwen", "other", path)
    baseline = out / "qwen/abc"
    summary = phase3.summarize(out, gold_labels(dev), baseline)
    assert summary["retrieval"]["dense"]["recall@1"] == 1
    assert len(summary["files"]) == 27
    assert read_json(out / "comparison.json") == summary
    check_export(out, tmp_path)
    (out / "rankings.json").write_text("broken")
    with pytest.raises(ValueError, match="changed retrieval"):
        phase3.summarize(out, gold_labels(dev), baseline)


def check_export(out, tmp_path):
    cells = read_json(resolve("notebooks/05_phase3_dev_colab.ipynb"))["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    assert len(code) == 9
    for src in code:
        compile(src, "colab", "exec")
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
    exec(code[-2], env)
    exec(code[-1], env)
    with ZipFile(downloads[0]) as archive:
        assert len(archive.namelist()) == 28
        assert all(name.endswith((".json", ".jsonl")) for name in archive.namelist())
    target = out / "smol/neutral/dev_predictions.jsonl"
    original = target.read_bytes()
    target.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Changed artifact"):
        exec(code[-1], env)
    target.write_bytes(original)
    assert len(downloads) == 1
