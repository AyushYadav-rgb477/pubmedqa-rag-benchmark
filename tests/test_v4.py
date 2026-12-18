import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from biomedqa.config import load_config, resolve
from biomedqa.data.pubmedqa import example_from_row
from biomedqa.data.splits import Splits, write_splits
from biomedqa.fileio import read_json
from biomedqa.hashing import sha256_file
from biomedqa.io import read_predictions
from biomedqa.labels import LABELS
from biomedqa.llm import likelihood
from biomedqa.llm.cache import ResponseCache
from biomedqa.llm.fake import FakeClient
from biomedqa.prompts import v3
from biomedqa.systems.v4 import FIRST, conditions, messages, parse, run_experiment


@pytest.fixture
def batch(tmp_path, row_factory, monkeypatch):
    train = [example_from_row(row_factory(i, lab)) for i, lab in enumerate(v3.ORDER * 4, 10)]
    dev = [example_from_row(row_factory(101, "no")), example_from_row(row_factory(102, "yes"))]
    path = tmp_path / "splits.json"
    write_splits(path, Splits(tuple(e.pmid for e in train), ("101", "102"), ("200",)), {})
    client = FakeClient(lambda m: "no\nExplanation." if FIRST in m[1]["content"] else "yes")
    client.tokenizer = SimpleNamespace(
        apply_chat_template=lambda m, **kw: list(m[1]["content"]),
        encode=lambda y, **kw: [LABELS.index(y)],
        decode=lambda ids: LABELS[ids[0]],
    )
    client.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=4096))
    scores = {"yes": -10.0, "no": -1.0, "maybe": -3.0}
    monkeypatch.setattr(likelihood, "sequence_scores", lambda *_: scores)
    return (
        client,
        train,
        dev,
        load_config(resolve("configs/v4.yaml")),
        tmp_path / "out",
        ResponseCache(tmp_path / "cache"),
        path,
    )


def test_balanced_sets_are_distinct_and_question_only(batch):
    _, train, dev, *_ = batch
    arms = conditions(train, dev, 3)
    assert arms == conditions(train[::-1], dev, 3)
    assert arms["D1"] == v3.select_demos(train, dev)
    assert len({d.pmid for demos in arms.values() for d in demos}) == 18
    assert messages("Q", "A", ()) == messages("Q", "B", ())
    for arm, demos in arms.items():
        text = messages(dev[0].question, arm, demos)[1]["content"]
        if demos:
            assert tuple(d.label for d in demos) == v3.ORDER
        assert text.count("Label:") == len(demos)
        assert "CONCLUSION" not in text
        assert all(e.context_text not in text for e in train + dev)


def test_runs_and_resume(batch, monkeypatch):
    client, _, _, cfg, out, *_ = batch
    summary = run_experiment(*batch)
    assert list(summary["runs"]) == ["A", "B", "C", "D1", "D2", "D3"]
    assert len(summary["files"]) == 18
    assert all(sha256_file(out / name) == h for name, h in summary["files"].items())
    assert summary["D"]["accuracy"] == {"mean": 0.5, "std": 0}
    assert summary["versus_A"]["B"]["totals"]["fixed"] == 1
    assert summary["versus_A"]["C"]["totals"]["regressed"] == 1
    pred = read_predictions(out / "B/dev_predictions.jsonl")[0]
    assert pred.predicted == "no" and sum(pred.extra["probabilities"].values()) == pytest.approx(1)
    assert not pred.evidence_ids
    assert read_predictions(out / "C/dev_predictions.jsonl")[0].extra["rationale"] == "Explanation."
    monkeypatch.setattr(likelihood, "sequence_scores", lambda *_: pytest.fail("cache miss"))
    run_experiment(*batch)
    assert len(client.calls) == 10
    assert read_json(out / "B/dev_run.json")["cache_hits"] == 2
    cfg["dataset_revision"] = "changed"
    with pytest.raises(ValueError, match="different configuration"):
        run_experiment(*batch)


def test_preflight(batch):
    client, train, *_ = batch
    train[0] = replace(train[0], pmid="200")
    with pytest.raises(ValueError, match="train IDs"):
        run_experiment(*batch)
    train[0] = replace(train[0], pmid="10")
    client.model.config.max_position_embeddings = 513
    with pytest.raises(ValueError, match="context budget"):
        run_experiment(*batch)
    assert not client.calls


def test_notebook_export_and_tamper_detection(batch, row_factory, tmp_path):
    client, train, _, cfg, out, cache, path = batch
    dev = [example_from_row(row_factory(i, LABELS[i % 3])) for i in range(100, 200)]
    write_splits(
        path, Splits(tuple(e.pmid for e in train), tuple(e.pmid for e in dev), ("200",)), {}
    )
    run_experiment(client, train, dev, cfg, out, cache, path)
    cells = read_json(resolve("notebooks/04_v4_dev_colab.ipynb"))["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    for source in code:
        compile(source, "colab", "exec")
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
        assert len(archive.namelist()) == 19
        assert "v4/comparison.json" in archive.namelist()
    (out / "B/dev_predictions.jsonl").write_text("corrupt")
    with pytest.raises(ValueError, match="Checksum"):
        exec(code[-1], env)
    assert len(downloads) == 1


def test_formats_and_numeric_stability():
    assert parse("A", "yes\nno")[0] == "invalid"
    assert parse("C", "not yes\nno")[0] == "invalid"
    assert parse("C", "YES\nno")[0] == "yes"
    assert parse("B", '{"yes":-9999,"no":-9999,"maybe":-10001}')[0] == "yes"
    with pytest.raises(ValueError, match="finite"):
        likelihood.normalize({"yes": 0, "no": -1, "maybe": math.nan})


def test_causal_shift_and_multitoken_score():
    torch = pytest.importorskip("torch")

    class Toy:
        device = "cpu"

        def __call__(self, input_ids, use_cache):
            return SimpleNamespace(logits=torch.nn.functional.one_hot(input_ids, 3).float())

    hit = 1 - math.log(math.e + 2)
    assert likelihood.sequence_scores(Toy(), [2, 1], {"x": [1], "y": [0]}) == pytest.approx(
        {"x": hit, "y": hit - 1}
    )
    assert likelihood.sequence_scores(Toy(), [2, 1], {"x": [1, 1], "y": [0, 0]}) == pytest.approx(
        {"x": 2 * hit, "y": 2 * hit - 1}
    )
