from types import SimpleNamespace

import pytest

from biomedqa.config import load_config, resolve
from biomedqa.data.pubmedqa import example_from_row
from biomedqa.data.splits import Splits, write_splits
from biomedqa.fileio import read_json, write_json
from biomedqa.hashing import config_hash, sha256_bytes, sha256_file
from biomedqa.llm.cache import ResponseCache
from biomedqa.llm.fake import FakeClient
from biomedqa.retrieval import evaluate, fuse
from biomedqa.schema import Prediction
from biomedqa.scoring.claims import prepare_review, score_review
from biomedqa.systems.rag import load_rankings, paired_stats, run_reader, selected_depth


@pytest.fixture
def setup(tmp_path, row_factory):
    dev = [example_from_row(row_factory(i, label)) for i, label in [(10, "yes"), (20, "no")]]
    split = tmp_path / "split.json"
    write_splits(split, Splits(("1",), ("10", "20"), ("99",)), {})
    docs = {"1": "first", "10": "x" * 4096, "20": "third"}
    questions = {e.pmid: e.question for e in dev}
    cfg = {"rrf_offset": 60}
    hits = [["1", 3], ["10", 2], ["20", 1]]
    merged = fuse(hits, hits, 100, 60)
    ranks = {
        name: {i: rows for i in questions}
        for name, rows in [("bm25", hits), ("dense", hits), ("hybrid", merged)]
    }
    source = {
        "config": cfg,
        "questions_sha256": config_hash(questions),
        "documents": {p: sha256_bytes(t.encode()) for p, t in docs.items()},
    }
    metrics = {m: evaluate(rows, docs) for m, rows in ranks.items()}
    for f, data in [
        ("corpus.json", source),
        ("rankings.json", ranks),
        ("retrieval.json", {"metrics": metrics}),
    ]:
        write_json(tmp_path / f, data)
    write_json(
        tmp_path / "comparison.json",
        {
            "retrieval": metrics,
            "files": {
                f: sha256_file(tmp_path / f)
                for f in ("corpus.json", "rankings.json", "retrieval.json")
            },
        },
    )
    inputs = load_rankings(tmp_path, questions, cfg)
    refs = {
        s: [Prediction(e.pmid, e.label, "no", "", "ok", s, "hash") for e in dev]
        for s in ("oracle", "closed_book")
    }
    client = FakeClient('{"answer":"yes","rationale":"Result [1].","citations":[1,9]}')
    client.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=4096))
    client.tokenizer = SimpleNamespace(
        apply_chat_template=lambda msgs, **kw: list(msgs[1]["content"])
    )
    return (
        client,
        dev,
        docs,
        inputs,
        load_config(resolve("configs/llm.yaml")),
        refs,
        ResponseCache(tmp_path / "cache"),
        tmp_path / "rag",
        split,
    )


def test_rag_and_resume(setup):
    client, dev, _, _, _, refs, _, out, _ = setup
    runs, report = run_reader(*setup)
    assert len(client.calls) == 2
    assert all("CONCLUSION" not in str(call) and "third" not in str(call) for call in client.calls)
    assert report["selected_hybrid_k"] == 1
    assert (
        selected_depth(
            {
                "hybrid_k1": {"macro_f1": 0.1},
                "hybrid_k3": {"macro_f1": 0.4},
                "hybrid_k5": {"macro_f1": 0.4},
            }
        )
        == 3
    )
    assert len(report["files"]) == 20
    for f, digest in report["files"].items():
        assert sha256_file(out / f) == digest
    assert report["runs"]["hybrid_k3"]["packing"]["gold_retrieved"] == 2
    assert report["runs"]["dense_k3"]["packing"]["gold_included"] == 0
    assert report["runs"]["bm25_k3"]["llm"]["n_fabricated_citations"] == 2
    assert read_json(out / "hybrid_k5/packing.json")["10"]["cited_pmids"] == ["1"]
    assert paired_stats(refs["oracle"], refs["oracle"][::-1])["ci95_pp"]["accuracy"] == [0, 0]
    run_reader(*setup)
    assert len(client.calls) == 2
    assert len(runs) == 7 and len(dev) == 2


def test_guard_before_generation(setup, tmp_path):
    client, dev, docs, *_ = setup
    with pytest.raises(ValueError, match="inputs differ"):
        load_rankings(tmp_path, {}, {"rrf_offset": 60})
    write_json(tmp_path / "rankings.json", {})
    with pytest.raises(ValueError, match="changed Phase 3"):
        load_rankings(tmp_path, {}, {"rrf_offset": 60})
    docs["1"] = "tampered"
    with pytest.raises(ValueError, match="corpus"):
        run_reader(*setup)
    dev.pop()
    with pytest.raises(ValueError, match="dev IDs"):
        run_reader(*setup)
    assert not client.calls


def test_blinding_and_scoring(setup, tmp_path):
    runs, _ = run_reader(*setup)
    folder = prepare_review(setup[1], runs, tmp_path / "review")
    items = read_json(folder / "template.json")
    assert len(items) == 14
    assert all(
        "system" not in i and "[1]" not in i["rationale"] and "CONCLUSION" not in i["context"]
        for i in items
    )
    with pytest.raises(ValueError, match="unfinished"):
        score_review(folder, items)
    for i in items:
        i["reviewed"] = True
        if i["rationale"]:
            i["claims"] = [
                {"text": "one", "verdict": "insufficient"},
                {"text": "two", "verdict": "supported"},
            ]
    result = score_review(folder, items)
    assert result["closed_book"]["unsupported_rate"] is None
    assert result["dense_k3"]["unsupported_rate"] == 0.5
    assert result["hybrid_k1"]["vs_closed"]["undefined_resamples"] == 10000
    with pytest.raises(ValueError, match="missing"):
        score_review(folder, items[:-1])
    items[0]["question"] = "changed"
    with pytest.raises(ValueError, match="changed"):
        score_review(folder, items)
