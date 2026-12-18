import runpy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from biomedqa.config import load_config, resolve
from biomedqa.data.pubmedqa import example_from_row
from biomedqa.data.splits import Splits, write_splits
from biomedqa.fileio import read_json
from biomedqa.hashing import sha256_file
from biomedqa.llm.cache import ResponseCache
from biomedqa.llm.fake import FakeClient
from biomedqa.prompts import get_prompt, v1, v3
from biomedqa.systems.runner import run_llm_split

experiment = runpy.run_path(str(resolve("scripts/run_v3_dev.py")))["run_experiment"]


@pytest.fixture
def batch(tmp_path, row_factory):
    train = [example_from_row(row_factory(i, lab)) for i, lab in enumerate(v3.ORDER, 10)]
    dev = [example_from_row(row_factory(101, "no")), example_from_row(row_factory(102, "yes"))]
    path = tmp_path / "splits.json"
    write_splits(path, Splits(tuple(e.pmid for e in train), ("101", "102"), ("200",)), {})
    fake = FakeClient('{"answer":"yes","rationale":"example","citations":[]}')
    fake.tokenizer = SimpleNamespace(
        apply_chat_template=lambda msgs, **kw: list(msgs[1]["content"])
    )
    fake.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=4096))
    return (
        fake,
        train,
        dev,
        load_config(resolve("configs/llm.yaml")),
        tmp_path / "out",
        ResponseCache(tmp_path / "cache"),
        path,
    )


def test_v3_registered_task_and_dev_lock():
    assert v3.TASK in resolve("docs/experiment-protocol.md").read_text(encoding="utf-8")
    for split in ("train", "test"):
        with pytest.raises(ValueError, match="restricted"):
            get_prompt("v3", split)
    assert (
        v3.build_messages("Q?")[1]["content"] == v3.TASK + "\n\nQuestion: Q?\n\n" + v1.INSTRUCTIONS
    )


def test_selection_is_balanced_and_disjoint(batch):
    _, train, dev, *_ = batch
    demos = v3.select_demos(train, dev)
    assert tuple(d.label for d in demos) == v3.ORDER
    assert demos == v3.select_demos(train[::-1], dev)
    for bad in [dev[0], replace(dev[0], pmid="999", question="  DOES   treatment 101 work? ")]:
        with pytest.raises(ValueError, match="insufficient"):
            v3.select_demos([*train[:-1], replace(bad, label="yes")], dev)


def test_v3_four_conditions_and_cache(batch):
    client, train, dev, _, out, *_ = batch
    result = experiment(*batch)
    assert len(client.calls) == 8
    assert len(result["files"]) == 12
    for name, digest in result["files"].items():
        assert sha256_file(out / name) == digest
    for i, msgs in enumerate(client.calls):
        body = msgs[1]["content"]
        assert body.count("Label:") == (6 if i >= 4 else 0)
        assert ("Documents:" in body) == (i % 4 >= 2)
        assert "CONCLUSION" not in body
        for ex in train:
            assert ex.context_text not in body
            assert (ex.question in body) == (i >= 4)
        assert dev[i % 2].question in body
    for system in ("closed_book", "oracle"):
        zero, six = [
            read_json(out / arm / system / "dev_run.json") for arm in ("zero_shot", "six_shot")
        ]
        assert zero["config_hash"] != six["config_hash"]
        assert six["config"]["demonstrations"]["labels"] == list(v3.ORDER)
        assert result["six_minus_zero"][system]["macro_f1_delta_pp"] == 0
    experiment(*batch)
    assert len(client.calls) == 8


def test_preflight_refuses_overflow_before_generation(batch):
    batch[0].model.config.max_position_embeddings = 513
    with pytest.raises(ValueError, match="context budget"):
        experiment(*batch)
    assert not batch[0].calls


def test_reject_nontraining_demo_before_generation(batch):
    client, train, dev, cfg, out, _, path = batch
    demos = list(v3.select_demos(train, dev))
    demos[0] = replace(demos[0], pmid="200")
    with pytest.raises(ValueError, match="demonstrations"):
        run_llm_split(
            "oracle",
            "dev",
            dev,
            client,
            {**cfg, "prompt_version": "v3"},
            out,
            splits_file=path,
            demos=demos,
        )
    assert not client.calls
