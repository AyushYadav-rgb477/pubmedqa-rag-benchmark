# Biomedical QA with Retrieval-Augmented Generation

**Research question.** On [PubMedQA](https://pubmedqa.github.io/) (yes / no / maybe), does
retrieval-augmented generation (RAG) over PubMed abstracts improve an open LLM compared with
closed-book answering? How do both compare with an oracle (gold abstract given) and with a
fine-tuned PubMedBERT classifier?

## Systems

| System | Input to the model | Phase |
|---|---|---|
| PubMedBERT classifier | question + gold abstract context, fine-tuned | 1 |
| Closed-book LLM | question only | 2 |
| Oracle LLM | question + the gold abstract context | 2 |
| RAG (BM25 + LLM) | question + top-k retrieved PubMed abstracts | 3 |

LLM: `Qwen/Qwen2.5-7B-Instruct` in 4-bit on a free Colab T4.

## Phase 3 RAG reader

[Open the RAG notebook in Colab](https://colab.research.google.com/github/AyushYadav-rgb477/pubmedqa-rag-benchmark/blob/main/notebooks/06_rag_dev_colab.ipynb).
Run Steps 1–6 on a T4 after completing the retrieval notebook below. Mount
the same Drive or upload `phase3_dev.zip` to the Files sidebar before Step 3.
The five dev runs reuse frozen rankings and V1 baselines. Match BM25, dense
and hybrid at depth 3 and compare hybrid depths 1, 3 and 5. Inspect
`packing.json` for missing evidence and `comparison.json` for paired results.
Drive stores results under `MyDrive/biomedqa/results/rag_dev`. Export a
completed run using Steps 1, 5 and 6 on CPU.

Keep the private review folder out of version control. Optional Step 7 scores
completed human annotations following the [claim review protocol](docs/experiment-protocol.md#phase-3-reader-and-claim-review-on-dev).
Question accuracy and citation validity alone do not measure factual support.

## Phase 3 retrieval and closed-book controls

[Open the Phase 3 notebook in Colab](https://colab.research.google.com/github/AyushYadav-rgb477/pubmedqa-rag-benchmark/blob/main/notebooks/05_phase3_dev_colab.ipynb).
Select a T4 GPU and run Steps 1–9. The notebook compares BM25, MedCPT with
FAISS and reciprocal rank fusion on a sampled PubMedQA corpus. It separately
scores four question-only decision rules on Qwen2.5 and SmolLM2. The
[registered protocol](docs/experiment-protocol.md#5-retrieval-and-rag)
describes the controls, corpus exclusions and ranking metrics.

Drive stores reports under `MyDrive/biomedqa/results/phase3` and cached
scores and vectors under `MyDrive/biomedqa/cache/phase3`. For a completed run
use Steps 1, 8 and 9 to verify and export on CPU. For local GPU execution
install `.[llm,corpus,retrieval,dev]`, then run the stages in order.

```bash
python scripts/run_phase3_dev.py retrieve
python scripts/run_phase3_dev.py qwen
python scripts/run_phase3_dev.py smol
python scripts/run_phase3_dev.py compare
```

Inspect `retrieval.json` for source recovery, `rankings.json` for ranked PMIDs
and scores, and `comparison.json` for paired control results against V1.
Generation with retrieved evidence and claim support evaluation remain separate
downstream experiments.

## V4 closed-book diagnostics

[Open the V4 notebook in Colab](https://colab.research.google.com/github/AyushYadav-rgb477/pubmedqa-rag-benchmark/blob/main/notebooks/04_v4_dev_colab.ipynb)
and run Steps 1–6 on a T4. A generates one label, B scores candidate labels,
C answers before explaining and D repeats A with three balanced demonstration sets.
Each condition uses the same 100 dev questions. See the
[protocol](docs/experiment-protocol.md#v4-closed-book-diagnostics-on-dev).

Drive stores outputs under `MyDrive/biomedqa/results/llm/v4` and resumable
responses under `MyDrive/biomedqa/llm_cache/v4`. Run Steps 1, 5 and 6 to
verify and export a completed session on CPU. The ZIP contains six sets of
predictions, metrics and run metadata, plus the paired comparison.
For a local GPU with the LLM and corpus extras, run `python scripts/run_v4_dev.py`.

## Results

Generated from the files in `results/` by `scripts/update_readme_results.py`; a test fails if
this table and the files disagree. No number here is typed by hand.

<!-- results:start -->
| System | Split | Accuracy (%) | Macro-F1 (%) | Runs | Parse failures | Source |
|---|---|---|---|---|---|---|
| Majority class (train) | dev | 55.0 [45.0, 65.0] | 23.7 [20.7, 26.3] | 1 run | 0 | [`results/baselines/majority/dev_metrics.json`](results/baselines/majority/dev_metrics.json) |
| PubMedBERT classifier | dev | 57.6 ± 5.1 | 41.0 ± 6.7 | 5 seeds | 0 | [`results/classifier/summary.json`](results/classifier/summary.json) |
| Closed-book LLM | dev | 13.0 [7.0, 20.0] | 9.6 [4.9, 14.8] | 1 run | 0 | [`results/llm/closed_book/dev_metrics.json`](results/llm/closed_book/dev_metrics.json) |
| Oracle LLM (gold abstract) | dev | 44.0 [35.0, 54.0] | 38.5 [29.9, 47.3] | 1 run | 0 | [`results/llm/oracle/dev_metrics.json`](results/llm/oracle/dev_metrics.json) |

Multi-seed rows: mean ± sample std over seeds. Single runs: value [95% bootstrap CI]. Dev selects settings, so dev numbers are optimistic; test is locked until Phase 4.
<!-- results:end -->

**Dev observations so far** (details: confusion matrices in each `dev_metrics.json`):

- The 4-bit Qwen2.5-7B with prompt v1 answers "maybe" for most dev questions, especially
  closed-book, while "maybe" is the rarest gold label. All its outputs were valid JSON, so this
  is the model hedging, not a parsing problem.
- Giving the gold abstract (oracle) raises both accuracy and macro-F1 well above closed-book,
  but the oracle LLM still does not beat the fine-tuned classifier on dev.
- Prompt v1 is frozen (protocol 4.2); it was not changed after seeing these results.

See the [paired error analysis and implementation plan](docs/retrieval-plan.md) for the
question-level changes, proposed experiments and release checks.

## How it is evaluated

- **Data:** 1000 expert-labelled PubMedQA questions. Test = the 500 official test questions,
  **locked in code** until the final run (Phase 4). The other 500 are split into train 400 and
  dev 100, stratified by label, seed 42. See the [data card](docs/data-card.md).
- **Metrics:** macro-F1 (primary) and accuracy over {yes, no, maybe}. Unparsable answers count as
  wrong, never dropped. 95% CIs by percentile bootstrap (10,000 resamples).
- **Pre-registration:** every choice that could be tuned on results is written in the
  [experiment protocol](docs/experiment-protocol.md) and committed before the run that uses it.

## Reproduce

Local (CPU: tests, splits, scoring):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
pip install -e ".[corpus]"
python scripts/make_splits.py          # must print "splits verified"
```

GPU steps run on Google Colab (T4) with the notebooks in `notebooks/`:

| Phase | Notebook | Writes |
|---|---|---|
| 1 | [`01_classifier_colab.ipynb`](notebooks/01_classifier_colab.ipynb) | `results/classifier/` |
| 2 | [`02_llm_colab.ipynb`](notebooks/02_llm_colab.ipynb) | `results/llm/` |
| 2.5 | [V3 zero-shot and balanced six-shot](notebooks/03_v3_dev_colab.ipynb) | `results/llm/v3/` |

The majority baseline runs on CPU: `python scripts/run_majority.py --split dev`.

### V3 zero-shot vs balanced six-shot

Open the [combined notebook](notebooks/03_v3_dev_colab.ipynb) on a T4 and run Steps 1–6.
It loads Qwen once for four dev runs. Each condition uses the same 100 questions.
Zero-shot and six-shot share the same instructions. Six-shot adds two training questions
per label and excludes dev PMIDs and normalized question matches. See the
[registered selection procedure](docs/experiment-protocol.md#amendments).

The runner checks context lengths before generation. Rerun after a disconnect to reuse
matching cached responses. To download a completed run, execute Steps 1, 5 and 6.
Extract `llm_v3_results.zip` under `results/llm/`. Each condition has a metrics file,
predictions and run metadata. The shared `comparison.json` records hashes and paired
six-shot minus zero-shot changes for each evidence condition. Keep the cache private.

On a compatible GPU with the LLM and corpus extras installed, run
`python scripts/run_v3_dev.py`. This command accepts no test split.

### Exploratory prompt v2

The [registered amendment](docs/experiment-protocol.md#amendments) changes the task
instructions only. Run both conditions on a GPU with the same model and decoding settings.

```sh
python scripts/run_llm.py --split dev --system closed_book --prompt-version v2
python scripts/run_llm.py --split dev --system oracle --prompt-version v2
```

The CLI defaults to v1. V2 uses its own cache keys and writes under `results/llm/v2/`.
Use `--limit 3` for a preview that populates only the response cache. Compare each system
to its own v1 baseline. V2 is restricted to dev and has no reported scores yet.

### Run integrity

Install the dataset extra with `pip install -e ".[corpus]"` for standalone scoring.
Run `python scripts/score.py <predictions.jsonl> --split dev` to check PMIDs and gold
labels against the pinned source. The first run needs a dataset download unless cached.
The source may cache the full archive. Application code selects rows by PMID before
converting examples or reading labels. The test lock still applies.

New classifier runs default to `results/classifier-verified/`. Use the same output
and checkpoint directories to resume. Each seed needs a valid `complete.json` with
matching artifact hashes, inputs and checkpoint settings. If a run is incomplete,
restore the original files or provide fresh directories. Historical results under
`results/classifier/` remain available for reporting.

Use one writer per output directory. Predictions and metadata are staged before
publication. Only consume a completed run with matching prediction and metrics hashes.
Rebuild the table: `python scripts/update_readme_results.py`.

## Project docs

- [Experiment protocol (pre-registration)](docs/experiment-protocol.md)
- [Data card](docs/data-card.md)
- [Design decisions (ADRs)](docs/decisions/)
- [Changelog](CHANGELOG.md)

## Credit

Individual re-implementation of a four-person course project (Deep Learning, Sitare University,
2026). All code in this repository was written for it.

## License

MIT, see [LICENSE](LICENSE).
