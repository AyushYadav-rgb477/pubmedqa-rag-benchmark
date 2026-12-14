# From gold context to retrieved evidence

This is a proposal based on development results. Keep prompt v1 and its outputs intact.
Commit each experimental decision in the [protocol](experiment-protocol.md) before the
corresponding run. The official test set stays locked through Phase 3.

## What changed when the model received its own study?

Run `python scripts/compare_llm_dev.py` after installing the dev dependencies. The script
verifies file checksums, compares run settings and pairs predictions by PMID. It checks
agreement between saved gold labels. Independent validation against the dataset is still due.

| Gold | Wrong to correct | Correct to wrong | Both correct | Both wrong |
| --- | ---: | ---: | ---: | ---: |
| yes | 30 | 2 | 1 | 22 |
| no | 4 | 0 | 0 | 30 |
| maybe | 1 | 2 | 8 | 0 |
| All | 35 | 4 | 9 | 52 |

Derived from [closed-book predictions](../results/llm/closed_book/dev_predictions.jsonl)
and [oracle predictions](../results/llm/oracle/dev_predictions.jsonl).
Accuracy gained 31 percentage points. The net change for true `maybe` questions was negative.
The [closed-book metrics](../results/llm/closed_book/dev_metrics.json) show 94 predictions
of `maybe` against 11 gold examples. The [oracle metrics](../results/llm/oracle/dev_metrics.json)
show 62. Both runs parsed cleanly. Retrieval and factual support remain unmeasured.

Inspect PMID 9444542 in the two files. The oracle rationale describes a negative finding,
then stresses uncertainty and chooses `maybe` while the gold label is `no`. One hypothesis is
that v1 conflates uncertainty about a study with the direction of its reported conclusion.
The supplied context also excludes conclusions. Review whether context alone resolves each
disagreement. Never automatically map a non-significant result to `no`.

## Phase 3 work in dependency order

### 1. Protect inputs and run artifacts

- Select allowed rows by PMID before reading label or conclusion columns. Test with a fake
  dataset that raises if a forbidden field is accessed. Verify split coverage and gold labels
  against the pinned source before scoring or replacing any output.
- Resume training only when model, seed, config, dataset revision, split hashes, predictions
  and requested checkpoints all match. Stage each run in a fresh directory and publish a
  completion manifest last. Test missing checkpoints, stale configs and interrupted writes.

### 2. Diagnose the reader on dev

- Keep v1 as the primary reference. Register one exploratory v2 with explicit definitions
  for affirmative, negative and unresolved study conclusions. Ask for a study-specific
  decision and forbid invented citations. Keep the output schema unchanged.
- Run both evidence conditions for v2 with identical model revision, quantization, decoding
  and dev IDs. Use separate cache keys and output paths. Review per-class recall, especially
  negative and inconclusive questions, macro-F1, accuracy, invalid answers and paired changes.
  Do not reward simply lowering the frequency of `maybe`. Publish regressions too.
- Preserve v1 for the main retrieval comparison. Any v2 RAG comparison needs a matching v2
  closed-book control. Treat dev-informed changes as exploratory.

### 3. Build and evaluate BM25 before generation

- Freeze a versioned PubMed corpus with a source manifest, usage terms, PMID deduplication,
  document hashes and deterministic preprocessing. Use context-only text for benchmark
  articles. Exclude question titles, labels, conclusions and duplicate full abstracts that
  could leak the answer. Keep corpus preparation separate from QA labels. If locked articles
  cannot be included safely, document coverage and freeze the test build recipe for Phase 4.
- Query with question text alone. Never use the question PMID to select or inject evidence.
  Save ranked PMIDs and scores, break ties deterministically and test empty results.
  Report gold PMID coverage, Recall@1/3/5 and reciprocal rank with missing PMIDs scored zero.
  Gold PMID retrieval is a proxy for relevance. Other studies may also support the answer.
- Register the candidate depths and token budget before runs. Choose the smallest depth
  tied for best dev macro-F1 among the registered RAG runs. Log truncation and evaluate
  whether the gold context actually reached the model after packing.
- Add a retrieval evidence function to the shared runner. Record index hash, prompt hash,
  ordered evidence IDs and effective decoding settings. Check citation numbering after
  truncation. Separate retrieval misses from wrong answers despite a gold hit.

### 4. Score factual support for every condition

- Freeze a common reference packet per question independently of system outputs. Start
  with the source study context. Scope the result to support within this packet.
  Missing support does not establish real-world falsehood.
- Split rationales into atomic factual claims. Mask system names and citation markers.
  Pilot independent double annotation on dev, report agreement, adjudicate disagreements
  and freeze the rubric before test. Use automated entailment only after validation against
  human judgments. Evaluate citation validity and citation support separately.
- Compute unsupported-claim rate as (contradicted + insufficient evidence) / all factual
  claims. Report both components, claim counts, empty rationales, invalid outputs and the
  fraction of questions with claims. A zero denominator is undefined. Audit missing answers
  so silence cannot appear to improve factuality.

## Phase 4 release decision

Freeze configs, checkpoint selection, index, rubric and scoring code. Dry-run one command
on dev with all systems. Require explicit test authorization for the final run. Preserve
macro-F1 as the registered primary QA metric and report accuracy and unsupported-claim rate
alongside it. Compute RAG minus closed-book deltas with paired question bootstrap intervals,
resampling whole questions and recomputing claim ratios. Report undefined replicates.
Describe uncertainty when intervals cross zero. Publish negative results and examples of
retrieval misses, reader mistakes and unsupported claims.

For each task use an isolated branch, a focused conventional commit, tests and a reviewable
diff. Require lint, format, CPU tests and a small integration run before merging. Keep model
weights, caches, raw corpora and credentials out of Git. Record environment versions and
artifact hashes for GPU runs. Use the phase PR for CI and review before merging into main.
