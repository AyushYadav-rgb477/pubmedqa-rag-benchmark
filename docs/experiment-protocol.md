# Experiment protocol (pre-registration)

This file records every design choice that could be tuned on results, **before** the run that
uses it. Each section is committed before its run; the git history is the timestamp.
Changes after a run must be added as a dated amendment with the reason, never silently edited.

## 0. Research question and hypotheses

- **RQ.** On PubMedQA (yes / no / maybe), does RAG over PubMed abstracts improve an open LLM
  compared with closed-book answering? How do both compare with an oracle (gold abstract) and a
  fine-tuned PubMedBERT classifier?
- **Primary metric:** macro-F1 over {yes, no, maybe}. **Secondary:** accuracy.

## 1. Data and splits

_Registered 2026-11-23, before any split was created._

- **Questions:** Hugging Face `qiaojin/PubMedQA`, config `pqa_labeled` (1000 expert-labelled
  questions), revision `9001f2853fb87cab8d220904e0de81ac6973b318`. Gold label = `final_decision`.
- **Test (500):** the official PubMedQA test PMIDs, i.e. the keys of `data/test_ground_truth.json`
  in `github.com/pubmedqa/pubmedqa` at commit `1cbae8e92f72f20c8d3747cbb3bf5bc53554d997`
  (downloaded file SHA-256 `939fe566f09017d13b1ca64d2ddfee0bc2374b366048152997669cccedc44d51`).
  Only the keys were kept (`splits/official_test_pmids.txt`); the labels in that file were
  discarded without being read.
- **Train (400) / dev (100):** the remaining 500 questions, stratified by gold label, seed 42.
  Algorithm (in `biomedqa.data.splits`): dev size per class by largest-remainder proportional
  allocation of 100; within each class (order yes, no, maybe) the PMIDs are sorted numerically and
  permuted with `numpy.random.default_rng(42)`; the first n go to dev, the rest to train.
- **Integrity:** `splits/pqa_labeled_splits.json` stores sorted IDs per split and SHA-256 of
  `"\n".join(sorted_ids) + "\n"`. Re-creating the splits raises if the result differs.
- **Test-set lock:** code refuses to load or score test IDs unless `allow_test=True` /
  `--allow-test` is passed. This flag is used only in Phase 4.

## 2. Scoring

_Registered 2026-11-23, before any system was scored._

- **Labels:** {yes, no, maybe}. Any output that cannot be mapped to one of them gets the
  prediction `invalid` and parse status `failed`.
- **Parse failures count as wrong; they are never dropped.** Accuracy: `invalid` is wrong.
  Macro-F1 is the unweighted mean of F1 over the three real labels with `zero_division=0`;
  an `invalid` prediction is a false negative for the gold class and a false positive for no class.
  The confusion matrix has gold rows (yes, no, maybe) and predicted columns
  (yes, no, maybe, invalid). The parse-failure count is reported separately.
- **Primary metric:** macro-F1 (the classes are imbalanced, `maybe` is rare).
  **Secondary:** accuracy, per-class precision / recall / F1.
- **Uncertainty:** percentile bootstrap 95% CI, 10,000 resamples of questions with replacement,
  `numpy.random.default_rng(42)`, for accuracy and macro-F1.

## 3. Classifier baseline (PubMedBERT)

_Registered 2026-11-23, before any training run._

- **Model:** `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`, revision
  `e1354b7a3a09615f6aba48dfad4b7a613eef7062`, sequence-classification head with 3 labels
  (yes=0, no=1, maybe=2).
- **Input:** pair (question, context), context = the abstract's context paragraphs joined by a
  space, in dataset order. `long_answer` (the article's conclusion) is **never** used: it nearly
  states the answer. Max length 512, truncation `only_second` (the context is truncated, never the
  question).
- **Training:** AdamW, learning rate 2e-5, weight decay 0.01, linear schedule with 10% warmup,
  effective batch size 16 (per-device 8 x gradient accumulation 2), 10 epochs, fp16 on GPU,
  gradient clipping at 1.0, no class weighting. Train on the 400 train questions only.
- **Seeds:** 0, 1, 2, 3, 4 (each controls head init, data order and dropout).
- **Model selection:** after every epoch, score dev; keep the epoch with the highest dev macro-F1,
  ties to the earlier epoch. That checkpoint is saved (Google Drive, not git) for Phase 4.
- **Reported:** per seed, dev metrics of the selected epoch with bootstrap CI; across seeds,
  mean and sample standard deviation (ddof=1) of dev accuracy and macro-F1.
- **Known bias:** dev is used both to pick the epoch and to report the score, so dev numbers
  are optimistic. The clean estimate is the locked test set in Phase 4.

## 4. LLM systems: closed-book, oracle and majority baseline

_Registered 2026-11-23, before any LLM run._

### 4.1 Model and decoding

- **Model:** `Qwen/Qwen2.5-7B-Instruct`, revision `a09a35458c702b33eeacc393d103063234e8bc28`.
- **Quantization:** bitsandbytes 4-bit NF4, compute dtype float16 (the T4 has no bfloat16),
  no double quantization; `device_map = {"": 0}` (whole model on the GPU).
- **Decoding:** greedy. The model's own `generation_config.json` (sampling with temperature 0.7,
  top-p 0.8, top-k 20, repetition penalty 1.05) is overridden: `do_sample=False`, `num_beams=1`,
  `repetition_penalty=1.0`, `max_new_tokens=512`. One question per forward pass (batch size 1,
  no padding effects).
- **Chat format:** the tokenizer's chat template with a system message and
  `add_generation_prompt=True`.

### 4.2 Prompt v1 (frozen)

The exact text lives in `src/biomedqa/prompts/v1.py`; a test checks it equals the text below.
Any change makes a new prompt version (v2, ...) recorded as an amendment, never an edit of v1.

System message:

```text
You are a biomedical research assistant. You answer research questions about PubMed studies with yes, no, or maybe.
```

User message (the `Documents` block is present only when documents are given):

```text
Answer the research question with yes, no, or maybe.

Documents:
[1] <document text>
[2] <document text>

Question: <question>

Respond with only a JSON object with these keys:
"answer": "yes", "no", or "maybe"
"rationale": one or two sentences explaining the answer
"citations": a list of the document numbers that support the answer, for example [1]; use [] if no documents are given or none support the answer
```

- **Closed-book:** no `Documents` block.
- **Oracle:** one document, `[1]` = the question's own abstract context (paragraphs joined by a
  space, conclusion / `long_answer` excluded), the same text the classifier sees.
- Phase 3 RAG uses the same prompt with k retrieved documents.

### 4.3 Parsing (decided before seeing any model output)

1. Strip Markdown code fences; take the first balanced `{...}` object in the output; `json.loads`.
2. `answer`: lowercase, strip spaces and trailing punctuation; must be yes / no / maybe.
3. **Regex fallback:** if step 1 fails, read only an `"answer": "<value>"` field with a regex.
   Recorded as `parse_method = regex_fallback` and counted in every report. A yes / no / maybe
   anywhere else in free text is **never** taken as the answer.
4. Otherwise the prediction is `invalid` (counts as wrong, section 2).
5. `citations`: accepted as integers or strings such as `"2"` or `"[4]"`. A citation outside
   1..n_documents is **fabricated** (in closed-book every citation is fabricated). Unreadable
   citation entries are counted separately. Citations never change the answer or the score.

### 4.4 Reported per LLM run

All section 2 metrics, plus: parse failures, regex-fallback count, outputs that hit the
512-token limit, share of answers with at least one citation, number of fabricated citations
and of questions with at least one fabricated citation.

### 4.5 Response cache

Responses are cached on disk keyed by SHA-256 over: model name, revision, quantization settings,
generation settings, prompt version and the full chat messages. Writes are atomic. The cache
only avoids recomputation; with greedy decoding a cached and a fresh response are meant to be
identical. Library versions are recorded in every run file.

### 4.6 Majority-class baseline

Predicts, for every question, the most frequent gold label in the **train** split (ties to the
earlier label in yes, no, maybe order). Scored on dev like every other system; a floor for
interpreting the other numbers. No GPU.

## 5. Retrieval and RAG

### Phase 3 retrieval and stronger closed-book controls

Run on the registered development questions only. The immutable dataset and
model revisions live in `configs/data.yaml`, `configs/phase3.yaml` and
`configs/llm.yaml`. Preserve V1 as the primary reference.

**Corpus.** Start with the train and dev contexts from pqa_labeled. Add
10,000 pqa_unlabeled distractors after excluding all benchmark PMIDs.
Within each source sort by SHA-256 of UTF-8 `42:<PMID>`, keep the first
nonempty occurrence of each case-folded, whitespace-normalized context
and reject duplicate source IDs. Index context paragraphs only. Exclude
titles, questions, decisions and long answers. Record document hashes and
numeric PMID order. See the [data card](data-card.md) and
[NLM usage notice](https://www.ncbi.nlm.nih.gov/home/about/policies/).
Keep text, vectors and weights out of exports. This is a sampled benchmark
corpus. Revisit the corpus recipe separately before authorized test evaluation.

**Retrieval.** Use only question text. BM25 uses unique case-folded query
terms, Unicode alphanumeric runs, k1=1.5, b=0.75 and positive log1p IDF.
Use the [MedCPT query encoder](https://huggingface.co/ncbi/MedCPT-Query-Encoder)
and [article encoder](https://huggingface.co/ncbi/MedCPT-Article-Encoder)
with an empty article title. Take CLS vectors at 64 and 512 token limits
respectively. Search via exact inner product in FAISS. Fuse the top 100
per method with equal-weight reciprocal rank fusion, offset 60, one-based
ranks. Resolve score ties by ascending numeric PMID. Report source PMID
coverage, Recall@1/3/5/10 and MRR@100 over all dev questions, assigning
zero to absent hits. Source recovery is a proxy for relevance.

**Reader diagnostics.** Run the same four question-only controls on Qwen
and SmolLM2 in 4-bit NF4. Sum continuation log probabilities as in V4-B,
then normalize over the candidates. Use a neutral question with literal
labels, fixed letters (A yes, B no, C maybe), and all six letter mappings
with equal weight after mapping back to labels. For the fourth control
divide each order's label weights by its mean weights on `N/A`, `[MASK]`
and the empty question, renormalize per order, then average. Resolve ties
in yes, no, maybe order. No gold labels enter the priors. Compare every arm
to V1 by paired PMID with macro-F1, accuracy, class counts, fixes and
regressions. Multiple mappings reuse the same questions. These exploratory
runs do not establish factuality or a benefit from retrieved evidence.

**Downstream handoff.** For a future V1 hybrid reader, freeze candidate
depths 1, 3 and 5 with a 4096-token total budget including 512 reserved
output tokens. Pack complete documents in ranked order until the first
overflow. Log requested and included IDs separately. Select the smallest
depth tied for highest dev macro-F1. Run generation and claim annotation
separately from these retrieval and closed-book diagnostics.

### Phase 3 reader and claim review on dev

After inspecting retrieval metrics, add exploratory BM25 and dense controls
at depth 3 alongside the registered hybrid sweep. Compare all five runs
against the frozen V1 closed-book and oracle predictions on identical PMIDs.
Use V1 Qwen, its original JSON prompt and greedy decoding. No question-only
calibration is applied to evidence runs. Report paired fixes, regressions,
accuracy and macro-F1 changes in percentage points with percentile intervals
from 10,000 paired question resamples using seed 42. Report both retrieval
and packing misses. An included source article does not guarantee support.
The chosen depth is exploratory because selection and comparison reuse dev.

For each question across all seven systems, give reviewers the same question
and source abstract context without the conclusion. Keep the private review
directory out of the ZIP and Git. Copy the template before editing. Two
reviewers should independently pilot the same items, agree on atomic claim
boundaries, measure verdict agreement and adjudicate conflicts before scoring.
Reviewers must never see the mapping key or the system outputs side by side.
Remove citation markers from the review text. Do not infer a system from style.

Split the rationale into minimal checkable statements, preserving population,
direction, quantities and negation. Enter each as an object in `claims` with
`text` and one `verdict`. Use `supported` when the context entails it,
`contradicted` when the context conflicts with it, and `insufficient` when
the context cannot resolve it. Skip pure opinions or uncertainty without
factual content. Mark every item `reviewed` as true, including empty lists.
Save the final same-ID list as `adjudicated.json` beside `template.json`.

Score (contradicted + insufficient) / all factual claims. A zero denominator
is undefined. Report empty rationales, invalid answers, question coverage,
and paired rate changes against closed-book with the same bootstrap settings.
This measures support within a fixed packet. Citation numbering alone cannot
establish entailment or real-world truth.

## 6. Test-set evaluation

_To be written before Phase 4. The test split stays locked until then._

## Amendments

### 2026-12-14 — Exploratory zero-shot prompt v2

The v1 [closed-book](../results/llm/closed_book/dev_metrics.json) and
[oracle](../results/llm/oracle/dev_metrics.json) dev outputs motivated this amendment.
We have already seen those results. Keep v1 as the reference for the primary retrieval
comparison. Test whether explicit label definitions improve recognition of negative
findings without sacrificing recognition of inconclusive findings.

Use the same dev PMIDs, Qwen revision, quantization, greedy decoding, evidence conditions,
system message, JSON schema and parser as section 4. Replace only the first task line in
the user message with the following text. Preserve the blank line before the next block.

```text
Predict the study's answer to the exact research question. Check the population, comparison, outcome and any negation in the question.
Choose "yes" when the study supports an affirmative answer.
Choose "no" when the study supports a negative answer.
Choose "maybe" when the study leaves the question unresolved or reports conflicting findings.
Distinguish your own uncertainty from an inconclusive study. A limitation alone does not make a clear finding inconclusive. A non-significant result alone does not establish absence of an effect.
Use the supplied documents when available. Without documents, give your best estimate from prior knowledge and acknowledge uncertainty in the rationale. Never invent study details or citations.
```

Run both systems on dev only. No demonstrations or changes to class priors. Preserve
separate outputs for each prompt. Within each evidence condition report v2 minus v1
macro-F1, accuracy, per-class recall, predicted label counts, invalid outputs, fabricated
citations and paired fixes and regressions. Report all conditions even if scores fall.
Fewer "maybe" predictions alone do not demonstrate improvement. This experiment does
not measure retrieval or claim support. Any further wording change gets a new version.

### 2026-12-16 — V3 zero-shot and balanced six-shot on dev

V2 closed-book predicted the same label throughout dev. This exploratory follow-up
tests question-focused wording and a separate intervention with six labeled questions.
Freeze the V1 system message, document format, JSON instructions, parser, Qwen revision,
4-bit configuration and greedy decoding from section 4. Replace the V1 task with

```text
Answer the exact question, including any negation, for the population and outcome asked about.
Choose "yes" for an affirmative answer and "no" for a negative answer.
Choose "maybe" when the evidence itself leaves the question open.
Use supplied documents when present. Otherwise make your best judgment from biomedical knowledge. Keep personal uncertainty in the rationale. Only describe study findings or cite documents you were given.
```

Run both variants with question only and with the gold abstract context on the same
100 dev PMIDs. In six-shot only, insert six training question and label pairs between
the task and the target. No demonstration abstracts, conclusions, rationales or citations.
Use the same examples in both conditions. Normalize whitespace and case for duplicate
checks, exclude matches to any dev question or PMID, and rank training PMIDs by ascending
SHA-256 of UTF-8 `42:<PMID>`. Take the first unused question per slot in the fixed order
yes, no, maybe, no, maybe, yes. Record the ordered PMIDs, labels and content hash.
Check rendered chat lengths including 512 reserved output tokens against the model
context limit. Abort on overflow without truncating or dropping examples.

Compare six-shot minus zero-shot within each evidence condition using paired PMIDs.
Report macro-F1 first, accuracy, per-label recall and prediction counts, invalid answers,
fabricated citations, fixes and regressions. Report declines as well as gains. These
comparisons measure prompt sensitivity on a previously examined split. Keep V1 as
the primary retrieval reference and leave the official test split locked.

## V4 closed-book diagnostics on dev

Use the 100 registered development questions and the pinned Qwen model from
`configs/llm.yaml`. Reuse the V1 system message and V3 task paragraph. Supply no
abstract, conclusion or target label. Use greedy generation with a 128-token
budget and reject overflow before inference. The four experiments produce six
prediction files per session.

| Experiment | Decision rule |
|---|---|
| A | Request one label and match the entire stripped, lowercased response. |
| B | Use A's exact prompt and score each lowercase candidate as a continuation. |
| C | Request a label on line one and a one-sentence explanation on line two. Score only line one, even if the explanation is missing. |
| D | Repeat A with three separate balanced sets of six training question-label pairs. |

For B, sum token log probabilities with the causal shift, excluding the prefix
and EOS, without length normalization. Break exact ties in yes, no, maybe order.
Save raw log scores and their three-way softmax. These relative weights do not
measure calibrated confidence. Score malformed generated labels as incorrect.

For D, use V3's fixed label order and SHA-256 ordering. After each set remove
all training rows matching its normalized questions before selecting the next.
Report all three results, their mean and population standard deviation.
Compare each run with A by PMID, reporting macro-F1, accuracy, per-label
recall, prediction counts, invalid outputs, fixes and regressions. The three
sets reuse the same questions. Do not pool them as independent observations.
This exploratory analysis cannot establish factual support or retrieval gains.
V1 remains the primary reference. The official test split stays locked.
