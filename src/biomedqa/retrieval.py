"""Dev-only PubMedQA context corpus, lexical search, exact dense search and fusion."""

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from biomedqa.data.pubmedqa import DATASET_NAME, LABELED_CONFIG
from biomedqa.guard import check_ids_not_test
from biomedqa.hashing import sha256_bytes
from biomedqa.prompts import v1


def ranked_evidence(rankings, docs, tokenizer, k, budget=4096, reserve=512):
    """Adapt saved rankings for the V1 reader. Keep a prefix of complete documents."""
    if k not in (1, 3, 5) or not 0 < reserve < budget:
        raise ValueError("invalid registered depth or token budget")

    def evidence(example):
        def fits(texts):
            prompt = v1.build_messages(example.question, texts)
            ids = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
            return len(ids) + reserve <= budget

        if not fits([]):
            raise ValueError("question exceeds token budget")
        selected, texts = [], []
        for pmid, _ in rankings[example.pmid][:k]:
            if not fits([*texts, docs[pmid]]):
                break
            selected.append(pmid)
            texts.append(docs[pmid])
        return selected, texts

    return evidence


def build_corpus(labeled, unlabeled, splits, count):
    """Project context only after filtering by PMID. Prefer benchmark rows over distractors."""
    allowed = set(splits.train) | set(splits.dev)
    check_ids_not_test(allowed, splits.test)
    blocked = allowed | set(splits.test)
    docs, seen = {}, set()
    for ds, benchmark in ((labeled, True), (unlabeled, False)):
        ids = [str(i) for i in ds.select_columns("pubid")["pubid"]]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate source PMID")
        if benchmark and not allowed.issubset(ids):
            raise ValueError("missing train/dev article")
        positions = [
            i for i, p in enumerate(ids) if (p in allowed if benchmark else p not in blocked)
        ]
        positions.sort(key=lambda i: sha256_bytes(f"42:{ids[i]}".encode()))
        selected = ds.select(positions).select_columns(["pubid", "context"])
        added = 0
        for row in selected:
            if not benchmark and added >= count:
                break
            text = " ".join(" ".join(row["context"]["contexts"]).split())
            key = sha256_bytes(text.casefold().encode())
            if not text or key in seen:
                continue
            docs[str(row["pubid"])] = text
            seen.add(key)
            added += 1
        if not benchmark and added != count:
            raise ValueError("insufficient unique distractors")
    return dict(sorted(docs.items(), key=lambda x: int(x[0])))


def load_corpus(revision, splits, count, cache_dir):
    from datasets import load_dataset

    def source(name):
        ds = load_dataset(DATASET_NAME, name, revision=revision, split="train", cache_dir=cache_dir)
        if any(revision not in Path(entry["filename"]).parts for entry in ds.cache_files):
            raise ValueError("unexpected corpus revision")
        return ds

    return build_corpus(source(LABELED_CONFIG), source("pqa_unlabeled"), splits, count)


def tokens(text):
    return re.findall(r"[^\W_]+", text.casefold())


def rank(scores, depth):
    return sorted(scores.items(), key=lambda item: (-item[1], int(item[0])))[:depth]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.postings = defaultdict(list)
        counts = {p: Counter(tokens(text)) for p, text in docs.items()}
        avg = sum(c.total() for c in counts.values()) / max(1, len(docs))
        for p, counts_p in counts.items():
            for term, freq in counts_p.items():
                norm = k1 * (1 - b + b * counts_p.total() / avg)
                self.postings[term].append((p, freq * (k1 + 1) / (freq + norm)))
        self.n = len(docs)

    def search(self, question, depth):
        scores = defaultdict(float)
        for term in sorted(set(tokens(question))):
            postings = self.postings.get(term, ())
            idf = math.log1p((self.n - len(postings) + 0.5) / (len(postings) + 0.5))
            for p, tf in postings:
                scores[p] += idf * tf
        return rank(scores, depth)


def fuse(sparse, dense, depth, offset):
    scores = defaultdict(float)
    for hits in (sparse, dense):
        for pos, (p, _) in enumerate(hits, 1):
            scores[p] += 1 / (offset + pos)
    return rank(scores, depth)


def evaluate(rankings, docs):
    if not rankings:
        raise ValueError("empty evaluation")
    n = len(rankings)
    ranks = [
        next((i for i, (p, _) in enumerate(hits, 1) if p == gold), 0)
        for gold, hits in rankings.items()
    ]
    return {
        "n": n,
        "coverage": sum(p in docs for p in rankings) / n,
        **{f"recall@{k}": sum(0 < r <= k for r in ranks) / n for k in (1, 3, 5, 10)},
        "mrr@100": sum(1 / r for r in ranks if r) / n,
    }


def encode(texts, spec, batch_size, *, articles=False):
    import torch
    from transformers import AutoModel, AutoTokenizer

    name, rev = spec["name"], spec["revision"]
    tokenizer = AutoTokenizer.from_pretrained(name, revision=rev)
    model = AutoModel.from_pretrained(name, revision=rev, use_safetensors=True)
    model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    vectors = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            args = ([""] * len(batch), batch) if articles else (batch,)
            inputs = tokenizer(
                *args,
                max_length=spec["max_length"],
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(model.device)
            vectors.append(model(**inputs).last_hidden_state[:, 0, :].float().cpu().numpy())
            if i % (batch_size * 50) == 0:
                print(name, i, len(texts), flush=True)
    matrix = np.ascontiguousarray(np.concatenate(vectors))
    if not np.isfinite(matrix).all():
        raise ValueError("non-finite embeddings")
    return matrix


def dense_search(ids, articles, queries, depth):
    import faiss

    if len(ids) != len(articles) or not ids or articles.shape[1] != queries.shape[1]:
        raise ValueError("incompatible dense index")
    index = faiss.IndexFlatIP(articles.shape[1])
    index.add(articles)
    # Include the entire cutoff tie before applying numeric PMID ordering.
    scores, positions = index.search(queries, len(ids))
    return [
        rank({ids[j]: float(s) for j, s in zip(ix, row, strict=True)}, depth)
        for ix, row in zip(positions, scores, strict=True)
    ]
