"""Teacher-forced candidate log likelihoods for a causal chat model."""

import json
import math

from biomedqa.labels import LABELS
from biomedqa.llm.client import Generation


def candidate_tokens(tokenizer, labels=LABELS):
    tokens = {y: tokenizer.encode(y, add_special_tokens=False) for y in labels}
    if any(not ids or tokenizer.decode(ids) != y for y, ids in tokens.items()):
        raise ValueError("label tokenization must round-trip")
    return tokens


def normalize(scores):
    if set(scores) != set(LABELS) or not all(math.isfinite(v) for v in scores.values()):
        raise ValueError("expected three finite label scores")
    peak = max(scores.values())
    weights = {y: math.exp(scores[y] - peak) for y in LABELS}
    total = sum(weights.values())
    return {y: w / total for y, w in weights.items()}


def sequence_scores(model, prefix, candidates):
    """Sum next-token log probabilities, excluding the prompt and any EOS."""
    import torch

    scores = {}
    with torch.inference_mode():
        if all(len(ids) == 1 for ids in candidates.values()):
            inputs = torch.tensor([prefix], device=model.device)
            last = model(input_ids=inputs, use_cache=False).logits[0, -1]
            log_probs = last.float().log_softmax(-1)
            return {y: log_probs[ids[0]].item() for y, ids in candidates.items()}
        for label, ids in candidates.items():
            inputs = torch.tensor([prefix + ids[:-1]], device=model.device)
            output = model(input_ids=inputs, use_cache=False)
            logits = output.logits[0, -len(ids) :].float()
            targets = torch.tensor(ids, device=logits.device)
            log_probs = logits.log_softmax(-1).gather(1, targets[:, None])
            scores[label] = log_probs.sum().item()
            del output, logits
    return scores


class LikelihoodClient:
    """Adapt label scoring to the existing resumable response cache."""

    def __init__(self, client, labels=LABELS):
        self.client = client
        self.generation = client.generation
        self.tokens = candidate_tokens(client.tokenizer, labels)
        self.identity = {**client.identity, "scoring": "sum_logp_v1", "tokens": self.tokens}

    def generate(self, messages):
        prefix = self.client.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        scores = sequence_scores(self.client.model, prefix, self.tokens)
        if scores.keys() != self.tokens.keys() or not all(map(math.isfinite, scores.values())):
            raise ValueError("invalid candidate scores")
        return Generation(json.dumps(scores, allow_nan=False), n_prompt_tokens=len(prefix))
