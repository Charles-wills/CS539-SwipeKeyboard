"""
    Contextual reranking of a swipe decoder's candidates:

        S(w) = α log P_swipe(w | x) + (1 − α) log P_LM(w | c)

    x is the swipe trajectory, c the preceding words of the sentence, w a candidate word. The two terms are
    not calibrated against each other: log P_swipe here is the decoder's candidate score (in model.ipynb, the
    Equation 3 beam score, which already includes a unigram frequency prior) renormalized over the candidate
    set, and log P_LM is a whole-word probability over the full vocabulary. α only sets their exchange rate,
    so it has to be tuned on held-out swipes (tune_alpha) and then frozen for the test split.

    A candidate set is a dict:
        {"context": str, "candidates": [str], "swipe_scores": [float], "target": str or None,
         "spellings": [[str]] (optional: the surface strings each candidate stands for)}
"""
import json
import os

import torch

from .config import RERANK_CONFIG


def combined_scores(swipe_log_probs, lm_log_probs, alpha):
    """α · swipe + (1 − α) · LM, elementwise; a term with weight 0 is left out (so −inf there cannot give NaN)."""
    if not 0 <= alpha <= 1:
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}")

    swipe_log_probs = torch.as_tensor(swipe_log_probs, dtype=torch.float32)
    lm_log_probs = torch.as_tensor(lm_log_probs, dtype=torch.float32)

    if alpha == 1:
        return swipe_log_probs.clone()
    if alpha == 0:
        return lm_log_probs.clone()

    return alpha * swipe_log_probs + (1 - alpha) * lm_log_probs


def candidate_log_probs(scores):
    """Scores over one candidate set -> log-probabilities over that set (ranking unchanged)."""
    return torch.log_softmax(torch.as_tensor(scores, dtype=torch.float32), dim=-1)


def surface_variants(spellings=None, case_variants=True):
    """
        variants(word, context) for ContextualLM.score_candidate_sets: the word itself, any spellings it
        stands for (the swipe lexicon lowercases and strips punctuation, so "dont" stands for "don't"), and
        with case_variants their capitalized forms (sentence-initial "The", proper nouns).
    """
    spellings = spellings or {}

    def variants(word, context):
        forms = {word, *spellings.get(word, ())}

        if case_variants:
            forms |= {f[:1].upper() + f[1:] for f in forms}

        return sorted(forms)

    return variants


def lm_scores(lm, candidate_sets, config=RERANK_CONFIG):
    """log P_LM(w | c) per candidate of every set: one tensor per set."""
    spellings = {}

    for s in candidate_sets:
        for word, forms in zip(s["candidates"], s.get("spellings") or []):
            spellings.setdefault(word, set()).update(forms)

    return lm.score_candidate_sets(
        [s["context"] for s in candidate_sets],
        [s["candidates"] for s in candidate_sets],
        variants=surface_variants(spellings, config["case_variants"]),
        end_of_word=config["end_of_word"],
        host_batch=config["host_batch"],
        pair_batch=config["pair_batch"],
    )


def rerank(candidate_set, lm_log_probs, alpha):
    """The set's candidates ordered by S(w), best first, with their combined scores."""
    scores = combined_scores(candidate_log_probs(candidate_set["swipe_scores"]), lm_log_probs, alpha)
    order = scores.argsort(descending=True, stable=True)

    return [candidate_set["candidates"][i] for i in order], scores[order]


def rerank_metrics(candidate_sets, lm_log_probs, alpha, ks=(1, 3)):
    """
        Top-k word accuracy over all swipes after reranking at α, and rerank accuracy: top-1 among the swipes
        whose candidate set contains the target. α = 1 is the swipe decoder alone, α = 0 the LM alone.
    """
    hits = torch.zeros(len(ks))
    oracle = 0

    for s, lm in zip(candidate_sets, lm_log_probs):
        ranked, _ = rerank(s, lm, alpha)
        oracle += s["target"] in s["candidates"]

        for i, k in enumerate(ks):
            hits[i] += s["target"] in ranked[:k]

    n = max(1, len(candidate_sets))
    metrics = {f"top-{k}": h / n for k, h in zip(ks, hits.tolist())}
    metrics["rerank_acc"] = hits[0].item() / max(1, oracle)

    return metrics


def sweep_alpha(candidate_sets, lm_log_probs, grid=RERANK_CONFIG["alpha_grid"]):
    """Top-1 accuracy at every α of the grid: {α: top-1}."""
    return {alpha: rerank_metrics(candidate_sets, lm_log_probs, alpha, ks=(1,))["top-1"] for alpha in grid}


def tune_alpha(candidate_sets, lm_log_probs, grid=RERANK_CONFIG["alpha_grid"]):
    """The α with the best top-1 accuracy (ties go to the larger α, closer to the swipe decoder alone)."""
    sweep = sweep_alpha(candidate_sets, lm_log_probs, grid)

    return max(sweep, key=lambda alpha: (sweep[alpha], alpha)), sweep


def compare(candidate_sets, lm_log_probs, alpha, ks=(1, 3)):
    """
        The swipe decoder before and after contextual reranking at α, on swipes with a known target:
        swipe only (α = 1), LM only (α = 0), combined, the oracle (target among the candidates), and how many
        top-1 predictions reranking fixed and broke.
    """
    fixed = broken = 0

    for s, lm in zip(candidate_sets, lm_log_probs):
        before = rerank(s, lm, 1.0)[0][0] == s["target"]
        after = rerank(s, lm, alpha)[0][0] == s["target"]
        fixed += after and not before
        broken += before and not after

    n = len(candidate_sets)

    return {
        "swipes": n,
        "oracle": sum(s["target"] in s["candidates"] for s in candidate_sets) / max(1, n),
        "swipe_only": rerank_metrics(candidate_sets, lm_log_probs, 1.0, ks),
        "lm_only": rerank_metrics(candidate_sets, lm_log_probs, 0.0, ks),
        "combined": {"alpha": alpha, **rerank_metrics(candidate_sets, lm_log_probs, alpha, ks)},
        "fixed": fixed,
        "broken": broken,
    }


def save_candidate_sets(candidate_sets, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    with open(path + ".tmp", "w") as f:
        for s in candidate_sets:
            f.write(json.dumps(s) + "\n")

    os.replace(path + ".tmp", path)


def load_candidate_sets(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
