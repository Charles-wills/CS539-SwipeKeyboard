"""swipe.context against P3/context_lm: the same scores from the same model, and the same reranking."""
import pytest
import torch

from swipe.context import ContextualLM, scoring
from swipe.context import config as context_config
from locations import LM_CHECKPOINT

CONTEXTS = ["I left my keys over", "", "The", "We will meet at the"]
WORDS = ["there", "their", "they're", "antidisestablishment"]


def test_scores_match_on_tiny_model(p3_context_lm, tiny_model, tokenizer):
    ours = ContextualLM(tiny_model, tokenizer, max_length=64)
    theirs = p3_context_lm.ContextualLM(tiny_model, tokenizer, max_length=64)
    contexts = [c for c in CONTEXTS for _ in WORDS]
    words = [w for _ in CONTEXTS for w in WORDS]

    for end_of_word in (False, True):
        assert torch.equal(ours.score_pairs(contexts, words, end_of_word),
                           theirs.score_pairs(contexts, words, end_of_word))


def test_scores_match_on_the_partial_checkpoint(p3_context_lm):
    if not LM_CHECKPOINT.exists():
        pytest.skip(f"needs {LM_CHECKPOINT}")

    ours = ContextualLM.from_pretrained(str(LM_CHECKPOINT), 128, "cpu")
    theirs = p3_context_lm.ContextualLM.from_pretrained(str(LM_CHECKPOINT), 128, "cpu")

    for context in CONTEXTS:
        assert torch.equal(ours.score_candidates(context, WORDS), theirs.score_candidates(context, WORDS))


def test_configs_and_scoring_match(p3_context_lm):
    from notebook_ref import plain

    for name in ("LM_CONFIG", "DATA_CONFIG", "LORA_CONFIG", "LM_TRAIN_CONFIG", "EVAL_CONFIG", "RERANK_CONFIG"):
        assert plain(getattr(context_config, name)) == plain(getattr(p3_context_lm.config, name)), name

    sets = [{"context": "", "candidates": ["the", "they"], "swipe_scores": [3.0, 1.0], "target": "they"}]
    lm = [torch.tensor([-1.0, -0.2])]
    for alpha in (0.0, 0.3, 1.0):
        assert scoring.rerank_metrics(sets, lm, alpha) == p3_context_lm.scoring.rerank_metrics(sets, lm, alpha)
