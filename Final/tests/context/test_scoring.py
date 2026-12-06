import math

import pytest
import torch

from swipe.context.evaluate import next_word_positions, perplexity, word_key
from swipe.context.scoring import (
    candidate_log_probs,
    combined_scores,
    compare,
    lm_scores,
    load_candidate_sets,
    rerank,
    rerank_metrics,
    save_candidate_sets,
    surface_variants,
    tune_alpha,
)

RERANK = {"case_variants": False, "end_of_word": False, "host_batch": 8, "pair_batch": 8}


def test_combined_score_formula():
    swipe = torch.tensor([-0.1, -2.0, -3.0])
    lm = torch.tensor([-5.0, -1.0, -0.5])

    assert torch.allclose(combined_scores(swipe, lm, 0.3), 0.3 * swipe + 0.7 * lm)
    assert torch.equal(combined_scores(swipe, lm, 1.0), swipe)
    assert torch.equal(combined_scores(swipe, lm, 0.0), lm)

    # a candidate the LM rules out does not turn into NaN when the LM is switched off
    assert torch.isfinite(combined_scores(swipe, torch.tensor([-math.inf, 0.0, 0.0]), 1.0)).all()

    with pytest.raises(ValueError):
        combined_scores(swipe, lm, 1.5)


def test_candidate_log_probs_normalize_without_reordering():
    scores = torch.tensor([3.0, 1.0, 2.0])
    out = candidate_log_probs(scores)

    assert out.exp().sum().item() == pytest.approx(1.0)
    assert out.argsort().tolist() == scores.argsort().tolist()


SETS = [
    # the swipe decoder prefers "their"; context says "there"
    {"context": "I left my keys over", "candidates": ["their", "there", "they're"], "swipe_scores": [2.0, 1.8, 0.5], "target": "there"},
    # the swipe decoder is right and confident
    {"context": "The", "candidates": ["cat", "car"], "swipe_scores": [5.0, 1.0], "target": "cat"},
    # target missing from the candidates
    {"context": "", "candidates": ["hello", "help"], "swipe_scores": [1.0, 0.9], "target": "hi"},
]
LM = [torch.tensor([-6.0, -2.0, -9.0]), torch.tensor([-3.0, -2.5]), torch.tensor([-4.0, -4.0])]


def test_rerank_orders_by_combined_score():
    assert rerank(SETS[0], LM[0], 1.0)[0] == ["their", "there", "they're"]
    assert rerank(SETS[0], LM[0], 0.0)[0] == ["there", "their", "they're"]
    assert rerank(SETS[0], LM[0], 0.5)[0][0] == "there"


def test_rerank_metrics_and_alpha_tuning():
    before = rerank_metrics(SETS, LM, 1.0, ks=(1, 2))
    after = rerank_metrics(SETS, LM, 0.5, ks=(1, 2))

    assert before["top-1"] == pytest.approx(1 / 3) and before["rerank_acc"] == pytest.approx(1 / 2)
    assert after["top-1"] == pytest.approx(2 / 3) and after["rerank_acc"] == pytest.approx(1.0)
    assert before["top-2"] == after["top-2"] == pytest.approx(2 / 3)

    alpha, sweep = tune_alpha(SETS, LM, grid=[0.0, 0.5, 0.6, 1.0])
    assert sweep == {0.0: pytest.approx(1 / 3), 0.5: pytest.approx(2 / 3), 0.6: pytest.approx(2 / 3), 1.0: pytest.approx(1 / 3)}
    assert alpha == 0.6  # ties go to the larger α

    report = compare(SETS, LM, alpha)
    assert (report["fixed"], report["broken"]) == (1, 0)
    assert report["oracle"] == pytest.approx(2 / 3)


def test_lm_scores_feed_reranking(lm):
    scores = lm_scores(lm, SETS, RERANK)

    assert [len(s) for s in scores] == [3, 2, 2]
    assert scores[0][1].item() == pytest.approx(lm.log_prob("I left my keys over", "there"), abs=1e-4)
    assert 0 <= rerank_metrics(SETS, scores, 0.5)["top-1"] <= 1


def test_surface_variants():
    variants = surface_variants({"dont": ["don't"]}, case_variants=True)

    assert variants("dont", "I") == ["Don't", "Dont", "don't", "dont"]
    assert surface_variants(None, case_variants=False)("cat", "The") == ["cat"]


def test_candidate_sets_round_trip(tmp_path):
    path = str(tmp_path / "sets.jsonl")
    save_candidate_sets(SETS, path)

    assert load_candidate_sets(path) == SETS


def test_next_word_positions_and_keys():
    assert word_key('"Hello,') == "hello"
    assert word_key("Don’t") == "don't"
    assert word_key("--") == ""
    assert next_word_positions(["I left -- keys."]) == [("", "I"), ("I", "left"), ("I left --", "keys.")]


def test_perplexity_matches_mean_token_nll(lm):
    import torch.nn.functional as F

    sentences = ["The cat sat on the mat.", "Hello there."]
    out = perplexity(lm, sentences, batch_size=1)

    total, tokens = 0.0, 0
    for s in sentences:
        ids = torch.tensor([[lm.bos] + lm.tokenizer(s)["input_ids"] + [lm.eos]])
        with torch.no_grad():
            log_probs = F.log_softmax(lm.model(ids).logits[0], dim=-1)
        total -= log_probs[:-1].gather(1, ids[0, 1:].unsqueeze(-1)).sum().item()
        tokens += ids.size(1) - 1

    assert out["tokens"] == tokens
    assert out["perplexity"] == pytest.approx(math.exp(total / tokens), rel=1e-4)
