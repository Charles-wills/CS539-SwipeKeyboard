import math

import pytest
import torch
import torch.nn.functional as F

from swipe.context import ContextualLM, resolve_device
from swipe.context.data import word_token_ids


def naive(lm, context, word, end_of_word=False, max_context=None):
    """Reference log P(word | context): one full forward pass over context + word, no caching or batching."""
    words = context.split()
    ctx = [lm.bos] + [t for p in word_token_ids(lm.tokenizer, words, True) for t in p]
    if max_context is not None and len(ctx) > max_context:
        ctx = ctx[-max_context:]
    w = word_token_ids(lm.tokenizer, [word], sentence_start=not words)[0]

    with torch.no_grad():
        log_probs = F.log_softmax(lm.model(torch.tensor([ctx + w], device=lm.device)).logits[0].float(), dim=-1)

    total = sum(log_probs[len(ctx) - 1 + j, t] for j, t in enumerate(w))

    if end_of_word:
        boundary = ~lm.masks["continuation"]
        total = total + log_probs[len(ctx) + len(w) - 1][boundary].logsumexp(0)

    return float(total)


CONTEXTS = ["I left my keys over", "I left my keys", "", "The", "I left my keys over there and"]
WORDS = ["there", "their", "antidisestablishment", "they're", "keys"]


def test_single_token_word_matches_full_forward(lm):
    assert len(lm.encode_word("there", sentence_start=False)) == 1
    assert lm.log_prob("I left my keys over", "there") == pytest.approx(naive(lm, "I left my keys over", "there"), abs=1e-4)


def test_multi_token_word_sums_conditional_token_log_probs(lm):
    word = "antidisestablishment"
    tokens = lm.encode_word(word, sentence_start=False)
    assert len(tokens) >= 3

    score = lm.log_prob("I left my keys over", word)
    assert score == pytest.approx(naive(lm, "I left my keys over", word), abs=1e-4)

    # it is the chain rule: P(t1 | c) · P(t2 | c, t1) · ...
    first = lm.next_token_log_probs(["I left my keys over"])[0, tokens[0]].item()
    rest = lm.next_token_log_probs(["I left my keys over ant"])[0, tokens[1]].item()
    assert lm.tokenizer.decode(tokens[:1]) == " ant"
    assert score < first + rest < 0


def test_batched_pairs_with_shared_prefixes_match_full_forward(lm):
    contexts = [c for c in CONTEXTS for _ in WORDS]
    words = [w for _ in CONTEXTS for w in WORDS]

    for host_batch, pair_batch in ((32, 512), (1, 3)):
        scores = lm.score_pairs(contexts, words, host_batch=host_batch, pair_batch=pair_batch)
        expected = torch.tensor([naive(lm, c, w) for c, w in zip(contexts, words)])
        assert torch.allclose(scores, expected, atol=1e-4)


def test_end_of_word_adds_boundary_probability(lm):
    contexts = [c for c in CONTEXTS for _ in WORDS]
    words = [w for _ in CONTEXTS for w in WORDS]

    scores = lm.score_pairs(contexts, words, end_of_word=True, pair_batch=4)
    expected = torch.tensor([naive(lm, c, w, end_of_word=True) for c, w in zip(contexts, words)])

    assert torch.allclose(scores, expected, atol=1e-4)
    assert (scores < lm.score_pairs(contexts, words)).all()


def test_sentence_start_word_has_no_leading_space(lm):
    assert lm.encode_word("The", sentence_start=True) == lm.tokenizer("The")["input_ids"]
    assert lm.encode_word("The", sentence_start=False) == lm.tokenizer(" The")["input_ids"]
    assert lm.log_prob("", "The") == pytest.approx(naive(lm, "", "The"), abs=1e-4)


def test_context_longer_than_max_length_is_left_truncated(tiny_model, tokenizer):
    lm = ContextualLM(tiny_model, tokenizer, max_length=16)
    context = " ".join(["word"] * 40)
    budget = len(lm.encode_word("there", False)) + 1

    assert lm.log_prob(context, "there") == pytest.approx(
        naive(lm, context, "there", max_context=lm.max_length - budget), abs=1e-4
    )


def test_next_token_log_probs_are_normalized(lm):
    out = lm.next_token_log_probs(CONTEXTS)

    assert out.shape == (len(CONTEXTS), lm.vocab_size)
    assert torch.allclose(out.exp().sum(-1), torch.ones(len(CONTEXTS)), atol=1e-4)

    ids = torch.tensor([[lm.bos] + lm.tokenizer("I left my keys")["input_ids"]])
    with torch.no_grad():
        expected = F.log_softmax(lm.model(ids).logits[0, -1], dim=-1)
    assert torch.allclose(out[1], expected, atol=1e-4)


def test_candidate_sets_sum_probability_over_variants(lm):
    def variants(word, context):
        return [word, word.capitalize()]

    out = lm.score_candidate_sets(["I left my keys over", ""], [["there", "their"], ["the"]], variants)

    assert [len(o) for o in out] == [2, 1]
    for context, word, score in (("I left my keys over", "their", out[0][1]), ("", "the", out[1][0])):
        expected = math.log(math.exp(naive(lm, context, word)) + math.exp(naive(lm, context, word.capitalize())))
        assert score.item() == pytest.approx(expected, abs=1e-4)


def naive_predictions(lm, context, k, max_word_tokens):
    """Reference next-word predictions: top-k opening tokens, each extended by argmax while it continues the word."""
    words = context.split()
    ctx = [lm.bos] + [t for p in word_token_ids(lm.tokenizer, words, True) for t in p]
    opening = lm.masks["word_start"] if words else lm.masks["initial"]

    def last(ids):
        with torch.no_grad():
            return F.log_softmax(lm.model(torch.tensor([ids])).logits[0, -1], dim=-1)

    predicted = []
    for token in last(ctx).masked_fill(~opening, -torch.inf).topk(k).indices.tolist():
        word = [token]
        for _ in range(max_word_tokens - 1):
            nxt = last(ctx + word).argmax().item()
            if not lm.masks["continuation"][nxt]:
                break
            word.append(nxt)
        predicted.append(lm.tokenizer.decode(word).strip())

    return predicted


def test_predict_next_words_follows_greedy_completion(lm):
    contexts = ["I left my keys over", "", "The"]
    predictions = lm.predict_next_words(contexts, k=5, max_word_tokens=3, pair_batch=4)

    assert predictions == [naive_predictions(lm, c, k=5, max_word_tokens=3) for c in contexts]


def test_resolve_device_falls_back_to_cpu():
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in {"cuda", "mps", "cpu"}

    if not torch.cuda.is_available():
        assert resolve_device("cuda").type == "cpu"


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple Silicon MPS")
def test_mps_scores_match_cpu(tiny_model, tokenizer):
    import copy

    cpu = ContextualLM(copy.deepcopy(tiny_model).to("cpu"), tokenizer, max_length=64)
    mps = ContextualLM(copy.deepcopy(tiny_model).to("mps"), tokenizer, max_length=64)
    contexts = [c for c in CONTEXTS for _ in WORDS]
    words = [w for _ in CONTEXTS for w in WORDS]

    assert mps.device.type == "mps"
    assert torch.allclose(cpu.score_pairs(contexts, words, True), mps.score_pairs(contexts, words, True), atol=1e-3)
