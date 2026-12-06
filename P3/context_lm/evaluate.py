"""
    Language-model evaluation on held-out sentences: perplexity, and next-word top-k accuracy.
"""
import math
import random
import re

import torch
import torch.nn.functional as F

from .config import EVAL_CONFIG
from .data import IGNORE_INDEX, CausalLMCollator, encode_sentences


def word_key(word):
    """Comparison form of a word: case-folded, curly apostrophes made straight, outer punctuation removed."""
    return re.sub(r"^[^\w']+|[^\w']+$", "", word.casefold().replace("’", "'"))


@torch.no_grad()
def perplexity(lm, sentences, batch_size=EVAL_CONFIG["batch_size"]):
    """
        Token-weighted mean negative log-likelihood of the sentences (BOS + words + EOS, as in training, so
        every word token and the EOS are predicted) and its exponential, the perplexity.
    """
    collate = CausalLMCollator(lm.eos)
    encoded = encode_sentences(lm.tokenizer, sentences, lm.max_length)
    total, tokens = 0.0, 0

    for start in range(0, len(encoded), batch_size):
        batch = collate([{"input_ids": ids} for ids in encoded[start:start + batch_size]])
        batch = {k: v.to(lm.device) for k, v in batch.items()}

        logits = lm.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits.float()
        labels = batch["labels"][:, 1:]

        total += F.cross_entropy(
            logits[:, :-1].flatten(0, 1), labels.flatten(), ignore_index=IGNORE_INDEX, reduction="sum"
        ).item()
        tokens += (labels != IGNORE_INDEX).sum().item()

    loss = total / max(1, tokens)

    return {"loss": loss, "perplexity": math.exp(loss), "tokens": tokens}


def next_word_positions(sentences):
    """(context, word) for every word of every sentence, the context being the words before it."""
    positions = []

    for sentence in sentences:
        words = sentence.split()
        positions += [(" ".join(words[:i]), w) for i, w in enumerate(words) if word_key(w)]

    return positions


def next_word_accuracy(lm, sentences, config=EVAL_CONFIG):
    """
        Top-k next-word accuracy: for each word of the sampled sentences, whether it is among the LM's k
        predicted next words (ContextualLM.predict_next_words) given the words before it. Words compare by
        word_key, so case and surrounding punctuation do not count.
    """
    if config["max_sentences"] is not None and len(sentences) > config["max_sentences"]:
        sentences = random.Random(config["seed"]).sample(sorted(sentences), config["max_sentences"])

    positions = next_word_positions(sentences)
    ks = sorted(config["ks"])

    predictions = lm.predict_next_words(
        [c for c, _ in positions], k=ks[-1], max_word_tokens=config["max_word_tokens"],
        host_batch=config["host_batch"], pair_batch=config["pair_batch"],
    )

    hits = [0] * len(ks)

    for (_, word), predicted in zip(positions, predictions):
        keys = [word_key(p) for p in predicted]

        for i, k in enumerate(ks):
            hits[i] += word_key(word) in keys[:k]

    n = max(1, len(positions))
    metrics = {f"top-{k}": h / n for k, h in zip(ks, hits)}
    metrics.update(sentences=len(sentences), positions=len(positions))

    return metrics


def evaluate_lm(lm, named_sentences, config=EVAL_CONFIG):
    """Perplexity and next-word accuracy on each {name: sentences} set."""
    results = {}

    for name, sentences in named_sentences.items():
        results[name] = {**perplexity(lm, sentences, config["batch_size"]), **next_word_accuracy(lm, sentences, config)}
        r = results[name]
        print(
            f"{name}: ppl {r['perplexity']:.2f} over {r['tokens']:,} tokens"
            + "".join(f"  next-word top-{k} {r[f'top-{k}']:.2%}" for k in sorted(config["ks"]))
            + f" ({r['positions']:,} positions)"
        )

    return results
