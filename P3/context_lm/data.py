"""
    Swipe-1 sentences as language-model training data.

    Every Swipe-1 row is one swiped word together with the sentence it came from (`sentence`) and its
    position in that sentence (`word_idx`, an index into sentence.split()). The language model is trained
    on whole sentences, once each: trajectories play no part here.
"""
import json
import os
import random
import unicodedata
from collections import Counter, defaultdict

import torch

from .config import DATA_CONFIG

SPLITS = ("train", "validation", "test")
IGNORE_INDEX = -100  # label value the causal LM loss skips


def clean_sentence(text):
    """Whitespace-collapsed sentence, or None if it is empty or malformed (control characters, no letters)."""
    if not isinstance(text, str):
        return None

    sentence = " ".join(text.split())

    if not sentence or not any(c.isalpha() for c in sentence):
        return None

    # control and format characters (NUL, zero-width marks, BOM) and decoding failures
    if "�" in sentence or any(unicodedata.category(c) in ("Cc", "Cf") for c in sentence):
        return None

    return sentence


def sentence_key(sentence):
    """Identity used for deduplication and for separating splits: case and spacing differences merge."""
    return " ".join(sentence.split()).casefold()


def extract_sentences(sentences, flags=None, drop_flagged=True, min_words=1):
    """
        The distinct sentences of one split, from its per-row `sentence` column (one value per swiped word,
        so each sentence repeats once per word) and optional `potentially_invalid_sentence` column.
        Returns {"sentences": {key: sentence}, "keys": every distinct key seen, "stats": counts}; a key keeps
        its most frequent spelling, and is dropped if any of its rows is flagged (with drop_flagged).
    """
    spellings = defaultdict(Counter)
    flagged = set()
    stats = Counter(dict.fromkeys(["rows", "malformed_rows", "flagged", "too_short"], 0))

    for i, raw in enumerate(sentences):
        stats["rows"] += 1
        sentence = clean_sentence(raw)

        if sentence is None:
            stats["malformed_rows"] += 1
            continue

        key = sentence_key(sentence)
        spellings[key][sentence] += 1

        if flags is not None and flags[i]:
            flagged.add(key)

    kept = {}

    for key in sorted(spellings):
        if drop_flagged and key in flagged:
            stats["flagged"] += 1
            continue

        sentence = min(spellings[key].items(), key=lambda item: (-item[1], item[0]))[0]

        if len(sentence.split()) < min_words:
            stats["too_short"] += 1
            continue

        kept[key] = sentence

    stats["distinct"] = len(spellings)
    stats["spellings_merged"] = sum(len(s) for s in spellings.values()) - len(spellings)
    stats["kept"] = len(kept)

    return {"sentences": kept, "keys": set(spellings), "stats": dict(stats)}


def split_sentences(sentences, exclude, val_fraction, seed):
    """
        Divides {key: sentence} at the sentence level into (train, validation) lists after removing every key
        in `exclude`. Keys are unique, so no sentence can land on both sides.
    """
    keys = sorted(k for k in sentences if k not in exclude)
    random.Random(seed).shuffle(keys)

    n_val = round(len(keys) * val_fraction)

    return [sentences[k] for k in keys[n_val:]], [sentences[k] for k in keys[:n_val]]


def _columns(split):
    """(sentence column, flag column or None) of an HF Dataset or a dict of lists."""
    if hasattr(split, "select_columns"):
        names = [c for c in ("sentence", "potentially_invalid_sentence") if c in split.column_names]
        split = split.select_columns(names)
        split = {name: split[name] for name in names}

    flags = split.get("potentially_invalid_sentence")

    return list(split["sentence"]), (list(flags) if flags is not None else None)


def prepare_corpus(splits, config=DATA_CONFIG):
    """
        Language-model sentences from Swipe-1. splits maps train / validation / test to HF Datasets (or dicts
        of lists) with a `sentence` column and optionally `potentially_invalid_sentence`.

        LM train and LM validation come from the training split's distinct sentences, minus every sentence
        that also occurs in the validation or test split (case-insensitively), so the swipe evaluation
        splits stay unseen. The validation and test splits' sentences are returned as held-out sets that
        are only ever evaluated on.
    """
    extracted = {}

    for name in SPLITS:
        sentences, flags = _columns(splits[name])
        extracted[name] = extract_sentences(sentences, flags, config["drop_flagged"], config["min_words"])

    # every sentence the evaluation splits contain, flagged or short ones included
    held_out_keys = extracted["validation"]["keys"] | extracted["test"]["keys"]
    pool = extracted["train"]["sentences"]

    train, validation = split_sentences(pool, held_out_keys, config["val_fraction"], config["seed"])

    stats = {name: extracted[name]["stats"] for name in SPLITS}
    stats["train"]["overlap_with_eval_splits"] = len(pool.keys() & held_out_keys)
    stats["lm_train_sentences"] = len(train)
    stats["lm_validation_sentences"] = len(validation)

    return {
        "train": train,
        "validation": validation,
        "held_out": {name: list(extracted[name]["sentences"].values()) for name in ("validation", "test")},
        "stats": stats,
        "config": dict(config),
    }


def save_corpus(corpus, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    with open(path + ".tmp", "w") as f:
        json.dump(corpus, f, indent=1)

    os.replace(path + ".tmp", path)


def load_corpus(path):
    with open(path) as f:
        return json.load(f)


def load_or_prepare_corpus(config=DATA_CONFIG, splits=None):
    """The corpus saved at config["corpus_path"], prepared from `splits` (downloaded if None) the first time."""
    path = config["corpus_path"]

    if path and os.path.exists(path):
        corpus = load_corpus(path)

        if corpus.get("config") == dict(config):
            return corpus

        print(f"{path} was prepared with a different config: preparing it again")

    if splits is None:
        from datasets import load_dataset

        splits = load_dataset(config["dataset"], config["subset"])

    corpus = prepare_corpus(splits, config)

    if path:
        save_corpus(corpus, path)

    return corpus


def word_token_ids(tokenizer, words, sentence_start=True):
    """
        Token ids of each word as it appears in running text: the first word bare when it opens the sentence,
        every other word after a single space. Training and scoring both tokenize through here, so a context
        is always a token-level prefix of any sentence that continues it.
    """
    texts = [w if i == 0 and sentence_start else " " + w for i, w in enumerate(words)]

    return tokenizer(texts, add_special_tokens=False)["input_ids"] if texts else []


def encode_sentences(tokenizer, sentences, max_length=None):
    """BOS + tokens + EOS for each sentence, cut to max_length if given (a cut sentence loses its EOS)."""
    words = [s.split() for s in sentences]
    # the same strings word_token_ids builds per sentence, tokenized in one call for the whole corpus
    texts = [w if i == 0 else " " + w for ws in words for i, w in enumerate(ws)]
    flat = tokenizer(texts, add_special_tokens=False)["input_ids"] if texts else []

    encoded, at = [], 0

    for ws in words:
        pieces = flat[at:at + len(ws)]
        at += len(ws)

        ids = [tokenizer.bos_token_id] + [t for p in pieces for t in p] + [tokenizer.eos_token_id]
        encoded.append(ids[:max_length] if max_length else ids)

    return encoded


def tokenize_sentences(sentences, tokenizer, max_length):
    """A datasets.Dataset of input_ids and attention_mask (unpadded), and its length statistics."""
    from datasets import Dataset

    full = encode_sentences(tokenizer, sentences)
    input_ids = [ids[:max_length] for ids in full]
    lengths = [len(ids) for ids in input_ids]

    stats = {
        "sentences": len(sentences),
        "tokens": sum(lengths),
        "mean_length": sum(lengths) / max(1, len(lengths)),
        "max_length": max(lengths, default=0),
        "truncated": sum(len(ids) > max_length for ids in full),
    }

    dataset = Dataset.from_dict({"input_ids": input_ids, "attention_mask": [[1] * n for n in lengths]})

    return dataset, stats


class CausalLMCollator:
    """
        Right-pads a batch and builds causal LM labels: labels = input_ids, with -100 on padding so the loss
        skips it (the model shifts labels by one internally, so position t is scored on predicting x_t).

        GPT-2 has no pad token, so padding reuses EOS. transformers' DataCollatorForLanguageModeling(mlm=False)
        masks labels by token id (labels == pad_token_id), which would also hide every real EOS and the model
        would never learn where a sentence ends; masking by attention_mask keeps them.
    """
    def __init__(self, pad_token_id, pad_to_multiple_of=None):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):
        width = max(len(f["input_ids"]) for f in features)

        if self.pad_to_multiple_of:
            width = -(-width // self.pad_to_multiple_of) * self.pad_to_multiple_of

        input_ids = torch.full((len(features), width), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(features), width), dtype=torch.long)

        for i, f in enumerate(features):
            n = len(f["input_ids"])
            input_ids[i, :n] = torch.as_tensor(f["input_ids"], dtype=torch.long)
            attention_mask[i, :n] = 1

        labels = input_ids.masked_fill(attention_mask == 0, IGNORE_INDEX)

        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
