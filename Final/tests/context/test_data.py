import torch
import torch.nn.functional as F

from swipe.context.data import (
    IGNORE_INDEX,
    CausalLMCollator,
    clean_sentence,
    encode_sentences,
    extract_sentences,
    prepare_corpus,
    sentence_key,
    split_sentences,
    tokenize_sentences,
)

DATA = {"drop_flagged": True, "min_words": 2, "val_fraction": 0.25, "seed": 0, "corpus_path": None}


def rows(*sentences, flagged=()):
    """A split's columns: one row per word of each sentence, as in Swipe-1."""
    column, flags = [], []

    for s in sentences:
        for _ in (s or "x").split():
            column.append(s)
            flags.append(s in flagged)

    return {"sentence": column, "potentially_invalid_sentence": flags}


def test_clean_sentence():
    assert clean_sentence("  The  cat\tsat. ") == "The cat sat."
    assert clean_sentence("") is None
    assert clean_sentence("   ") is None
    assert clean_sentence(None) is None
    assert clean_sentence("123 456") is None             # no letters
    assert clean_sentence("bad\x00byte") is None          # control character
    assert clean_sentence("zero​width") is None      # format character
    assert clean_sentence("broken � text") is None   # decoding failure


def test_extract_sentences_deduplicates_and_filters():
    split = rows(
        "The cat sat.", "The cat sat.", "the  cat sat.",   # one sentence in three rows-sets and two spellings
        "Dogs bark loudly.",
        "Fragment",                                       # one word: too short
        "Flagged sentence here.",
        "",
        flagged=("Flagged sentence here.",),
    )
    out = extract_sentences(split["sentence"], split["potentially_invalid_sentence"], drop_flagged=True, min_words=2)

    assert sorted(out["sentences"].values()) == ["Dogs bark loudly.", "The cat sat."]  # most frequent spelling kept
    assert out["stats"]["distinct"] == 4
    assert out["stats"]["flagged"] == 1
    assert out["stats"]["too_short"] == 1
    assert out["stats"]["malformed_rows"] == 1
    assert out["stats"]["spellings_merged"] == 1
    assert sentence_key("Flagged sentence here.") in out["keys"]  # still known, for leakage checks


def test_split_is_disjoint_deterministic_and_excludes():
    sentences = {sentence_key(s): s for s in (f"sentence number {i}" for i in range(100))}
    excluded = {sentence_key("sentence number 7")}

    train, val = split_sentences(sentences, excluded, val_fraction=0.2, seed=0)

    assert len(train) + len(val) == 99 and len(val) == 20
    assert not {sentence_key(s) for s in train} & {sentence_key(s) for s in val}
    assert "sentence number 7" not in train + val
    assert (train, val) == split_sentences(sentences, excluded, val_fraction=0.2, seed=0)
    assert val != split_sentences(sentences, excluded, val_fraction=0.2, seed=1)[1]


def test_prepare_corpus_keeps_evaluation_sentences_out_of_training():
    train_sentences = [f"Training sentence {w}." for w in "abcdefghijklmnop"] + ["Shared With Test.", "Shared with val"]
    splits = {
        "train": rows(*train_sentences),
        "validation": rows("shared with VAL", "Only in validation."),
        "test": rows("shared with test.", "Only in test here.", "Flagged test one.", flagged=("Flagged test one.",)),
    }

    corpus = prepare_corpus(splits, DATA)
    lm_keys = {sentence_key(s) for s in corpus["train"] + corpus["validation"]}
    held_out = {sentence_key(s) for name in ("validation", "test") for s in splits[name]["sentence"]}

    assert not lm_keys & held_out
    assert not {sentence_key(s) for s in corpus["train"]} & {sentence_key(s) for s in corpus["validation"]}
    assert len(corpus["train"]) + len(corpus["validation"]) == 16
    assert corpus["stats"]["train"]["overlap_with_eval_splits"] == 2
    assert "Only in test here." in corpus["held_out"]["test"]
    assert "Flagged test one." not in corpus["held_out"]["test"]


def test_encode_sentences_matches_whole_sentence_tokenization(tokenizer):
    sentences = [
        "I left my keys over there.",
        "The letter was later published on Richard B.",
        "Don't you think it's 3D-printed, Mr. O'Neil?",
        "Spencers website AltRight dot com.",
        "Prices rose 12% in 2023 (approx.)",
    ]
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id

    for sentence, ids in zip(sentences, encode_sentences(tokenizer, sentences)):
        assert ids == [bos] + tokenizer(sentence)["input_ids"] + [eos]

    cut = encode_sentences(tokenizer, sentences, max_length=5)
    assert all(len(ids) == 5 and ids[0] == bos for ids in cut)


def test_tokenize_sentences_masks_and_truncation(tokenizer):
    sentences = ["A short one.", "A much longer sentence that will certainly not fit in eight tokens."]
    dataset, stats = tokenize_sentences(sentences, tokenizer, max_length=8)

    assert dataset.column_names == ["input_ids", "attention_mask"]
    assert all(len(ids) == len(mask) and all(m == 1 for m in mask) for ids, mask in zip(dataset["input_ids"], dataset["attention_mask"]))
    assert dataset["input_ids"][0][-1] == tokenizer.eos_token_id   # sentence boundary kept
    assert len(dataset["input_ids"][1]) == 8 and stats["truncated"] == 1


def test_collator_pads_and_masks_labels_but_keeps_eos(tokenizer):
    eos = tokenizer.eos_token_id
    features = [{"input_ids": [eos, 10, 11, 12, eos]}, {"input_ids": [eos, 20, eos]}]
    batch = CausalLMCollator(pad_token_id=eos)(features)

    assert batch["input_ids"].tolist() == [[eos, 10, 11, 12, eos], [eos, 20, eos, eos, eos]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]
    assert batch["labels"].tolist() == [[eos, 10, 11, 12, eos], [eos, 20, eos, IGNORE_INDEX, IGNORE_INDEX]]

    padded = CausalLMCollator(pad_token_id=eos, pad_to_multiple_of=8)(features)
    assert padded["input_ids"].shape == (2, 8)


def test_causal_lm_loss_is_mean_next_token_nll(tiny_model, tokenizer):
    """The labels the collator builds give HF's loss = −mean_t log P(x_t | x_<t) over the real tokens."""
    encoded = encode_sentences(tokenizer, ["The cat sat on the mat.", "Hello there."])
    batch = CausalLMCollator(tokenizer.eos_token_id)([{"input_ids": ids} for ids in encoded])

    with torch.no_grad():
        out = tiny_model(**batch)

    log_probs = F.log_softmax(out.logits, dim=-1)
    nll = [
        -log_probs[i, t - 1, ids[t]]
        for i, ids in enumerate(encoded)
        for t in range(1, len(ids))
    ]

    assert torch.allclose(out.loss, torch.stack(nll).mean(), atol=1e-5)
