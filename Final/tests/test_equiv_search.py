"""Lexicon, trie, beam search and the shared bundle against model.ipynb's, on the real wordlist and checkpoint."""
import pytest
import torch
import torch.nn.functional as F

from swipe.config import load_config
from swipe.data.encoded import EncodedSwipes
from swipe.data.layout import qwerty
from swipe.gesture.decoder import EncoderEmissions, WordScorer
from swipe.gesture.encoder import build_encoder
from swipe.search.beam import beam_accuracy, beam_search
from swipe.search.bundle import build_bundle, load_bundle, save_bundle
from swipe.search.lexicon import Lexicon
from swipe.search.trie import Trie

N_SWIPES = 64


@pytest.fixture(scope="module")
def lexicon_pair(nb, wordlist, val_swipes):
    """Both implementations built the way cell 35 does: wordlist, then evaluation targets, trie, build."""
    val = val_swipes.head(N_SWIPES)
    out = []

    for lex_cls, trie_cls, layout in ((Lexicon, Trie, qwerty()), (nb["Lexicon"], nb["Trie"], nb["QWERTY"])):
        lexicon = lex_cls(layout, wordlist)
        wordlist_ids = lexicon.add_wordlist()
        word_ids = lexicon.word_ids(val)
        kwargs = {"device": "cpu"}
        trie = trie_cls(lexicon, sorted(set(wordlist_ids) | set(word_ids.tolist())), num_classes=27, **kwargs)
        lexicon.build(device="cpu")
        out.append((lexicon, trie, word_ids))

    return out


@pytest.fixture(scope="module")
def encoded(nb, encoder_state, val_swipes, lexicon_pair):
    encoder = build_encoder(encoder_state["model_config"])
    encoder.load_state_dict(encoder_state["model"])
    encoder.eval().requires_grad_(False)
    (_, _, word_ids), (_, _, word_ids_nb) = lexicon_pair
    data = val_swipes.head(N_SWIPES)

    ours = EncodedSwipes.encode(encoder, data, word_ids, 32, device="cpu")
    theirs = nb["EncodedSwipes"].encode(encoder, data, word_ids_nb, 32, device="cpu")
    assert torch.equal(ours.x, theirs.x)
    return ours


def test_lexicon_and_trie_match(lexicon_pair):
    (lex, trie, ids), (lex_nb, trie_nb, ids_nb) = lexicon_pair
    assert lex.words == lex_nb.words and lex.sequences == lex_nb.sequences and torch.equal(ids, ids_nb)
    for name in ("targets", "lengths", "freq"):
        assert torch.equal(getattr(lex, name), getattr(lex_nb, name))
    for name in ("child", "parent", "label", "depth", "word"):
        assert torch.equal(getattr(trie, name), getattr(trie_nb, name))
    assert (trie.sentinel, trie.words) == (trie_nb.sentinel, trie_nb.words)


def test_beam_search_candidates_match(nb, lexicon_pair, encoded):
    (lex, trie, _), (lex_nb, trie_nb, _) = lexicon_pair
    beam = load_config()["search"]["beam"]
    emissions = EncoderEmissions(qwerty(), 8)
    log_probs = emissions(encoded.x.float())[..., :emissions.num_classes]
    args = dict(beam_width=beam["beam_width"], prune_gamma=beam["prune_gamma"], prune_beta=beam["prune_beta"], top_k=10)

    words, scores = beam_search(log_probs, trie, lex, WordScorer(*beam["encoder_scoring"]), **args)
    words_nb, scores_nb = nb["beam_search"](log_probs, trie_nb, lex_nb, nb["WordScorer"](*beam["encoder_scoring"]), **args)

    assert torch.equal(words, words_nb) and torch.equal(scores, scores_nb)
    found = [[lex.words[w] for w in row if w >= 0] for row in words.tolist()]
    assert all(found)  # every swipe gets candidates

    decode = lambda f: emissions(f)[..., :emissions.num_classes]
    config = dict(beam, batch_size=16)
    ours = beam_accuracy(decode, encoded, trie, lex, WordScorer(*beam["encoder_scoring"]), config)
    theirs = nb["beam_accuracy"](decode, encoded, trie_nb, lex_nb, nb["WordScorer"](*beam["encoder_scoring"]), config)
    assert ours == theirs and set(ours) == {"top-1", "top-3", "top-10"}


def test_bundle_matches_cell_27_order(nb, wordlist, val_swipes, tmp_path):
    """build_bundle follows cell 27: wordlist, all targets, trie (+ eval targets), negatives, build."""
    from swipe.data.swipes import SwipeTensors
    from locations import CACHE

    splits = {"val": val_swipes.head(200), "test": SwipeTensors.load(str(CACHE / "swipe1_test.pt")).head(200)}
    config = load_config()
    bundle = build_bundle(splits, config, negatives=False, device="cpu", verbose=False)

    lexicon = nb["Lexicon"](nb["QWERTY"], wordlist)
    wordlist_ids = lexicon.add_wordlist()
    word_ids = {name: lexicon.word_ids(data) for name, data in splits.items()}
    eval_ids = torch.cat([word_ids["val"], word_ids["test"]]).unique().tolist()
    trie = nb["Trie"](lexicon, sorted(set(wordlist_ids) | set(eval_ids)), num_classes=27)
    lexicon.build()

    assert bundle.lexicon.words == lexicon.words
    assert all(torch.equal(bundle.word_ids[n], word_ids[n]) for n in splits)
    assert torch.equal(bundle.trie.child, trie.child) and torch.equal(bundle.lexicon.freq, lexicon.freq)

    save_bundle(bundle, str(tmp_path / "b.pt"))
    back = load_bundle(str(tmp_path / "b.pt"), device="cpu")
    assert back.lexicon.words == bundle.lexicon.words and torch.equal(back.trie.child, bundle.trie.child)
    assert torch.equal(back.lexicon.targets, bundle.lexicon.targets) and back.lexicon.index == bundle.lexicon.index
