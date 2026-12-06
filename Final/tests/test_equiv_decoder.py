"""The moved decoder, losses, optimizer and decoder training loop against model.ipynb's."""
import math

import pytest
import torch
import torch.nn.functional as F

from swipe.config import load_config
from swipe.data.encoded import EncodedSwipes
from swipe.data.layout import qwerty
from swipe.data.negatives import HardNegatives
from swipe.gesture import losses
from swipe.gesture.decoder import EncoderEmissions, FixedLayoutDecoder, WordScorer
from swipe.gesture.optim import Lion, warmup_cosine
from swipe.gesture.training import evaluate_decoder, train_decoder
from swipe.search.lexicon import Lexicon

WORDS = {"the": 255, "there": 200, "their": 190, "three": 150, "then": 180, "them": 170, "these": 160, "hello": 120,
         "help": 140, "held": 100, "world": 150, "word": 160, "would": 200, "wood": 90, "keys": 80, "key": 120}


def decoder_config():
    return load_config()["decoder"]


def models(nb, seed=0):
    torch.manual_seed(seed)
    em = EncoderEmissions(qwerty(), 8)
    dec = FixedLayoutDecoder(em.out_features, em.num_classes, **decoder_config()["model"])
    torch.manual_seed(seed)
    em_nb = nb["EncoderEmissions"](nb["QWERTY"], 8)
    dec_nb = nb["FixedLayoutDecoder"](em_nb.out_features, em_nb.num_classes, **nb["DECODER_CONFIG"])
    return em, dec, em_nb, dec_nb


def lexicons(nb):
    ours, theirs = Lexicon(qwerty(), WORDS), nb["Lexicon"](nb["QWERTY"], WORDS)
    assert ours.add_wordlist() == theirs.add_wordlist()
    return ours.build(device="cpu"), theirs.build(device="cpu")


def fake_negatives(cls, lexicon, k=4):
    """A HardNegatives pool without the Hub: each word's negatives are the next k lexicon words."""
    pool = cls.__new__(cls)
    v = len(lexicon.words)
    pool.table = torch.cat([torch.full((1, k), -1), (torch.arange(v).unsqueeze(1) + torch.arange(1, k + 1)) % v])
    pool.row = torch.arange(1, v + 1)
    return pool


def features(n=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 32, 65, generator=g)


def test_decoder_parameter_count_and_identity_at_init(nb):
    em, dec, em_nb, dec_nb = models(nb)
    assert em.out_features == em_nb.out_features == 92  # paper: 92
    sa, sb = dec.state_dict(), dec_nb.state_dict()
    assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    x = em(features())
    assert torch.allclose(F.log_softmax(dec(x), -1), x[..., :em.num_classes], atol=1e-4)


def test_emissions_and_decoder_outputs_match(nb):
    em, dec, em_nb, dec_nb = models(nb)
    with torch.no_grad():  # a non-zero head, so the decoder is not the identity
        for d in (dec, dec_nb):
            torch.manual_seed(7)
            d.head.weight.normal_(std=0.1)
    f = features()
    assert torch.equal(em(f), em_nb(f))
    dec.eval(), dec_nb.eval()
    assert torch.equal(dec(em(f)), dec_nb(em_nb(f)))


def test_losses_match(nb):
    ours_lex, nb_lex = lexicons(nb)
    em, dec, *_ = models(nb)
    torch.manual_seed(2)
    log_probs = F.log_softmax(torch.randn(6, 32, em.num_classes), -1)
    word_ids = torch.tensor([0, 1, 2, 3, 4, 5])
    targets, lengths = ours_lex.targets[word_ids], ours_lex.lengths[word_ids]

    nll = losses.ctc_nll(log_probs, targets, lengths)
    assert torch.equal(nll, nb["ctc_nll"](log_probs, targets, lengths))

    negative_ids = torch.tensor([[6, 7, 8]] * 6)
    scorer, scorer_nb = WordScorer(0.3, 0.025, 1.8), nb["WordScorer"](0.3, 0.025, 1.8)
    scores = losses.rank_scores(log_probs, word_ids, nll, negative_ids, ours_lex, scorer)
    assert torch.equal(scores, nb["rank_scores"](log_probs, word_ids, nll, negative_ids, nb_lex, scorer_nb))

    valid = torch.ones(6, 4, dtype=torch.bool)
    valid[0, 2:] = False
    assert torch.equal(losses.lambda_loss(scores, valid, 10.0, 1.0), nb["lambda_loss"](scores, valid, 10.0, 1.0))
    a, b = log_probs.chunk(2)
    assert torch.equal(losses.consistency_loss(a, b), nb["consistency_loss"](a, b))


def test_lion_and_schedule_match(nb):
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(10))
    q = torch.nn.Parameter(p.detach().clone())
    ours, theirs = Lion([p], 1e-2, (0.9, 0.98), 3e-3), nb["Lion"]([q], 1e-2, (0.9, 0.98), 3e-3)

    for step in range(3):
        g = torch.randn(10)
        p.grad, q.grad = g.clone(), g.clone()
        ours.step(), theirs.step()
    assert torch.equal(p, q)

    f, g = warmup_cosine(100, 5, 0.02), nb["warmup_cosine"](100, 5, 0.02)
    assert [f(s) for s in range(120)] == [g(s) for s in range(120)]


def encoded_pair(nb, ours_lex, nb_lex, n=48):
    word_ids = torch.arange(n) % len(ours_lex.words)
    f = features(n)
    targets, lengths = ours_lex.targets[word_ids], ours_lex.lengths[word_ids]
    return (EncodedSwipes(f, targets, lengths, word_ids),
            nb["EncodedSwipes"](f.clone(), targets.clone(), lengths.clone(), word_ids.clone()))


def test_train_decoder_matches_notebook(nb, tmp_path):
    """Two epochs of the decoder loop, ranking on from the start: identical history, weights and scorer."""
    ours_lex, nb_lex = lexicons(nb)
    data, data_nb = encoded_pair(nb, ours_lex, nb_lex)
    config = dict(decoder_config()["train"], epochs=2, batch_size=16, eval_batch_size=16, log_every=1,
                  rank_gate=math.inf, negatives_per_word=3, resume=False)

    em, dec, em_nb, dec_nb = models(nb)
    scorer = WordScorer(*config["scorer_init"])
    torch.manual_seed(11)
    records = []
    history = train_decoder(dec, scorer, em, data, data, fake_negatives(HardNegatives, ours_lex), ours_lex,
                            dict(config, checkpoint_dir=str(tmp_path / "ours")), log=records.append)

    scorer_nb = nb["WordScorer"](*config["scorer_init"])
    config_nb = dict(nb["DECODER_TRAIN_CONFIG"], **{k: config[k] for k in (
        "epochs", "batch_size", "eval_batch_size", "log_every", "rank_gate", "negatives_per_word", "resume")})
    torch.manual_seed(11)
    history_nb = nb["train_decoder"](dec_nb, scorer_nb, em_nb, data_nb, data_nb,
                                     fake_negatives(nb["HardNegatives"], nb_lex), nb_lex,
                                     dict(config_nb, checkpoint_dir=str(tmp_path / "nb")))

    strip = lambda h: [{k: v for k, v in r.items() if k != "seconds"} for r in h]
    assert strip(history) == strip(history_nb)
    sa, sb = dec.state_dict(), dec_nb.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert torch.equal(scorer.freq_weight, scorer_nb.freq_weight)
    assert any(r["event"] == "train" for r in records) and sum(r["event"] == "val" for r in records) == 3

    m = evaluate_decoder(dec, scorer, em, data, fake_negatives(HardNegatives, ours_lex), ours_lex, 16)
    m_nb = nb["evaluate_decoder"](dec_nb, scorer_nb, em_nb, data_nb, fake_negatives(nb["HardNegatives"], nb_lex),
                                  nb_lex, 16)
    assert m == m_nb


def test_encoded_swipes_round_trip(tmp_path):
    data = EncodedSwipes(features(8).half(), torch.zeros(8, 32, dtype=torch.long), torch.full((8,), 3),
                         torch.arange(8))
    data.save(str(tmp_path / "x.pt"))
    back = EncodedSwipes.load(str(tmp_path / "x.pt"), device="cpu")
    assert torch.equal(back.x, data.x) and torch.equal(back.word_ids, data.word_ids)
