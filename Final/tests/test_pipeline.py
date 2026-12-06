"""
    The end-to-end pipeline: decode(trajectory, context) gives what offline evaluation gives for the same swipe,
    falls back (and says so) when a model is missing, and combines the scores as S(w) = α log P_swipe + (1 − α) log P_LM.
"""
import json

import pytest
import torch

from locations import CACHE, CHECKPOINTS, LM_CHECKPOINT, need
from swipe.config import load_config
from swipe.pipeline import checkpoints as ckpt


def isolated(tmp_path, *overrides, dry_run=False):
    """A config whose runs/ and lexicon cache are temporary, so only the root checkpoints/ are found."""
    return load_config([f"paths.runs_dir={json.dumps(str(tmp_path / 'runs'))}",
                        f"paths.lexicon_dir={json.dumps(str(tmp_path / 'lexicon'))}",
                        'lm.model.device="cpu"', *overrides], dry_run=dry_run)


@pytest.fixture(scope="module")
def module_tmp(tmp_path_factory):
    return tmp_path_factory.mktemp("pipeline")


@pytest.fixture(scope="module")
def encoder_only(module_tmp):
    need(CHECKPOINTS / "encoder_best.pt", CACHE / "swipe1_val.pt", CACHE / "swipe1_test.pt")
    from swipe.pipeline.pipeline import SwipePipeline

    return SwipePipeline.load(isolated(module_tmp), use_decoder=True, use_lm=False, device="cpu", verbose=False)


def test_fallbacks_are_reported(encoder_only):
    status = encoder_only.status
    assert status["encoder"] == "checkpoints/encoder_best.pt (epoch 1 of 120)"
    assert status["decoder"].startswith("not trained: encoder-only")
    assert status["lm"].startswith("off: swipe scores only") and encoder_only.alpha == 1.0
    assert encoder_only.mode == "encoder"


def test_decode_matches_offline_beam_search(encoder_only, val_swipes):
    """Same candidates and scores as encoding the cached split and beam searching it, as `swipe evaluate` does."""
    from swipe.data.encoded import EncodedSwipes
    from swipe.search.beam import beam_search

    pipeline, beam = encoder_only, encoder_only.config["search"]["beam"]
    swipes = val_swipes.head(6)
    encoded = EncodedSwipes.encode(pipeline.encoder, swipes, torch.zeros(6, dtype=torch.long), 6, device="cpu")
    features, _, _, _ = next(encoded.batches(6))
    ids, scores = beam_search(pipeline.decode_features(features), pipeline.bundle.trie, pipeline.bundle.lexicon,
                              pipeline.scorer, beam_width=beam["beam_width"], prune_gamma=beam["prune_gamma"],
                              prune_beta=beam["prune_beta"], top_k=10)

    for i in range(6):
        decoded = pipeline.decode(swipes.x[i], top_k=10)
        offline = [(pipeline.bundle.lexicon.words[j], s) for j, s in zip(ids[i].tolist(), scores[i].tolist()) if j >= 0]

        assert [c.word for c in decoded.candidates] == [w for w, _ in offline]
        torch.testing.assert_close(torch.tensor([c.swipe_score for c in decoded.candidates]),
                                   torch.tensor([s for _, s in offline]), atol=1e-3, rtol=0)
        # without an LM, S(w) is log P_swipe: the beam's order
        assert all(c.combined == c.swipe_logp for c in decoded.candidates)
        assert torch.isnan(torch.tensor([c.lm_logp for c in decoded.candidates])).all()


def test_raw_points_go_through_the_training_resampling(encoder_only):
    from swipe.data.layout import qwerty
    from swipe.data.swipes import resample_points

    layout = qwerty()
    keys = [layout.keys[layout.letters.index(c)].tolist() for c in "hello"]
    points, t = [], 1_700_000_000_000
    for (x0, y0), (x1, y1) in zip(keys, keys[1:]):
        for s in range(8):
            points.append({"x": x0 + (x1 - x0) * s / 8, "y": y0 + (y1 - y0) * s / 8, "t": t})
            t += 16
    points.append({"x": keys[-1][0], "y": keys[-1][1], "t": t})

    from_points = encoder_only.decode(points, top_k=5)
    from_xy = encoder_only.decode(resample_points(points), top_k=5)
    assert [c.word for c in from_points.candidates] == [c.word for c in from_xy.candidates]
    assert "hello" in [c.word for c in from_points.candidates]

    with pytest.raises(ValueError):
        encoder_only.decode(points[:1])


def test_partial_lm_untuned_alpha_and_fusion(module_tmp, val_swipes):
    need(CHECKPOINTS / "encoder_best.pt", LM_CHECKPOINT)
    from swipe.pipeline.pipeline import SwipePipeline

    pipeline = SwipePipeline.load(isolated(module_tmp), use_decoder=False, use_lm=True, device="cpu", verbose=False)
    assert pipeline.status["lm"] == "checkpoints/context_lm/checkpoint-5639 (partial: epoch 1 of 3)"
    assert pipeline.status["alpha"].startswith("α = 0.50 (untuned") and pipeline.alpha == 0.5

    decoded = pipeline.decode(val_swipes.x[0], context="I would like to", top_k=10)
    c = decoded.candidates
    assert len(c) == 10
    for candidate in c:
        expected = 0.5 * candidate.swipe_logp + 0.5 * candidate.lm_logp
        assert candidate.combined == pytest.approx(expected, abs=1e-5)
    assert [x.combined for x in c] == sorted((x.combined for x in c), reverse=True)


def test_dry_runs_prefer_real_checkpoints(tmp_path):
    """A dry run's own models are used only where nothing real exists (no decoder yet: the dry-run decoder)."""
    need(CHECKPOINTS / "encoder_best.pt", LM_CHECKPOINT)
    config = isolated(tmp_path, dry_run=True)
    dry = tmp_path / "runs" / "dry_run"
    for path in (dry / "encoder/main/checkpoints/encoder_best.pt", dry / "decoder/main/checkpoints/decoder_best.pt"):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"x")
    (dry / "lm/main/checkpoints/final").mkdir(parents=True)

    assert ckpt.find_encoder(config).label == "checkpoints/encoder_best.pt"
    assert ckpt.find_decoder(config).path == dry / "decoder/main/checkpoints/decoder_best.pt"
    assert ckpt.find_lm(config).label == "checkpoints/context_lm/checkpoint-5639 (partial: epoch 1 of 3)"

    real = isolated(tmp_path)
    assert ckpt.find_decoder(real) is None or "dry_run" not in str(ckpt.find_decoder(real).path)


def test_alpha_is_used_only_if_tuned_on_these_models(tmp_path):
    need(CHECKPOINTS / "encoder_best.pt", LM_CHECKPOINT)
    config = isolated(tmp_path)
    encoder, lm = ckpt.find_encoder(config), ckpt.find_lm(config)

    directory = tmp_path / "runs" / "rerank" / "encoder"
    directory.mkdir(parents=True)
    (directory / "summary.json").write_text(json.dumps({"rows": [], "selected": {"alpha": 0.65}}))

    def tuned_on(encoder_sha, lm_sha):
        (directory / "meta.json").write_text(json.dumps({"inputs": {"encoder": {"sha256": encoder_sha},
                                                                    "lm": {"sha256": lm_sha}}}))
        return ckpt.find_alpha(config, "encoder", encoder, None, lm)

    alpha, label = tuned_on(encoder.sha256(), lm.sha256())
    assert alpha == 0.65 and "tuned on validation" in label

    alpha, label = tuned_on(encoder.sha256(), "another LM")
    assert alpha == 0.5 and "untuned" in label
