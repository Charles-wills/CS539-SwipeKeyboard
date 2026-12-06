"""The demo's synthetic swipes and its headless path (the window itself: `swipe demo --self-test`, in test_cli.py)."""
import json

import pytest

from locations import CACHE, CHECKPOINTS, need
from swipe.config import load_config
from swipe.data.layout import qwerty
from swipe.data.swipes import T_IN, resample_points
from swipe.utils.demo import format_candidates, headless, ideal_swipe


def test_ideal_swipe_runs_through_the_key_centres_at_60_hz():
    layout = qwerty()
    points = ideal_swipe("Hello", layout)
    centre = lambda c: layout.keys[layout.char_to_idx[c] - 1].tolist()

    assert [points[0]["x"], points[0]["y"]] == pytest.approx(centre("h"))
    assert [points[-1]["x"], points[-1]["y"]] == pytest.approx(centre("o"))
    steps = {b["t"] - a["t"] for a, b in zip(points, points[1:])}
    assert steps <= {16, 17}                                    # 1000 / 60 ms, rounded
    # "ll" collapses: the path goes h -> e -> l -> o, so it passes through l's centre once
    assert sum(1 for p in points if [p["x"], p["y"]] == pytest.approx(centre("l"))) == 1

    assert resample_points(points).shape == (2, T_IN)
    assert len(ideal_swipe("a", layout)) >= 2                   # a tap still moves
    with pytest.raises(ValueError):
        ideal_swipe("123", layout)


def test_headless_decodes_the_ideal_swipe(tmp_path, capsys):
    need(CHECKPOINTS / "encoder_best.pt", CACHE / "swipe1_val.pt", CACHE / "swipe1_test.pt")
    config = load_config([f"paths.runs_dir={json.dumps(str(tmp_path / 'runs'))}",
                          f"paths.lexicon_dir={json.dumps(str(tmp_path / 'lexicon'))}"])

    decoded = headless(config, word="hello", use_lm=False)
    words = [c.word for c in decoded.candidates]
    assert len(words) == config["demo"]["decode"]["top_k"] and "hello" in words[:3]

    out = capsys.readouterr().out
    assert "ideal swipe of 'hello'" in out and format_candidates(decoded) in out
