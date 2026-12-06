"""prepare_swipe / preprocess / kept_rows against model.ipynb's, and against the cached tensors in cache/."""
import pytest
import torch

from swipe.data.layout import qwerty
from swipe.data.swipes import SwipeTensors, kept_rows, prepare_swipe, preprocess, resample_points

ROWS = 400


@pytest.fixture(scope="module")
def rows(val_split):
    return val_split.select(range(ROWS))


def test_layout_matches_notebook(nb):
    ours = qwerty()
    assert ours.letters == nb["QWERTY"].letters and ours.char_to_idx == nb["QWERTY"].char_to_idx
    assert torch.equal(ours.keys, nb["QWERTY"].keys) and torch.equal(ours.mask, nb["QWERTY"].mask)
    assert ours.radii.shape == (26, 2)


def test_prepare_swipe_matches_notebook_row_by_row(nb, rows):
    layout = qwerty()
    kept = 0

    for row in rows:
        ours = prepare_swipe(row["word"], row["data"], layout.char_to_idx)
        theirs = nb["prepare_swipe"](row["word"], row["data"], nb["QWERTY"].char_to_idx)
        assert (ours is None) == (theirs is None)

        if ours is not None:
            kept += 1
            assert torch.equal(ours[0], theirs[0]) and torch.equal(ours[1], theirs[1])
            # the trajectory half on its own is the same resampling
            assert torch.equal(resample_points(row["data"]), ours[0])

    assert kept > 0.9 * ROWS


def test_preprocess_reproduces_the_cached_split(rows, val_swipes):
    ours = preprocess(rows)
    n = len(ours)
    assert kept_rows(rows) == [i for i in range(ROWS) if prepare_swipe(
        rows[i]["word"], rows[i]["data"], qwerty().char_to_idx) is not None]

    cached = val_swipes.head(n)
    assert torch.equal(ours.x, cached.x)
    assert torch.equal(ours.targets, cached.targets)
    assert torch.equal(ours.lengths, cached.lengths)


def test_cached_row_index_matches_kept_rows(rows):
    from locations import CACHE

    cached = torch.load(CACHE / "swipe1_val_rows.pt")
    ours = kept_rows(rows)
    assert cached[:len(ours)] == ours


def test_swipe_tensors_batches_match_notebook(nb, val_swipes):
    data = val_swipes.head(300)
    theirs = nb["SwipeTensors"](data.x, data.targets, data.lengths)

    for a, b in zip(data.batches(64, shuffle=True, drop_last=True, seed=5),
                    theirs.batches(64, shuffle=True, drop_last=True, seed=5)):
        for u, v in zip(a, b):
            assert torch.equal(u, v)


def test_resample_points_rejects_degenerate_input():
    assert resample_points([]) is None
    assert resample_points([{"x": 0.1, "y": 0.1, "t": 5}]) is None
    assert resample_points([{"x": 0.1, "y": 0.1, "t": 5}, {"x": 0.2, "y": 0.1, "t": 5}]) is None  # one timestamp
    assert resample_points([{"x": 0.1, "y": 0.1, "t": 9}, {"x": 0.2, "y": 0.1, "t": 5}]) is None  # time goes back
    out = resample_points([{"x": 0.1, "y": 0.5, "t": 0}, {"x": 0.9, "y": 0.5, "t": 500}])
    assert out.shape == (2, 64) and out.dtype == torch.float32
