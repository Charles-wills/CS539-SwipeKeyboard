"""
    Baseline: SHARK²-style template matching (Kristensson & Zhai, 2004), with no training.

    Every word of the evaluation lexicon has an ideal trajectory: the polyline through its letters' key centres
    (repeated letters collapse). The swipe and each template are resampled to n points spaced evenly along their
    length, in physical units (x stretched by the keyboard's aspect ratio, since the dataset normalizes x and y by
    the canvas width and height separately). Then, as in SHARK²:

        shape channel     x_s: mean distance between corresponding points after moving both centroids to the
                          origin and scaling both so the larger bounding-box side is 1
        location channel  x_l: mean distance between corresponding points as they are
        pruning           only the `candidates` templates whose start and end points are nearest the swipe's
                          (the sum of the two distances) are compared

        log score(w) = −x_s² / (2 σ_s²) − x_l² / (2 σ_l²) + λ_f · f_w      (f_w: the AOSP 0-255 frequency field)

    Simplified from SHARK²: the location channel is a plain mean distance (no position weighting or tunnel), and
    the pruning keeps a fixed number of templates instead of a radius. Neither the paper nor model.ipynb sets n,
    the pruning size or (σ_s, σ_l, λ_f): n and `candidates` are fixed in configs/experiments/baseline_shark2.toml,
    and (σ_s, σ_l, λ_f) are chosen on validation over that file's grid.
"""
import itertools
import time

import torch

from ..data.layout import qwerty
from ..steps.common import open_run, say, topk_row
from ..steps.evaluate import setup_swipe_eval
from ..utils.device import DEVICE


def resample_by_length(points, n):
    """[B, T, 2] polylines -> [B, n, 2] points evenly spaced along each one's length (one point stays put)."""
    seg = (points[:, 1:] - points[:, :-1]).norm(dim=-1)                       # [B, T - 1]
    cum = torch.cat([torch.zeros_like(seg[:, :1]), seg.cumsum(1)], dim=1)      # [B, T]
    total = cum[:, -1:]
    target = torch.linspace(0, 1, n, device=points.device).unsqueeze(0) * total  # [B, n]

    j = torch.searchsorted(cum.contiguous(), target.contiguous()).clamp(1, points.size(1) - 1)
    lo, hi = cum.gather(1, j - 1), cum.gather(1, j)
    w = ((target - lo) / (hi - lo).clamp(min=1e-12)).clamp(0, 1).unsqueeze(-1)
    a = points.gather(1, (j - 1).unsqueeze(-1).expand(-1, -1, 2))
    b = points.gather(1, j.unsqueeze(-1).expand(-1, -1, 2))

    return torch.where(total.unsqueeze(-1) > 0, a + w * (b - a), points[:, :1].expand(-1, n, -1))


def normalize_shape(points):
    """Centroid at the origin, larger bounding-box side 1 (SHARK²'s shape-channel normalization)."""
    centred = points - points.mean(dim=-2, keepdim=True)
    side = (points.amax(dim=-2) - points.amin(dim=-2)).amax(dim=-1).clamp(min=1e-6)

    return centred / side[..., None, None]


def templates(lexicon, word_ids, layout, n, aspect, device):
    """Ideal trajectories [V, n, 2] of the given lexicon words, in physical units."""
    centres = layout.keys[:len(layout.letters)].clone()
    centres[:, 0] *= aspect
    paths = []

    for i in word_ids:
        keys = [c - 1 for k, c in enumerate(lexicon.sequences[i]) if k == 0 or c != lexicon.sequences[i][k - 1]]
        paths.append(centres[keys])

    width = max(len(p) for p in paths)
    padded = torch.stack([torch.cat([p, p[-1:].expand(width - len(p), 2)]) for p in paths])  # repeat the last key

    out = []
    for start in range(0, len(padded), 8192):
        out.append(resample_by_length(padded[start:start + 8192].to(device), n))

    return torch.cat(out)


def channel_distances(swipes, template_points, template_shapes, candidates):
    """
        For swipes [B, n, 2] (physical units): the `candidates` templates nearest at both ends, and their
        shape and location distances. Returns ids [B, C] (rows of template_points), x_s [B, C], x_l [B, C].
    """
    ends = (torch.cdist(swipes[:, 0], template_points[:, 0]) + torch.cdist(swipes[:, -1], template_points[:, -1]))
    ids = ends.topk(min(candidates, ends.size(1)), dim=1, largest=False).indices          # [B, C]

    shapes = normalize_shape(swipes)
    x_s = (template_shapes[ids] - shapes.unsqueeze(1)).norm(dim=-1).mean(-1)              # [B, C]
    x_l = (template_points[ids] - swipes.unsqueeze(1)).norm(dim=-1).mean(-1)

    return ids, x_s, x_l


def log_scores(x_s, x_l, freq, sigma_shape, sigma_location, freq_weight):
    score = -x_s.square() / (2 * sigma_shape ** 2) + freq_weight * freq
    if sigma_location is not None:
        score = score - x_l.square() / (2 * sigma_location ** 2)
    return score


def distances(vocab, data, word_ids, aspect, n, tpl, shp, params):
    """Per split: candidate ids (as lexicon ids), x_s, x_l, and whether the target survived pruning."""
    out_ids, out_s, out_l = [], [], []

    for start in range(0, len(data.x), params["batch_size"]):
        xy = data.x[start:start + params["batch_size"]].to(DEVICE, torch.float32).transpose(1, 2).clone()  # [B, T, 2]
        xy[..., 0] *= aspect
        swipes = resample_by_length(xy, n)
        ids, x_s, x_l = channel_distances(swipes, tpl, shp, params["candidates"])
        out_ids.append(vocab[ids])
        out_s.append(x_s)
        out_l.append(x_l)

    ids = torch.cat(out_ids)
    return ids, torch.cat(out_s), torch.cat(out_l), (ids == word_ids.to(ids.device).unsqueeze(1)).any(1)


def accuracy(ids, x_s, x_l, freq, word_ids, setting, ks=(1, 3, 10)):
    scores = log_scores(x_s, x_l, freq[ids], *setting)
    top = ids.gather(1, scores.topk(max(ks), dim=1).indices)
    found = top == word_ids.to(top.device).unsqueeze(1)

    return {f"top-{k}": found[:, :k].any(1).float().mean().item() for k in ks}


def run_shark2(config, spec):
    params = spec["params"]
    run = open_run(config, "experiments", spec["name"], question=spec["question"])

    with run:
        from ..steps.common import bundle, eval_splits_config, load_swipes, subset

        full = load_swipes(eval_splits_config(config), ("val", "test"))
        b = bundle(config, full)
        swipes = {}
        for name in ("val", "test"):
            n_split = params["val_swipes"] if name == "val" else subset(config, name)
            n_split = min(n_split or len(full[name]), subset(config, name) or len(full[name]))
            swipes[name] = full[name].head(n_split)

        layout, aspect, n = qwerty(), params["aspect"], params["points"]
        vocab = b.trie.word[b.trie.word >= 0].unique().cpu()                     # the beam search's vocabulary
        started = time.time()
        tpl = templates(b.lexicon, vocab.tolist(), layout, n, aspect, DEVICE)
        shp = normalize_shape(tpl)
        say(f"{len(vocab):,} templates of {n} points in {time.time() - started:.0f}s")

        vocab = vocab.to(DEVICE)
        freq = b.lexicon.freq.to(DEVICE)
        found = {}
        for name, data in swipes.items():
            started = time.time()
            found[name] = distances(vocab, data, b.word_ids[name][:len(data)], aspect, n, tpl, shp, params)
            recall = found[name][3].float().mean().item()
            say(f"{name}: {len(data):,} swipes, target kept by pruning {recall:.1%} ({time.time() - started:.0f}s)")
            run.log({"event": "pruning", "split": name, "recall": recall, "candidates": params["candidates"]})

        grid = params["grid"]
        locations = [None if s == 0 else s for s in grid["sigma_location"]]  # 0: location channel off
        best, best_top1 = None, -1.0
        ids, x_s, x_l, _ = found["val"]
        val_ids = b.word_ids["val"][:len(swipes["val"])]

        for setting in itertools.product(grid["sigma_shape"], locations, grid["freq_weight"]):
            top1 = accuracy(ids, x_s, x_l, freq, val_ids, setting, ks=(1,))["top-1"]
            run.log({"event": "sweep", "param": "shark2", "split": "val", "sigma_shape": setting[0],
                     "sigma_location": setting[1] or 0, "freq_weight": setting[2], "top-1": top1})
            if top1 > best_top1:
                best, best_top1 = setting, top1

        say(f"best on validation: σ_s {best[0]}, σ_l {best[1]}, λ_f {best[2]} (top-1 {best_top1:.2%})")

        rows = []
        for name in ("val", "test"):
            ids, x_s, x_l, kept = found[name]
            acc = accuracy(ids, x_s, x_l, freq, b.word_ids[name][:len(swipes[name])], best)
            rows.append(topk_row("SHARK²-style template matching", name, acc, len(swipes[name]),
                                 pruning_recall=kept.float().mean().item()))
            say(f"{name:>5}  " + "  ".join(f"{k} {v:.2%}" for k, v in acc.items()))
            run.log({"event": name, **rows[-1]})

        selected = {"sigma_shape": best[0], "sigma_location": best[1] or 0, "freq_weight": best[2]}
        run.summary(rows, selected=selected)

    return run
