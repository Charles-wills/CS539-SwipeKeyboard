"""Shared plumbing for the CLI steps and the experiments: data, lexicon, encoded features, runs."""
import json
import os

import torch

from ..config import repo_path
from ..data.swipes import SwipeTensors, kept_rows, preprocess
from ..runs import Run, read_metrics
from ..utils.device import DEVICE

SPLITS = ("train", "val", "test")


def say(*parts):
    print(*parts, flush=True)


def subset(config, name):
    return config["run"]["subset"].get(name, 0) or 0


def cache_path(config, name, suffix=""):
    return repo_path(config["paths"]["cache_dir"]) / f"swipe1_{name}{suffix}.pt"


def load_swipes(config, names=SPLITS, hf_splits=None):
    """
        {name: SwipeTensors} from the preprocessed caches (model.ipynb's preprocess(..., cache=...)), cut to the run's
        subset sizes (dry runs: the first 20k / 5k / 5k swipes, as the notebook's DRY_RUN). Missing caches are
        preprocessed from the dataset once and saved.
    """
    out = {}

    for name in names:
        path = cache_path(config, name)

        if not path.exists() and hf_splits is None:
            from ..data.dataset import load_splits

            hf_splits = load_splits(config)

        data = preprocess(None if path.exists() else hf_splits[name], cache=str(path))
        n = subset(config, name)
        out[name] = data.head(n) if n else data

    return out


def load_contexts(config, name, n=None, hf_split=None):
    """Each kept swipe's sentence context (the words before it) and target word, in SwipeTensors order (cell 35)."""
    from ..data.dataset import load_splits
    from ..pipeline.candidates import sentence_contexts

    hf_split = hf_split or load_splits(config, names=(name,))[name]
    rows_cache = cache_path(config, name, "_rows")
    rows = kept_rows(hf_split, cache=str(rows_cache) if not config.get("dry_run") or rows_cache.exists() else None)
    rows = rows[:n] if n else rows

    return sentence_contexts(hf_split, rows)


def bundle(config, swipes, negatives=False, device=DEVICE, verbose=True):
    """The shared lexicon / trie / negatives for these splits (see search/bundle.py), cached under lexicon_dir."""
    from ..data.layout import qwerty
    from ..search.bundle import build_bundle

    cache_dir = repo_path(config["paths"]["lexicon_dir"])
    if config.get("dry_run"):
        from ..runs import runs_root

        cache_dir = runs_root(config) / "lexicon"

    return build_bundle(swipes, config, qwerty(), negatives=negatives, cache_dir=str(cache_dir), device=device,
                        verbose=verbose)


def eval_splits_config(config):
    """The config with full validation and test splits: the evaluation lexicon always adds every val/test target."""
    return dict(config, run=dict(config["run"], subset={**config["run"]["subset"], "val": 0, "test": 0}))


def open_run(config, kind, name, question=None, fresh=False):
    run = Run(config, kind, name, question=question, fresh=fresh)
    say(f"run: {run.dir}")
    return run


def seed_metrics(run, history, steps_per_epoch=None, source=None):
    """Seeds an empty metrics.jsonl with a resumed checkpoint's per-epoch history, so the curves are continuous."""
    if run.has_metrics() or not history:
        return

    for entry in history:
        record = {"event": "val", **entry, "seeded_from": str(source)}
        if steps_per_epoch:
            record["global_step"] = entry["epoch"] * steps_per_epoch
        run.log(record)


def encoded_split_paths(directory, names=SPLITS):
    return {name: directory / f"swipe1_{name}.pt" for name in names}


def write_encoded_meta(directory, info):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "meta.json").write_text(json.dumps(info, indent=1))


def read_encoded_meta(directory):
    path = directory / "meta.json"
    return json.loads(path.read_text()) if path.exists() else None


def last_val(run_dir):
    """The last validation record of a run's metrics.jsonl, or None."""
    vals = [r for r in read_metrics(run_dir) if r.get("event") == "val"]
    return vals[-1] if vals else None


def topk_row(method, split, metrics, n, **extra):
    """A summary row; metrics holds "top-1" etc. (missing ks are left out)."""
    row = {"method": method, "split": split, "n": n}
    row.update({k: float(v) for k, v in metrics.items() if k.startswith("top-")})
    row.update(extra)
    return row


def to_device(swipes, device=DEVICE):
    return {name: data.to(device) for name, data in swipes.items()}


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def free(*objects):
    for o in objects:
        del o
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
