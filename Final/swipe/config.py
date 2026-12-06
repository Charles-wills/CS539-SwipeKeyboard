"""
    Configuration: every default lives in a TOML file under Final/configs/, one namespace per file
    (paths, run, encoder, decoder, search, lm, demo, plot). Override any field from the command line with
    --set file.section.field=value, as context_lm's --set does: the value is parsed as JSON when it can be
    (numbers, true/false, null, lists), else kept as a string; inf and -inf are floats. Unknown keys are an error.

        swipe train-encoder --set encoder.train.epochs=2 --set encoder.model.TCN.dropout=0.2
        swipe tune-alpha --set lm.rerank.top_k=20

    --dry-run merges configs/dry_run.toml on top, and an experiment merges its own [overrides] table.
    Relative paths in the configs resolve against the repository root (REPO_ROOT, the directory holding Final/).
"""
import contextlib
import copy
import json
import os
import tomllib
from pathlib import Path

FINAL_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = FINAL_DIR.parent
CONFIG_DIR = FINAL_DIR / "configs"
EXPERIMENT_DIR = CONFIG_DIR / "experiments"
NAMESPACES = ("paths", "run", "encoder", "decoder", "search", "lm", "demo", "plot")


def load_file(name, config_dir=None):
    with open(Path(config_dir or CONFIG_DIR) / f"{name}.toml", "rb") as f:
        return tomllib.load(f)


def merge(base, update, path="", strict=True):
    """Deep-merges `update` into `base` in place; with strict, every key of update must already exist in base."""
    for key, value in update.items():
        where = f"{path}.{key}" if path else key

        if strict and key not in base:
            raise KeyError(f"unknown setting {where}")

        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value, where, strict)
        else:
            base[key] = copy.deepcopy(value)

    return base


def parse_value(raw):
    if raw in ("inf", "+inf", "-inf", "nan"):
        return float(raw)

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def set_value(config, dotted, value):
    """config[a][b][c] = value for dotted 'a.b.c'; the key must exist."""
    *parents, leaf = dotted.split(".")
    node = config

    for key in parents:
        if not isinstance(node, dict) or key not in node:
            raise KeyError(f"unknown setting {dotted}")
        node = node[key]

    if not isinstance(node, dict) or leaf not in node:
        raise KeyError(f"unknown setting {dotted}: use file.section.field, files {list(NAMESPACES)}")

    node[leaf] = value


def load_config(overrides=(), dry_run=False, experiment=None, config_dir=None):
    """
        The full configuration tree {namespace: {...}}: the defaults, then the experiment's [overrides] (with
        experiment, a name or a loaded experiment dict), then dry_run.toml (with dry_run: a dry run stays small
        even for an experiment that sets 60 epochs), then the --set overrides.
    """
    config = {name: load_file(name, config_dir) for name in NAMESPACES}
    config["dry_run"] = bool(dry_run)

    if experiment is not None:
        spec = load_experiment(experiment) if isinstance(experiment, str) else experiment
        merge(config, spec.get("overrides", {}))

    if dry_run:
        merge(config, load_file("dry_run", config_dir))

    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise KeyError(f"--set expects file.section.field=value, got {item!r}")
        set_value(config, key.strip(), parse_value(raw.strip()))

    return config


def list_experiments():
    return sorted(p.stem for p in EXPERIMENT_DIR.glob("*.toml"))


def load_experiment(name):
    path = EXPERIMENT_DIR / f"{name}.toml"

    if not path.exists():
        raise KeyError(f"unknown experiment {name!r}: one of {list_experiments()}")

    with open(path, "rb") as f:
        spec = tomllib.load(f)

    spec.setdefault("name", name)
    spec.setdefault("params", {})
    spec.setdefault("overrides", {})

    return spec


def repo_path(path):
    """An absolute Path for a config path (relative paths are relative to the repository root)."""
    path = Path(path)

    return path if path.is_absolute() else REPO_ROOT / path


@contextlib.contextmanager
def in_repo_root():
    """Runs the block from the repository root, where the configs' relative paths point (as in model.ipynb)."""
    previous = os.getcwd()
    os.chdir(REPO_ROOT)

    try:
        yield REPO_ROOT
    finally:
        os.chdir(previous)
