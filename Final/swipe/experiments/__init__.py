"""
    Baselines and ablations. Each experiment is configs/experiments/<name>.toml (its entry point, the question it
    answers, what changes, what it trains, its cost, entry parameters and config overrides) and writes
    runs/experiments/<name>/ in the shared format. All of them use the same splits, the same evaluation lexicon
    (the AOSP wordlist plus the validation and test targets, Sec. 4.1) and report test top-1/3/10; anything tuned
    is tuned on validation only.

        swipe experiment list
        swipe experiment run beam_encoder [--dry-run] [--set ...]
"""
import importlib

from ..config import list_experiments, load_config, load_experiment

ENTRIES = {
    "decode": "decoding:run_decode",
    "beam_width_sweep": "decoding:run_beam_width_sweep",
    "fusion": "fusion:run_fusion",
    "encoder_ablation": "ablations:run_encoder_ablation",
    "decoder_ablation": "ablations:run_decoder_ablation",
    "prototype": "prototype:run_prototype",
    "shark2": "shark2:run_shark2",
}


def entry(name):
    module, function = ENTRIES[name].split(":")
    return getattr(importlib.import_module(f"{__name__}.{module}"), function)


def run_experiment(name, overrides=(), dry_run=False):
    spec = load_experiment(name)
    config = load_config(overrides, dry_run=dry_run, experiment=spec)

    return entry(spec["entry"])(config, spec)


__all__ = ["ENTRIES", "entry", "list_experiments", "load_experiment", "run_experiment"]
