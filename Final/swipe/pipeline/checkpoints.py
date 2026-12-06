"""
    Finding and loading whatever has been trained. New runs write under runs/; the root checkpoints/ directory holds
    the checkpoints that existed before Final/ (read-only), so every lookup tries the newest run first:

        encoder  runs/encoder/main/checkpoints/encoder_best.pt -> checkpoints/encoder_best.pt
        decoder  runs/decoder/main/checkpoints/decoder_best.pt -> checkpoints/decoder_best.pt -> none (encoder only)
        LM       runs/lm/main/checkpoints/final -> checkpoints/context_lm/final
                 -> the newest checkpoint-* in either (partially trained, and labelled so) -> none
        alpha    runs/rerank/<mode>/summary.json, if it was tuned on these very models -> the config's alpha (untuned)

    Dry runs read the same real checkpoints, and fall back to runs/dry_run/ only where nothing real exists yet
    (so a dry run of the decoder works before any decoder has been trained).
"""
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch

from ..config import repo_path
from ..runs import file_sha256, read_summary, runs_root
from ..utils.device import DEVICE, DTYPE

MODES = ("encoder", "encoder_decoder")


@dataclass
class Found:
    path: Path
    label: str
    partial: bool = False
    info: dict = field(default_factory=dict)

    def sha256(self):
        if "sha256" not in self.info:
            target = self.path
            if target.is_dir():  # an LM directory: its adapter (or full) weights identify it
                weights = [p for p in ("adapter_model.safetensors", "model.safetensors") if (target / p).exists()]
                target = target / weights[0] if weights else None
            self.info["sha256"] = file_sha256(target) if target else None
        return self.info["sha256"]


def _roots(config):
    """runs/, then (dry runs only) runs/dry_run/."""
    roots = [runs_root(dict(config, dry_run=False))]
    if config.get("dry_run"):
        roots.append(runs_root(config))
    return roots


def _first(*paths):
    return next((Path(p) for p in paths if p is not None and Path(p).exists()), None)


def _relative(path):
    try:
        return str(Path(path).relative_to(repo_path(".")))
    except ValueError:
        return str(path)


def _find(config, kind, filename, run_name):
    roots = _roots(config)
    legacy = repo_path(config["paths"]["checkpoint_dir"]) / filename
    path = _first(roots[0] / kind / run_name / "checkpoints" / filename, legacy,
                  *[root / kind / run_name / "checkpoints" / filename for root in roots[1:]])
    return Found(path, _relative(path)) if path else None


def find_encoder(config, run_name="main"):
    return _find(config, "encoder", "encoder_best.pt", run_name)


def find_decoder(config, run_name="main"):
    return _find(config, "decoder", "decoder_best.pt", run_name)


def _newest_checkpoint(directory):
    directory = Path(directory)
    if not directory.is_dir():
        return None

    steps = [(int(m.group(1)), p) for p in directory.iterdir() if (m := re.fullmatch(r"checkpoint-(\d+)", p.name))]
    return max(steps)[1] if steps else None


def lm_progress(path):
    """(epochs done, epochs planned) of an LM checkpoint directory, from trainer_state.json or context_lm.json."""
    path = Path(path)

    if (path / "trainer_state.json").exists():
        state = json.loads((path / "trainer_state.json").read_text())
        return round(state.get("epoch", 0)), state.get("num_train_epochs")

    if (path / "context_lm.json").exists():
        info = json.loads((path / "context_lm.json").read_text())
        epochs = info.get("train_config", {}).get("epochs")
        return epochs, epochs

    return None, None


def find_lm(config, run_name="main"):
    run_dirs = [root / "lm" / run_name / "checkpoints" for root in _roots(config)]
    legacy = repo_path(config["lm"]["train"]["output_dir"])

    # real models first (finished, then partial), and only then a dry run's
    for group in ([run_dirs[0], legacy], run_dirs[1:]):
        for directory in group:
            if (directory / "final").is_dir():
                return Found(directory / "final", _relative(directory / "final"))

        for directory in group:
            newest = _newest_checkpoint(directory)
            if newest is not None:
                done, planned = lm_progress(newest)
                return Found(newest, f"{_relative(newest)} (partial: epoch {done} of {planned})", partial=True,
                             info={"epochs": done, "planned": planned})

    return None


def find_alpha(config, mode, encoder=None, decoder=None, lm=None):
    """(alpha, label): the tuned alpha if a tuning run used these exact models, else the config's, marked untuned."""
    wanted = {"encoder": encoder, "decoder": decoder if mode == "encoder_decoder" else None, "lm": lm}

    for root in _roots(config):
        directory = root / "rerank" / mode
        summary = read_summary(directory)
        meta_path = directory / "meta.json"

        if not summary or "alpha" not in summary.get("selected", {}) or not meta_path.exists():
            continue

        inputs = json.loads(meta_path.read_text()).get("inputs", {})
        if all(found is None or inputs.get(role, {}).get("sha256") == found.sha256() for role, found in wanted.items()):
            alpha = float(summary["selected"]["alpha"])
            return alpha, f"α = {alpha:.2f} (tuned on validation: {_relative(directory)})"

    alpha = float(config["lm"]["rerank"]["alpha"])
    return alpha, f"α = {alpha:.2f} (untuned: no tuning run matches these models; run `swipe tune-alpha`)"


# ------------------------------------------------------------------------------------------------------- loading
def load_encoder(found, device=DEVICE):
    from ..gesture.encoder import build_encoder

    state = torch.load(found.path, map_location=device)
    encoder = build_encoder(state["model_config"]).to(device=device, dtype=DTYPE)
    encoder.load_state_dict(state["model"])
    encoder.eval().requires_grad_(False)

    found.info.update(epoch=state["epoch"], planned=state["train_config"]["epochs"], model_config=state["model_config"])
    found.label = f"{found.label.split(' (')[0]} (epoch {state['epoch']} of {state['train_config']['epochs']})"
    found.partial = state["epoch"] < state["train_config"]["epochs"]

    return encoder


def load_decoder(found, device=DEVICE):
    """The exported (EMA) decoder and its trained Equation 3 scorer, as cell 30 loads them."""
    from ..gesture.decoder import FixedLayoutDecoder, WordScorer

    state = torch.load(found.path, map_location=device)
    decoder = FixedLayoutDecoder(**state["decoder_config"]).to(device=device, dtype=DTYPE)
    decoder.load_state_dict(state["ema_model"])
    decoder.eval().requires_grad_(False)

    scorer = WordScorer(*state["train_config"]["scorer_init"]).to(device)
    scorer.load_state_dict(state["scorer"])

    found.info.update(epoch=state["epoch"], planned=state["train_config"]["epochs"])
    found.label = f"{found.label.split(' (')[0]} (epoch {state['epoch']} of {state['train_config']['epochs']})"
    found.partial = state["epoch"] < state["train_config"]["epochs"]

    return decoder, scorer


def load_lm(found, config, device=None):
    from ..context import ContextualLM

    with_device = device or config["lm"]["model"]["device"]
    return ContextualLM.from_pretrained(str(found.path), config["lm"]["model"]["max_length"], with_device)


def latest_encoder_dir(config):
    """Where `swipe encode-features` stores the outputs of an encoder checkpoint: one directory per checkpoint hash."""
    from ..runs import runs_root

    base = runs_root(config) / "encoded" if config.get("dry_run") else repo_path(config["paths"]["encoded_dir"])
    return base


def encoded_dir(config, encoder_found):
    return latest_encoder_dir(config) / encoder_found.sha256()[:12]


def exists(path):
    return path is not None and os.path.exists(path)
