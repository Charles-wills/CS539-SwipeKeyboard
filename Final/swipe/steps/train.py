"""
    The training steps of the CLI: prepare data, train the encoder, encode features, train the decoder, train the LM.
    Each one is model.ipynb's orchestration cell (18, 27-29, 33) with the run written to runs/<kind>/<name>/.
"""
import json
import os
import time

import torch

from ..config import repo_path
from ..runs import file_sha256
from .common import (SPLITS, bundle, cache_path, encoded_split_paths, load_swipes, open_run, read_encoded_meta, say,
                     seed_metrics, subset, write_encoded_meta)


# ----------------------------------------------------------------------------------------------- prepare data
def prepare_data(config, name="prepare"):
    """
        Filters and resamples the splits (cell 18's preprocess), records each kept swipe's dataset row (cell 35's
        kept_rows), prepares the LM sentences (cell 33) and builds the lexicon. Everything already cached is
        reused; a dry run preprocesses the first rows of each split into the run directory instead of cache/.
    """
    from ..context.data import load_or_prepare_corpus
    from ..data.dataset import load_splits
    from ..data.swipes import kept_rows, preprocess

    run = open_run(config, "data", name, question="Preprocess the splits, the LM corpus and the lexicon")

    with run:
        if config.get("dry_run"):
            hf = load_splits(config)
            rows = {n: subset(config, n) for n in SPLITS}
            say(f"dry run: preprocessing the first {rows} rows of each split into {run.artifacts}")

            for name_, split in hf.items():
                part = split.select(range(min(rows[name_], len(split))))
                data = preprocess(part, cache=str(run.artifacts / f"swipe1_{name_}.pt"))
                kept = kept_rows(part, cache=str(run.artifacts / f"swipe1_{name_}_rows.pt"))
                assert len(kept) == len(data)
                run.log({"event": "data", "split": name_, "rows": len(part), "kept": len(data)})
        else:
            missing = [n for n in SPLITS if not cache_path(config, n).exists()]
            hf = load_splits(config) if missing or not all(
                cache_path(config, n, "_rows").exists() for n in ("val", "test")) else None
            swipes = load_swipes(config, hf_splits=hf)

            for name_ in ("val", "test"):
                rows_path = cache_path(config, name_, "_rows")
                if not rows_path.exists():
                    kept_rows(hf[name_], cache=str(rows_path))
                say(f"{name_}: {len(swipes[name_]):,} swipes ({cache_path(config, name_)})")

            for name_, data in swipes.items():
                run.log({"event": "data", "split": name_, "kept": len(data)})

        corpus = load_or_prepare_corpus(config["lm"]["data"])
        say(f"LM corpus: {len(corpus['train']):,} train / {len(corpus['validation']):,} validation sentences")
        run.log({"event": "data", "split": "lm", "train": len(corpus["train"]), "validation": len(corpus["validation"])})

        swipes = load_swipes(config, ("val", "test"))
        b = bundle(config, swipes)
        run.summary([], lexicon_words=len(b.lexicon.words), trie_words=b.trie.words)

    return run


# ---------------------------------------------------------------------------------------------- train encoder
def _legacy_encoder(config, model_config, train_config):
    """checkpoints/encoder_last.pt, if it is the same model and schedule (so this run can continue it)."""
    path = repo_path(config["paths"]["checkpoint_dir"]) / "encoder_last.pt"

    if not path.exists():
        return None, None

    state = torch.load(path, map_location="cpu")
    same = state["model_config"] == model_config and all(
        state["train_config"][k] == train_config[k] for k in ("epochs", "batch_size", "lr", "final_lr", "warmup_fraction"))

    if not same:
        say(f"{path} has a different model or schedule: starting from scratch")
        return None, None

    return path, state


def encoder_model_config(config):
    """The model config to build: the notebook's CONFIG, or with config["encoder"]["features"] = "raw" the ablation."""
    from ..gesture.features import RawFeatures

    model_config = config["encoder"]["model"]
    if config["encoder"]["features"] == "raw":
        model_config = {**model_config, "features": "raw",
                        "TCN": {**model_config["TCN"], "feature_channels": RawFeatures.OUT_CHANNELS}}
    elif config["encoder"]["features"] != "sg":
        raise ValueError(f"encoder.features must be sg or raw, got {config['encoder']['features']!r}")

    return model_config


def train_encoder_step(config, kind="encoder", name="main", question="Train the gesture encoder"):
    """Cell 18: seed, build the encoder, train with co-augmentation, checkpoint every epoch into the run."""
    from ..data.augment import CoAugment
    from ..data.layout import qwerty
    from ..gesture.encoder import build_encoder
    from ..gesture.training import train_encoder
    from ..utils.device import DEVICE, DTYPE, describe, seed_everything

    say(describe())
    run = open_run(config, kind, name, question)

    with run:
        swipes = load_swipes(config, ("train", "val"))
        train_data, val_data = swipes["train"].to(DEVICE), swipes["val"].to(DEVICE)

        model_config = encoder_model_config(config)
        train_config = dict(config["encoder"]["train"], checkpoint_dir=str(run.checkpoints))
        augment_config = dict(config["encoder"]["augment"])
        augment = CoAugment(**augment_config) if augment_config.pop("enabled") else None

        resume_from = None
        own = run.checkpoints / "encoder_last.pt"
        if kind == "encoder" and name == "main" and train_config["resume"] and not own.exists():
            legacy, state = _legacy_encoder(config, model_config, train_config)
            if legacy is not None:
                resume_from = str(legacy)
                run.input("resume_from", legacy, epoch=state["epoch"])
                seed_metrics(run, state["history"], len(train_data) // train_config["batch_size"], legacy)

        seed_everything(config["run"]["seed"])
        model = build_encoder(model_config).to(device=DEVICE, dtype=DTYPE)
        say(f"{sum(p.numel() for p in model.parameters()):,} parameters, augmentation {'on' if augment else 'off'}")

        started = time.time()
        history = train_encoder(model, train_data, val_data, qwerty(), train_config, augment=augment, log=run.log,
                                resume_from=resume_from)

        best = min(history, key=lambda h: h["loss"])
        best_path = run.checkpoints / "encoder_best.pt"
        if not best_path.exists() and resume_from:
            best_path = repo_path(config["paths"]["checkpoint_dir"]) / "encoder_best.pt"
        run.output("checkpoint", best_path)
        run.summary([{"method": "encoder (greedy, no lexicon)", "split": "val", "top-1": best["greedy_acc"],
                      "ctc": best["ctc"], "epoch": best["epoch"], "n": len(val_data)}],
                    selected={"best_epoch": best["epoch"]}, seconds=time.time() - started,
                    epochs=len(history), train_swipes=len(train_data))

    return run


# -------------------------------------------------------------------------------------------- encode features
def encode_features_step(config, encoder_found=None, names=SPLITS):
    """
        Cell 27's EncodedSwipes.encode for every split, saved once per encoder checkpoint (hash) under encoded_dir,
        with each swipe's lexicon id from the shared bundle. Splits already encoded with the same bundle are kept.
    """
    from ..data.encoded import EncodedSwipes
    from ..pipeline import checkpoints as ckpt
    from ..utils.device import DEVICE

    found = encoder_found or ckpt.find_encoder(config)
    if found is None:
        raise FileNotFoundError("no encoder checkpoint: run `swipe train-encoder` first")

    run = open_run(config, "data", "encode", question="Encode every split with the frozen encoder")

    with run:
        encoder = ckpt.load_encoder(found)
        run.input("encoder", found.path, epoch=found.info["epoch"])
        directory = ckpt.encoded_dir(config, found)
        say(f"encoder {found.label} -> {directory}")

        swipes = load_swipes(config, SPLITS)
        b = bundle(config, swipes, negatives=True)
        sizes = {n: len(swipes[n]) for n in SPLITS}
        meta = read_encoded_meta(directory) or {}
        same = meta.get("sizes") == sizes and meta.get("lexicon_words") == len(b.lexicon.words)
        batch_size = config["encoder"]["train"]["eval_batch_size"]

        for name_, path in encoded_split_paths(directory, names).items():
            if same and path.exists():
                say(f"{name_}: already encoded ({path})")
                continue

            started = time.time()
            encoded = EncodedSwipes.encode(encoder, swipes[name_].to(DEVICE), b.word_ids[name_], batch_size)
            encoded.save(str(path))
            seconds = time.time() - started
            size = os.path.getsize(path)
            say(f"{name_}: {len(encoded):,} swipes in {seconds:.0f}s -> {path} ({size / 1e9:.2f} GB)")
            run.log({"event": "encode", "split": name_, "swipes": len(encoded), "seconds": seconds, "bytes": size})
            del encoded

        write_encoded_meta(directory, {"encoder": str(found.path), "encoder_sha256": found.sha256(), "sizes": sizes,
                                       "lexicon_words": len(b.lexicon.words), "storage_dtype": "float16"})
        run.output("encoded", directory)
        run.summary([], directory=str(directory))

    return directory


def load_encoded(config, names, encoder_found, swipes, b):
    """The stored encoder outputs of `names`, encoding them first if needed, checked against the bundle's ids."""
    from ..data.encoded import EncodedSwipes
    from ..pipeline import checkpoints as ckpt

    directory = ckpt.encoded_dir(config, encoder_found)
    paths = encoded_split_paths(directory, names)
    meta = read_encoded_meta(directory) or {}

    if not all(p.exists() for p in paths.values()) or meta.get("sizes", {}).get(names[0]) != len(swipes[names[0]]):
        say(f"encoded features missing for {encoder_found.label}: encoding now")
        encode_features_step(config, encoder_found)

    out = {}
    for name_, path in paths.items():
        out[name_] = EncodedSwipes.load(str(path))
        if not torch.equal(out[name_].word_ids.cpu(), b.word_ids[name_].cpu()):
            raise RuntimeError(f"{path} was encoded with a different lexicon: delete it and run `swipe encode-features`")

    return out


# ---------------------------------------------------------------------------------------------- train decoder
def train_decoder_step(config, kind="decoder", name="main", question="Train the decoder on the frozen encoder"):
    """Cells 27-29: the frozen encoder's outputs, the lexicon and hard negatives, then train_decoder."""
    from ..data.layout import qwerty
    from ..gesture.decoder import EncoderEmissions, FixedLayoutDecoder, WordScorer
    from ..gesture.training import train_decoder
    from ..pipeline import checkpoints as ckpt
    from ..utils.device import DEVICE, DTYPE, describe, seed_everything

    say(describe())
    found = ckpt.find_encoder(config)
    if found is None:
        raise FileNotFoundError("no encoder checkpoint: run `swipe train-encoder` first")

    run = open_run(config, kind, name, question)

    with run:
        encoder = ckpt.load_encoder(found)
        run.input("encoder", found.path, epoch=found.info["epoch"])
        say(f"frozen encoder {found.label}")

        swipes = load_swipes(config, SPLITS)
        b = bundle(config, swipes, negatives=True)
        encoded = load_encoded(config, ("train", "val"), found, swipes, b)
        del swipes

        pooled = (b.negatives.row[encoded["train"].word_ids] > 0).float().mean().item()
        say(f"{pooled:.1%} of train swipes have a hard-negative pool")

        decoder_config = dict(config["decoder"]["train"], checkpoint_dir=str(run.checkpoints))
        spatial = encoder.config["KeyboardHead"]["spatial_resolution"]
        del encoder

        seed_everything(config["run"]["seed"])
        emissions = EncoderEmissions(qwerty(), spatial).to(DEVICE)
        decoder = FixedLayoutDecoder(emissions.out_features, emissions.num_classes,
                                     **config["decoder"]["model"]).to(device=DEVICE, dtype=DTYPE)
        scorer = WordScorer(*decoder_config["scorer_init"]).to(DEVICE)
        say(f"{sum(p.numel() for p in decoder.parameters()):,} decoder parameters, input width {emissions.out_features}")

        started = time.time()
        history = train_decoder(decoder, scorer, emissions, encoded["train"], encoded["val"], b.negatives, b.lexicon,
                                decoder_config, log=run.log)

        trained = [h for h in history if h["epoch"] > 0]
        best = max(trained, key=lambda h: h["rerank_acc"]) if trained else history[-1]
        run.output("checkpoint", run.checkpoints / "decoder_best.pt")
        run.summary([{"method": "encoder + decoder (val rerank among pool)", "split": "val",
                      "rerank_acc": best["rerank_acc"], "greedy_acc": best["greedy_acc"], "ctc": best["ctc"],
                      "epoch": best["epoch"], "n": len(encoded["val"])}],
                    selected={"best_epoch": best["epoch"]}, seconds=time.time() - started)

    return run


# --------------------------------------------------------------------------------------------------- train LM
class MetricsCallback:
    """A transformers TrainerCallback writing the Trainer's logs to the run's metrics.jsonl."""
    def __new__(cls, run):
        from transformers import TrainerCallback

        class _Callback(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                if not logs:
                    return
                event = "val" if any(k.startswith("eval_") for k in logs) else "train"
                record = {"event": event, "epoch": state.epoch, "step": state.global_step,
                          "global_step": state.global_step}
                for key, value in logs.items():
                    if isinstance(value, (int, float)):
                        record[key.removeprefix("eval_")] = value
                if event == "val" and "loss" in record:
                    import math

                    record["perplexity"] = math.exp(record["loss"])
                run.log(record)

        return _Callback()


def _legacy_lm_checkpoint(config, train_config):
    from ..pipeline.checkpoints import _newest_checkpoint

    newest = _newest_checkpoint(repo_path(config["lm"]["train"]["output_dir"]))
    if newest is None or not (newest / "trainer_state.json").exists():
        return None, None

    state = json.loads((newest / "trainer_state.json").read_text())
    if state.get("num_train_epochs") != train_config["epochs"] or state.get("train_batch_size") != train_config["batch_size"]:
        say(f"{newest} was trained with another schedule: starting from scratch")
        return None, None

    return newest, state


def train_lm_step(config, kind="lm", name="main", question="Fine-tune DistilGPT2 with LoRA on Swipe-1 sentences"):
    """Cell 33: the sentence corpus, then fine_tune, checkpointing every epoch into the run."""
    from ..context.data import load_or_prepare_corpus
    from ..context.train import fine_tune

    run = open_run(config, kind, name, question)

    with run:
        lm = config["lm"]
        corpus = load_or_prepare_corpus(lm["data"])
        n_train, n_val = subset(config, "lm_train"), subset(config, "lm_val")
        if n_train or n_val:
            corpus = dict(corpus, train=corpus["train"][:n_train or None], validation=corpus["validation"][:n_val or None])

        train_config = dict(lm["train"], output_dir=str(run.checkpoints))
        resume_from = None
        if kind == "lm" and name == "main" and train_config["resume"] and not any(run.checkpoints.glob("checkpoint-*")):
            legacy, state = _legacy_lm_checkpoint(config, train_config)
            if legacy is not None:
                resume_from = str(legacy)
                run.input("resume_from", legacy / "adapter_model.safetensors", epoch=state["epoch"])
                steps = state["global_step"] / max(state["epoch"], 1e-9)
                for entry in state["log_history"]:
                    record = {"event": "val" if "eval_loss" in entry else "train", "seeded_from": str(legacy),
                              "global_step": entry.get("step"), "step": entry.get("step"), "epoch": entry.get("epoch")}
                    record.update({k.removeprefix("eval_"): v for k, v in entry.items()
                                   if isinstance(v, (int, float)) and k not in ("step", "epoch")})
                    if record["event"] == "val":
                        import math

                        record["perplexity"] = math.exp(record["loss"])
                    run.log(record)
                say(f"continuing {legacy} (epoch {state['epoch']:.0f} of {state['num_train_epochs']}, "
                    f"{steps:.0f} steps per epoch)")

        started = time.time()
        _, _, history = fine_tune(corpus, lm["model"], lm["lora"], train_config, resume_from=resume_from,
                                  callbacks=[MetricsCallback(run)])

        final = run.checkpoints / "final"
        run.output("checkpoint", final)
        best = min(history, key=lambda h: h["val_loss"]) if history else {}
        run.summary([{"method": "fine-tuned DistilGPT2", "split": "lm_validation", "perplexity": h["val_perplexity"],
                      "loss": h["val_loss"], "epoch": h["epoch"], "n": len(corpus["validation"])} for h in history],
                    selected={"best_epoch": best.get("epoch")}, seconds=time.time() - started)

    return run
