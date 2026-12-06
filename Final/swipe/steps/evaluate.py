"""
    Evaluation steps: test (and validation) top-1/3/10 of the swipe decoders, LM perplexity and next-word accuracy,
    and α tuning with candidate export (model.ipynb cells 30, 34, 35 and 37).
"""
import math
import time

import torch

from ..context.scoring import compare, lm_scores, load_candidate_sets, rerank_metrics, save_candidate_sets, sweep_alpha
from .common import bundle, eval_splits_config, load_contexts, load_swipes, open_run, say, subset, topk_row

KS = (1, 3, 10)


# ---------------------------------------------------------------------------------------------- swipe modes
def available_modes(config, encoder_found, use_decoder=True):
    """{mode: (decode, scorer)} for the trained decoders (cell 30), with the decoder's Found if any."""
    from ..data.layout import qwerty
    from ..gesture.decoder import EncoderEmissions
    from ..pipeline import checkpoints as ckpt
    from ..pipeline.modes import decoder_mode, encoder_mode
    from ..utils.device import DEVICE

    spatial = encoder_found.info["model_config"]["KeyboardHead"]["spatial_resolution"]
    emissions = EncoderEmissions(qwerty(), spatial).to(DEVICE)
    modes = {"encoder": encoder_mode(emissions, config["search"]["beam"])}

    decoder_found = ckpt.find_decoder(config) if use_decoder else None
    if decoder_found is not None:
        decoder, scorer = ckpt.load_decoder(decoder_found)
        modes["encoder_decoder"] = decoder_mode(emissions, decoder, scorer)

    return modes, decoder_found, emissions


def encoded_eval_splits(config, encoder, encoder_found, names, b, swipes):
    """Validation / test encoder outputs: from encode-features' files when present, else computed in memory."""
    from ..data.encoded import EncodedSwipes
    from ..pipeline import checkpoints as ckpt
    from ..utils.device import DEVICE
    from .common import encoded_split_paths

    directory = ckpt.encoded_dir(config, encoder_found)
    out = {}

    for name in names:
        path = encoded_split_paths(directory, (name,))[name]
        stored = EncodedSwipes.load(str(path)) if path.exists() else None

        if stored is not None and len(stored) >= len(swipes[name]) and torch.equal(
                stored.word_ids[:len(swipes[name])].cpu(), b.word_ids[name].cpu()):
            out[name] = stored.head(len(swipes[name]))
        else:
            out[name] = EncodedSwipes.encode(encoder, swipes[name].to(DEVICE), b.word_ids[name],
                                             config["encoder"]["train"]["eval_batch_size"])

    return out


def setup_swipe_eval(config, names=("val", "test"), negatives=False):
    """The encoder (and decoder), the evaluation bundle over the full val/test targets, and the encoded splits."""
    from ..pipeline import checkpoints as ckpt

    found = ckpt.find_encoder(config)
    if found is None:
        raise FileNotFoundError("no encoder checkpoint: run `swipe train-encoder` first")
    encoder = ckpt.load_encoder(found)

    full = load_swipes(eval_splits_config(config), ("val", "test"))
    b = bundle(config, full, negatives=negatives)
    swipes = {}
    for name in names:
        n = subset(config, name)
        swipes[name] = full[name].head(n) if n else full[name]
    b.word_ids = {name: b.word_ids[name][:len(swipes[name])] for name in names}

    encoded = encoded_eval_splits(config, encoder, found, names, b, swipes)

    return found, encoder, b, encoded


def greedy_accuracy(emissions, encoded, b, batch_size=512):
    """Lexicon-free best-path decoding of the encoder's emissions: exact-match accuracy (top-1 only)."""
    from ..search.greedy import greedy_decode

    correct = 0
    for features, targets, lengths, _ in encoded.batches(batch_size):
        log_probs = emissions(features)[..., :emissions.num_classes]
        decoded, decoded_lengths = greedy_decode(log_probs)
        correct += ((decoded_lengths == lengths) & (decoded[:, :targets.size(1)] == targets).all(dim=1)).sum().item()

    return correct / max(1, len(encoded))


def beam_topk(decode, scorer, encoded, b, beam_config, ks=KS):
    from ..search.beam import beam_accuracy

    return beam_accuracy(decode, encoded, b.trie, b.lexicon, scorer, dict(beam_config), ks=ks)


def evaluate_step(config, name="main", use_lm=True):
    """
        The current system on validation and test: greedy, encoder-only beam, encoder + decoder beam if a decoder
        is trained, and the LM-fused ranking at the tuned α if a tuning run matches the models.
    """
    from ..pipeline import checkpoints as ckpt

    run = open_run(config, "eval", name, question="Top-1/3/10 of the current checkpoints")

    with run:
        found, encoder, b, encoded = setup_swipe_eval(config)
        run.input("encoder", found.path, epoch=found.info["epoch"])
        modes, decoder_found, emissions = available_modes(config, found)
        if decoder_found is not None:
            run.input("decoder", decoder_found.path, epoch=decoder_found.info["epoch"])

        rows = []
        for split, data in encoded.items():
            acc = greedy_accuracy(emissions, data, b)
            rows.append(topk_row("greedy CTC (no lexicon)", split, {"top-1": acc}, len(data)))
            for mode, (decode, scorer) in modes.items():
                started = time.time()
                acc = beam_topk(decode, scorer, data, b, config["search"]["beam"])
                rows.append(topk_row(f"beam: {mode}", split, acc, len(data), seconds=time.time() - started))

        for row in rows:
            say(f"{row['split']:>5}  {row['method']:<28}" + "".join(
                f"  {k} {row[k]:.2%}" for k in ("top-1", "top-3", "top-10") if k in row))
            run.log({"event": "test" if row["split"] == "test" else "val", **row})

        lm_found = ckpt.find_lm(config) if use_lm else None
        if lm_found is not None:
            for mode in modes:
                alpha, label = ckpt.find_alpha(config, mode, found, decoder_found, lm_found)
                say(f"LM fusion ({mode}): {label}")
            say("for LM-fused accuracy run `swipe tune-alpha` (it reports test at the validation-tuned α)")

        run.summary(rows)

    return run


# ------------------------------------------------------------------------------------------------- LM metrics
def evaluate_lm_step(config, name="lm", models=None):
    """Cell 34: perplexity and next-word accuracy of the pretrained and the fine-tuned LM on held-out sentences."""
    from ..context import ContextualLM
    from ..context.data import load_or_prepare_corpus
    from ..context.evaluate import evaluate_lm
    from ..pipeline import checkpoints as ckpt

    run = open_run(config, "eval", name, question="Perplexity and next-word accuracy of the language models")

    with run:
        lm = config["lm"]
        corpus = load_or_prepare_corpus(lm["data"])
        n = subset(config, "lm_eval")
        sets = {"lm_validation": corpus["validation"], "test": corpus["held_out"]["test"]}
        if n:
            sets = {k: v[:n] for k, v in sets.items()}

        described = {}
        if models is None:
            models = {"pretrained": lm["model"]["model_name"]}
            found = ckpt.find_lm(config)
            if found is not None:
                models["fine-tuned"] = str(found.path)
                described["fine-tuned"] = found.label
                run.input("lm", found.path, partial=found.partial, label=found.label)

        rows = []
        for label, path in models.items():
            say(f"{label}: {described.get(label, path)}")
            model = ContextualLM.from_pretrained(path, lm["model"]["max_length"], lm["model"]["device"])
            results = evaluate_lm(model, sets, lm["eval"])
            del model

            for split, r in results.items():
                rows.append({"method": label, "split": split, "perplexity": r["perplexity"], "loss": r["loss"],
                             **{k: r[k] for k in r if k.startswith("top-")}, "n": r["positions"],
                             "model": described.get(label, path)})
                run.log({"event": "test", **rows[-1]})

        run.summary(rows)

    return run


# --------------------------------------------------------------------------------------------- tune α / rerank
def export_candidates(config, mode, decode, scorer, encoded, b, contexts, top_k, artifacts):
    """Cell 35: each swipe's top-k beam candidates with its context, as context-LM candidate sets (JSONL)."""
    from ..pipeline.candidates import export_candidate_sets, wordlist_spellings

    spellings = wordlist_spellings(b.wordlist, b.lexicon)
    paths = {}

    for split, data in encoded.items():
        started = time.time()
        sets = export_candidate_sets(data, contexts[split], decode, scorer, b.lexicon, b.trie, spellings, top_k,
                                     config["search"]["beam"])
        paths[split] = artifacts / f"candidates_{mode}_{split}.jsonl"
        save_candidate_sets(sets, str(paths[split]))
        say(f"{split:>5}  {mode:<16} {len(sets):,} swipes -> {paths[split]} ({time.time() - started:.0f}s)")

    return paths


def fusion_rows(label, test_sets, test_lm, alpha, ks=KS):
    """Swipe only (α = 1), LM only (α = 0) and combined (tuned α) on test, as summary rows (cell 37's report)."""
    report = compare(test_sets, test_lm, alpha, ks)
    n = report["swipes"]
    rows = [
        topk_row(f"{label}, no LM (α = 1)", "test", report["swipe_only"], n, alpha=1.0),
        topk_row(f"{label}, LM only (α = 0)", "test", report["lm_only"], n, alpha=0.0),
        topk_row(f"{label} + LM (α = {alpha:.2f})", "test", report["combined"], n, alpha=alpha,
                 fixed=report["fixed"], broken=report["broken"], oracle=report["oracle"]),
    ]
    return rows, report


def tune_alpha_step(config, lm_path=None, lm_label=None, modes=None, top_ks=None, run=None):
    """
        Cells 35 and 37 for each trained swipe decoder: export validation and test candidates, score them with the
        LM, pick α by validation top-1, report test at that α. Without `run`, each mode gets its own run
        rerank/<mode> (where the pipeline looks for its α); with one (an experiment), every mode writes into it.
        top_ks (a sweep) reuses the largest export: a candidate's LM score does not depend on the other
        candidates, so each k is a prefix of the same candidate sets.
    """
    from pathlib import Path

    from ..context import ContextualLM
    from ..pipeline import checkpoints as ckpt

    rerank = config["lm"]["rerank"]
    top_ks = sorted(top_ks or [rerank["top_k"]])

    found, encoder, b, encoded = setup_swipe_eval(config)
    all_modes, decoder_found, _ = available_modes(config, found)
    modes = {m: all_modes[m] for m in (modes or all_modes) if m in all_modes}

    n = subset(config, "rerank")  # LM scoring is the slow part: run.subset.rerank caps the swipes per split
    if n:
        encoded = {split: data.head(min(n, len(data))) for split, data in encoded.items()}
        b.word_ids = {split: ids[:len(encoded[split])] for split, ids in b.word_ids.items()}

    if lm_path is None:
        lm_found = ckpt.find_lm(config)
        if lm_found is None:
            raise FileNotFoundError("no language model: run `swipe train-lm` first")
    else:
        lm_found = ckpt.Found(Path(lm_path), lm_label or str(lm_path))
    lm_label = lm_label or lm_found.label
    lm_sha = lm_found.sha256() if lm_found.path.exists() else None
    say(f"LM: {lm_label}")
    lm = ContextualLM.from_pretrained(str(lm_found.path), config["lm"]["model"]["max_length"],
                                      config["lm"]["model"]["device"])

    contexts = {}
    for split, data in encoded.items():
        contexts[split], words = load_contexts(config, split, len(data))
        assert [b.lexicon.normalize(w) for w in words] == [b.lexicon.words[i] for i in b.word_ids[split].tolist()]

    shared = run
    runs, all_rows, selected_all = {}, [], {}

    for mode, (decode, scorer) in modes.items():
        run = shared or open_run(config, "rerank", mode, question=f"Tune α on validation, report test ({mode})")
        prefix = f"{mode}/" if shared else ""

        try:
            run.input(f"{prefix}encoder", found.path, epoch=found.info["epoch"])
            if mode == "encoder_decoder":
                run.input(f"{prefix}decoder", decoder_found.path, epoch=decoder_found.info["epoch"])
            run.input(f"{prefix}lm", None, label=lm_label, sha256=lm_sha, source=str(lm_found.path))

            paths = export_candidates(config, mode, decode, scorer, encoded, b, contexts, top_ks[-1], run.artifacts)
            sets = {split: load_candidate_sets(str(p)) for split, p in paths.items()}

            started = time.time()
            scores = {split: lm_scores(lm, s, rerank) for split, s in sets.items()}
            say(f"LM scored {sum(len(s) for s in sets.values()):,} candidate sets in {time.time() - started:.0f}s")

            rows, selected = [], {}
            for k in top_ks:
                cut = {split: [dict(c, candidates=c["candidates"][:k], swipe_scores=c["swipe_scores"][:k],
                                    spellings=(c.get("spellings") or [])[:k]) for c in s] for split, s in sets.items()}
                cut_lm = {split: [t[:k] for t in scores[split]] for split in scores}

                sweep = sweep_alpha(cut["val"], cut_lm["val"], rerank["alpha_grid"])
                alpha = max(sweep, key=lambda a: (sweep[a], a))  # ties go to the larger α, as tune_alpha
                for a, top1 in sweep.items():
                    run.log({"event": "sweep", "param": "alpha", "value": a, "split": "val", "top-1": top1,
                             "top_k": k, "mode": mode, "lm": lm_label})

                label = f"{mode} (top-{k} to the LM)" if len(top_ks) > 1 else mode
                k_rows, report = fusion_rows(label, cut["test"], cut_lm["test"], alpha)
                for row in k_rows:
                    row.update(top_k=k, mode=mode, lm=lm_label)
                rows += k_rows
                selected[str(k)] = alpha
                run.log({"event": "sweep", "param": "top_k", "value": k, "split": "test", "alpha": alpha, "mode": mode,
                         **{key: v for key, v in report["combined"].items() if key.startswith("top-")}})

                say(f"{mode} top-{k}: α = {alpha:.2f} (val top-1 {sweep[alpha]:.2%}; swipe only {sweep[1.0]:.2%})")
                for row in k_rows:
                    say(f"    {row['method']:<44}" + "".join(
                        f"  {kk} {row[kk]:.2%}" for kk in ("top-1", "top-3", "top-10") if kk in row))

            alpha = selected.get(str(rerank["top_k"]), selected[str(top_ks[-1])])
            selected_all[mode] = {"alpha": alpha, "by_top_k": selected}
            all_rows += rows

            if not shared:
                run.write_json("artifacts/alpha.json", {"alpha": alpha, "by_top_k": selected, "mode": mode, "lm": lm_label})
                run.summary(rows, selected={"alpha": alpha, "by_top_k": selected}, lm=lm_label)
                run.finish()
            runs[mode] = run
        except BaseException as error:
            if not shared:
                run.finish(error)
            raise

    return runs, all_rows, selected_all
