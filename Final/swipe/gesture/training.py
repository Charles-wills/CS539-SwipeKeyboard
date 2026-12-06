"""
    Training and validation loops (model.ipynb, cells 15 and 24): the encoder (paper Sec. 2.1, Table 10) and the
    decoder on frozen encoder outputs (Sec. 2.3). The loops are the notebook's, plus an optional log callback at
    each print and, for the encoder, a checkpoint to resume from outside checkpoint_dir.
"""
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..search.greedy import greedy_decode
from ..utils.device import AMP_ENABLED, DEVICE, DTYPE, SEED, autocast
from .losses import SwipeLoss, consistency_loss, ctc_nll, lambda_loss, rank_scores
from .optim import Lion, warmup_cosine


@torch.no_grad()
def evaluate(model, data, layout, criterion, batch_size):
    """Unaugmented CTC, emission penalty and greedy (lexicon-free) word accuracy."""
    model.eval()
    keys, mask = layout.tensors(DEVICE)
    totals = torch.zeros(3, dtype=DTYPE, device=DEVICE)  # ctc, emit, correct

    for x, targets, lengths in data.batches(batch_size):
        with autocast():
            log_probs = model(x, keys, mask)

        ctc, emit = criterion.terms(log_probs, targets, lengths)
        decoded, decoded_lengths = greedy_decode(log_probs)
        correct = (decoded_lengths == lengths) & (decoded[:, :targets.size(1)] == targets).all(dim=1)

        totals += torch.stack([ctc * len(x), emit * len(x), correct.sum().to(DTYPE)])

    ctc, emit, accuracy = (totals / len(data)).tolist()

    return {"ctc": ctc, "emit": emit, "loss": ctc + criterion.alpha * emit, "greedy_acc": accuracy}


def save_checkpoint(path, **state):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def train_encoder(model, train_data, val_data, layout, config, augment=None, log=None, resume_from=None):
    """
        Paper Sec. 2.1 and Table 10: AdamW, linear warmup then cosine decay, gradient clipping,
        CTC + α·L_emit, co-augmentation per batch. Checkpoints every epoch and resumes from the last one.
        log(record), if given, receives every printed metric as a dict (the run's metrics.jsonl); resume_from
        names a checkpoint to continue from while checkpoint_dir has none of its own yet.
    """
    keys, mask = layout.tensors(DEVICE)
    criterion = SwipeLoss(alpha=config["emit_alpha"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        betas=config["betas"],
        weight_decay=config["weight_decay"],
    )

    steps_per_epoch = len(train_data) // config["batch_size"]
    total_steps = steps_per_epoch * config["epochs"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(
        total_steps,
        warmup_steps=max(1, round(config["warmup_fraction"] * total_steps)),
        final_ratio=config["final_lr"] / config["lr"],
    ))
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=AMP_ENABLED)

    last_path = os.path.join(config["checkpoint_dir"], "encoder_last.pt")
    best_path = os.path.join(config["checkpoint_dir"], "encoder_best.pt")
    start_epoch, best_loss, history = 0, math.inf, []

    source = last_path if os.path.exists(last_path) else resume_from

    if config["resume"] and source and os.path.exists(source):
        state = torch.load(source, map_location=DEVICE)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best_loss, history = state["epoch"], state["best_loss"], state["history"]
        print(f"resumed from {source} after epoch {start_epoch}")

    print(f"{len(train_data):,} train swipes, {steps_per_epoch:,} steps/epoch, {total_steps:,} steps total")

    for epoch in range(start_epoch, config["epochs"]):
        model.train()
        started = time.time()
        running = torch.zeros(2, dtype=DTYPE, device=DEVICE)

        batches = train_data.batches(config["batch_size"], shuffle=True, drop_last=True, seed=SEED + epoch)

        for step, (x, targets, lengths) in enumerate(batches):
            if augment is not None:
                b = x.size(0)
                batch_mask = mask.expand(b, -1)
                x, batch_keys, targets, lengths = augment(x, keys.expand(b, -1, -1), batch_mask, targets, lengths)
            else:
                batch_keys, batch_mask = keys, mask

            with autocast():
                log_probs = model(x, batch_keys, batch_mask)

            ctc, emit = criterion.terms(log_probs, targets, lengths)
            loss = ctc + criterion.alpha * emit

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running += torch.stack([ctc.detach(), emit.detach()])

            if (step + 1) % config["log_every"] == 0:
                ctc_mean, emit_mean = (running / config["log_every"]).tolist()
                running.zero_()
                rate = (step + 1) * config["batch_size"] / (time.time() - started)
                print(
                    f"  epoch {epoch + 1} step {step + 1}/{steps_per_epoch}"
                    f"  ctc {ctc_mean:.4f}  emit {emit_mean:.3f}"
                    f"  lr {scheduler.get_last_lr()[0]:.2e}  {rate:,.0f} swipes/s"
                )

                if log is not None:
                    log({"event": "train", "epoch": epoch + 1, "step": step + 1,
                         "global_step": epoch * steps_per_epoch + step + 1, "ctc": ctc_mean, "emit": emit_mean,
                         "lr": scheduler.get_last_lr()[0], "swipes_per_s": rate})

        metrics = evaluate(model, val_data, layout, criterion, config["eval_batch_size"])
        metrics.update(epoch=epoch + 1, lr=scheduler.get_last_lr()[0], seconds=time.time() - started)
        history.append(metrics)

        if log is not None:
            log({"event": "val", "global_step": (epoch + 1) * steps_per_epoch, **metrics})

        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch + 1,
            "best_loss": min(best_loss, metrics["loss"]),
            "history": history,
            "model_config": model.config,
            "train_config": config,
        }
        save_checkpoint(last_path, **state)

        if metrics["loss"] < best_loss:
            best_loss = metrics["loss"]
            save_checkpoint(best_path, **state)

        print(
            f"epoch {epoch + 1}/{config['epochs']}  val ctc {metrics['ctc']:.4f}"
            f"  emit {metrics['emit']:.3f}  greedy acc {metrics['greedy_acc']:.2%}"
            f"  ({metrics['seconds']:.0f}s)"
        )

    return history


@torch.no_grad()
def evaluate_decoder(decoder, scorer, emissions, data, negatives, lexicon, batch_size):
    """
        Clean inputs, no noise. CTC as nn.CTCLoss's mean (per target character: the units of the rank gate),
        greedy (lexicon-free) accuracy, and rerank accuracy: the share of swipes whose target word outscores
        every negative in its pool under Equation 3, over the swipes that have a pool.
    """
    decoder.eval()
    totals = torch.zeros(4, dtype=DTYPE, device=DEVICE)  # ctc, greedy correct, rerank wins, swipes with a pool

    for features, targets, lengths, word_ids in data.batches(batch_size):
        log_probs = F.log_softmax(decoder(emissions(features)), dim=-1)
        nll = ctc_nll(log_probs, targets, lengths)

        decoded, decoded_lengths = greedy_decode(log_probs)
        correct = (decoded_lengths == lengths) & (decoded[:, :targets.size(1)] == targets).all(dim=1)

        negative_ids, valid = negatives.all(word_ids)
        scores = rank_scores(log_probs, word_ids, nll, negative_ids, lexicon, scorer)
        pooled = valid.any(dim=-1)
        wins = ((scores[:, :1] > scores[:, 1:]) | ~valid).all(dim=-1) & pooled

        totals += torch.stack([t.sum().to(DTYPE) for t in (nll / lengths, correct, wins, pooled)])

    ctc, correct, wins, pooled = totals.tolist()

    return {"ctc": ctc / len(data), "greedy_acc": correct / len(data), "rerank_acc": wins / max(pooled, 1)}


def train_decoder(decoder, scorer, emissions, train_data, val_data, negatives, lexicon, config, log=None):
    """
        Paper Sec. 2.3 and Table 10, on frozen encoder outputs: L = 0.3·CTC + 5.0·rank + 0.1·CR.
        Both noised views of every swipe share the batch (CR-CTC), and the ranking term stays off until val CTC
        drops below the gate. Lion with linear warmup then a constant rate for the decoder; SGD with cosine
        decay for the scoring parameters; an EMA copy of the decoder for validation and export.
        Checkpoints every epoch and resumes from the last one; the best is picked by val rerank accuracy.
        log(record), if given, receives every printed metric as a dict (the run's metrics.jsonl).
    """
    decoder_optimizer = Lion(
        decoder.parameters(),
        lr=config["lr"],
        betas=config["betas"],
        weight_decay=config["weight_decay"],
    )
    scorer_optimizer = torch.optim.SGD(
        [p for p in scorer.parameters() if p.requires_grad],
        lr=config["scorer_lr"],
        momentum=config["scorer_momentum"],
    )
    # one gradient norm over the decoder and its scoring head: on the 0-255 frequency scale the ranking
    # gradient of λ_f is large enough to throw it far off within a step if left unclipped
    clipped = [*decoder.parameters(), *scorer_optimizer.param_groups[0]["params"]]

    steps_per_epoch = len(train_data) // config["batch_size"]
    total_steps = steps_per_epoch * config["epochs"]
    warmup_steps = max(1, config["warmup_epochs"] * steps_per_epoch)

    decoder_scheduler = torch.optim.lr_scheduler.LambdaLR(
        decoder_optimizer, lambda step: min(1.0, (step + 1) / warmup_steps)
    )
    scorer_scheduler = torch.optim.lr_scheduler.LambdaLR(scorer_optimizer, warmup_cosine(
        total_steps,
        warmup_steps=0,
        final_ratio=config["scorer_final_lr"] / config["scorer_lr"],
    ))
    ema = torch.optim.swa_utils.AveragedModel(
        decoder, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(config["ema_decay"])
    )

    last_path = os.path.join(config["checkpoint_dir"], "decoder_last.pt")
    best_path = os.path.join(config["checkpoint_dir"], "decoder_best.pt")
    start_epoch, best_acc, rank_on, history = 0, -math.inf, False, []

    def validate():
        return evaluate_decoder(ema.module, scorer, emissions, val_data, negatives, lexicon, config["eval_batch_size"])

    if config["resume"] and os.path.exists(last_path):
        state = torch.load(last_path, map_location=DEVICE)
        decoder.load_state_dict(state["decoder"])
        ema.load_state_dict(state["ema"])
        scorer.load_state_dict(state["scorer"])
        decoder_optimizer.load_state_dict(state["decoder_optimizer"])
        scorer_optimizer.load_state_dict(state["scorer_optimizer"])
        decoder_scheduler.load_state_dict(state["decoder_scheduler"])
        scorer_scheduler.load_state_dict(state["scorer_scheduler"])
        start_epoch, best_acc = state["epoch"], state["best_acc"]
        rank_on, history = state["rank_on"], state["history"]
        print(f"resumed from {last_path} after epoch {start_epoch}")

    def open_gate(metrics, epoch):
        if not rank_on and metrics["ctc"] < config["rank_gate"]:
            print(f"val ctc {metrics['ctc']:.4f} < {config['rank_gate']}: ranking loss on from epoch {epoch + 1}")
            return True
        return rank_on

    if start_epoch == 0:
        # the zero-initialized head makes this the encoder-only baseline
        metrics = validate()
        history.append({**metrics, "epoch": 0})
        if log is not None:
            log({"event": "val", "global_step": 0, **metrics, "epoch": 0, "rank_on": rank_on})
        rank_on = open_gate(metrics, 0)
        print(f"epoch 0 (identity)  val ctc {metrics['ctc']:.4f}  greedy acc {metrics['greedy_acc']:.2%}"
              f"  rerank acc {metrics['rerank_acc']:.2%}")

    views = 2 if config["cr_weight"] > 0 else 1
    print(f"{len(train_data):,} train swipes, {steps_per_epoch:,} steps/epoch, {total_steps:,} steps total")

    for epoch in range(start_epoch, config["epochs"]):
        decoder.train()
        started = time.time()
        running = torch.zeros(3, dtype=DTYPE, device=DEVICE)

        batches = train_data.batches(config["batch_size"], shuffle=True, drop_last=True, seed=SEED + epoch)

        for step, (features, targets, lengths, word_ids) in enumerate(batches):
            x = emissions(features)

            if views == 2:
                # CR-CTC: two views x + ε, ε ~ N(0, σ²I), stacked along the batch (paper, Eq. 4);
                # the noise reaches the residual skip too, since log p_t is part of x_t
                x = x.repeat(2, 1, 1)
                x = x + config["cr_sigma"] * torch.randn_like(x)
                targets, lengths, word_ids = targets.repeat(2, 1), lengths.repeat(2), word_ids.repeat(2)

            log_probs = F.log_softmax(decoder(x), dim=-1)
            nll = ctc_nll(log_probs, targets, lengths)

            ctc = (nll / lengths).mean()
            cr = consistency_loss(*log_probs.chunk(2)) if views == 2 else ctc.new_zeros(())
            rank = ctc.new_zeros(())

            if rank_on:
                negative_ids, valid = negatives.sample(word_ids, config["negatives_per_word"])
                scores = rank_scores(log_probs, word_ids, nll, negative_ids, lexicon, scorer)
                rank = lambda_loss(scores, F.pad(valid, (1, 0), value=True), config["lambda_mu"], config["lambda_sigma"])

            loss = config["ctc_weight"] * ctc + config["rank_weight"] * rank + config["cr_weight"] * cr

            decoder_optimizer.zero_grad(set_to_none=True)
            scorer_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(clipped, config["grad_clip"])
            decoder_optimizer.step()
            scorer_optimizer.step()
            scorer.clamp_()
            decoder_scheduler.step()
            scorer_scheduler.step()
            ema.update_parameters(decoder)

            running += torch.stack([ctc.detach(), cr.detach(), rank.detach()])

            if (step + 1) % config["log_every"] == 0:
                ctc_mean, cr_mean, rank_mean = (running / config["log_every"]).tolist()
                running.zero_()
                rate = (step + 1) * config["batch_size"] / (time.time() - started)
                print(
                    f"  epoch {epoch + 1} step {step + 1}/{steps_per_epoch}"
                    f"  ctc {ctc_mean:.4f}  cr {cr_mean:.4f}  rank {rank_mean:.4f}"
                    f"  λ_f {scorer.freq_weight.item():.4f}  β {scorer.length_weight.item():.3f}"
                    f"  lr {decoder_scheduler.get_last_lr()[0]:.2e}  {rate:,.0f} swipes/s"
                )

                if log is not None:
                    log({"event": "train", "epoch": epoch + 1, "step": step + 1,
                         "global_step": epoch * steps_per_epoch + step + 1, "ctc": ctc_mean, "cr": cr_mean,
                         "rank": rank_mean, "freq_weight": scorer.freq_weight.item(),
                         "length_weight": scorer.length_weight.item(),
                         "lr": decoder_scheduler.get_last_lr()[0], "swipes_per_s": rate})

        metrics = validate()
        metrics.update(epoch=epoch + 1, rank_on=rank_on, seconds=time.time() - started)
        history.append(metrics)

        if log is not None:
            log({"event": "val", "global_step": (epoch + 1) * steps_per_epoch, **metrics,
                 "freq_weight": scorer.freq_weight.item(), "length_weight": scorer.length_weight.item()})
        rank_on = open_gate(metrics, epoch + 1)

        state = {
            "decoder": decoder.state_dict(),
            "ema": ema.state_dict(),
            "ema_model": ema.module.state_dict(),  # the exported decoder (paper, Sec. 2.3)
            "scorer": scorer.state_dict(),
            "decoder_optimizer": decoder_optimizer.state_dict(),
            "scorer_optimizer": scorer_optimizer.state_dict(),
            "decoder_scheduler": decoder_scheduler.state_dict(),
            "scorer_scheduler": scorer_scheduler.state_dict(),
            "epoch": epoch + 1,
            "best_acc": max(best_acc, metrics["rerank_acc"]),
            "rank_on": rank_on,
            "history": history,
            "decoder_config": decoder.config,
            "train_config": config,
        }
        save_checkpoint(last_path, **state)

        if metrics["rerank_acc"] > best_acc:
            best_acc = metrics["rerank_acc"]
            save_checkpoint(best_path, **state)

        print(
            f"epoch {epoch + 1}/{config['epochs']}  val ctc {metrics['ctc']:.4f}"
            f"  greedy acc {metrics['greedy_acc']:.2%}  rerank acc {metrics['rerank_acc']:.2%}"
            f"  ({metrics['seconds']:.0f}s)"
        )

    return history
