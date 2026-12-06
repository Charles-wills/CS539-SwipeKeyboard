"""
    Ablations that train: encoder variants (raw (x, y) input, no co-augmentation, and their matched control) at the
    paper's ablation budget of 60 epochs (Table 5), scored encoder-only; decoder variants (no ranking loss, no
    consistency loss, and their matched control) at 50 epochs (Table 6) on the main encoder, scored with the
    decoder. Each trains into runs/experiments/<name>/checkpoints and then reports validation and test top-1/3/10.
"""
import time

from ..pipeline import checkpoints as ckpt
from ..steps.common import open_run, say, topk_row
from ..steps.evaluate import available_modes, beam_topk, encoded_eval_splits, greedy_accuracy
from ..steps.train import train_decoder_step, train_encoder_step


def _report(config, spec, rows):
    run = open_run(config, "experiments", spec["name"], question=spec["question"])  # reopens the training run
    with run:
        for row in rows:
            say(f"{row['split']:>5}  {row['method']:<34}" + "".join(
                f"  {k} {row[k]:.2%}" for k in ("top-1", "top-3", "top-10") if k in row))
            run.log({"event": row["split"], **row})
        run.summary(rows)
    return run


def _eval_setup(config):
    from ..steps.common import bundle, eval_splits_config, load_swipes, subset

    full = load_swipes(eval_splits_config(config), ("val", "test"))
    b = bundle(config, full)
    swipes = {n: full[n].head(subset(config, n)) if subset(config, n) else full[n] for n in ("val", "test")}
    b.word_ids = {n: b.word_ids[n][:len(swipes[n])] for n in swipes}
    return b, swipes


def run_encoder_ablation(config, spec):
    """Trains the variant encoder (the overrides change features or augmentation), then greedy and encoder-only beam."""
    train_encoder_step(config, kind="experiments", name=spec["name"], question=spec["question"])

    from ..runs import run_dir

    path = run_dir(config, "experiments", spec["name"]) / "checkpoints" / "encoder_best.pt"
    found = ckpt.Found(path, str(path))
    encoder = ckpt.load_encoder(found)

    b, swipes = _eval_setup(config)
    encoded = encoded_eval_splits(config, encoder, found, ("val", "test"), b, swipes)
    modes, _, emissions = available_modes(config, found, use_decoder=False)
    decode, scorer = modes["encoder"]

    rows = []
    for split, data in encoded.items():
        rows.append(topk_row("greedy CTC (no lexicon)", split, {"top-1": greedy_accuracy(emissions, data, b)}, len(data),
                             epoch=found.info["epoch"]))
        rows.append(topk_row("beam search: encoder", split, beam_topk(decode, scorer, data, b, config["search"]["beam"]),
                             len(data), epoch=found.info["epoch"]))

    return _report(config, spec, rows)


def run_decoder_ablation(config, spec):
    """Trains the variant decoder on the main encoder's features, then scores encoder + decoder beam search."""
    from ..data.layout import qwerty
    from ..gesture.decoder import EncoderEmissions
    from ..pipeline.modes import decoder_mode
    from ..runs import run_dir

    train_decoder_step(config, kind="experiments", name=spec["name"], question=spec["question"])

    encoder_found = ckpt.find_encoder(config)
    encoder = ckpt.load_encoder(encoder_found)
    path = run_dir(config, "experiments", spec["name"]) / "checkpoints" / "decoder_best.pt"
    decoder, scorer = ckpt.load_decoder(ckpt.Found(path, str(path)))

    b, swipes = _eval_setup(config)
    encoded = encoded_eval_splits(config, encoder, encoder_found, ("val", "test"), b, swipes)
    emissions = EncoderEmissions(qwerty(), encoder.config["KeyboardHead"]["spatial_resolution"]).to(scorer.gamma.device)
    decode, scorer = decoder_mode(emissions, decoder, scorer)

    rows = []
    for split, data in encoded.items():
        started = time.time()
        acc = beam_topk(decode, scorer, data, b, config["search"]["beam"])
        rows.append(topk_row("beam search: encoder + decoder", split, acc, len(data), seconds=time.time() - started,
                             gamma=scorer.gamma.item(), freq_weight=scorer.freq_weight.item(),
                             length_weight=scorer.length_weight.item()))

    return _report(config, spec, rows)
