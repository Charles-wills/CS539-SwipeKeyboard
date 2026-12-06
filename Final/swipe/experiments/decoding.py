"""
    Experiments that only decode with existing checkpoints: greedy CTC vs trie beam search (encoder only, and with
    the decoder), and the beam-width sweep.
"""
import time

from ..steps.common import open_run, say, topk_row
from ..steps.evaluate import available_modes, beam_topk, greedy_accuracy, setup_swipe_eval


def _open(config, spec):
    return open_run(config, "experiments", spec["name"], question=spec["question"])


def run_decode(config, spec):
    """params: greedy (bool), modes (["encoder"] / ["encoder_decoder"]), splits."""
    params = spec["params"]
    run = _open(config, spec)

    with run:
        found, encoder, b, encoded = setup_swipe_eval(config, names=tuple(params.get("splits", ["val", "test"])))
        run.input("encoder", found.path, epoch=found.info["epoch"])
        modes, decoder_found, emissions = available_modes(config, found)

        wanted = params.get("modes", [])
        missing = [m for m in wanted if m not in modes]
        if missing:
            raise FileNotFoundError(f"{spec['name']} needs a trained decoder ({missing}): run `swipe train-decoder`")
        if decoder_found is not None and "encoder_decoder" in wanted:
            run.input("decoder", decoder_found.path, epoch=decoder_found.info["epoch"])

        rows = []
        for split, data in encoded.items():
            if params.get("greedy"):
                rows.append(topk_row("greedy CTC (no lexicon)", split, {"top-1": greedy_accuracy(emissions, data, b)},
                                     len(data), mode="encoder"))
            for mode in wanted:
                decode, scorer = modes[mode]
                started = time.time()
                acc = beam_topk(decode, scorer, data, b, config["search"]["beam"])
                rows.append(topk_row(f"beam search: {mode.replace('_', ' + ')}", split, acc, len(data), mode=mode,
                                     seconds=time.time() - started))

        for row in rows:
            say(f"{row['split']:>5}  {row['method']:<32}" + "".join(
                f"  {k} {row[k]:.2%}" for k in ("top-1", "top-3", "top-10") if k in row))
            run.log({"event": row["split"], **row})

        run.summary(rows)

    return run


def run_beam_width_sweep(config, spec):
    """params: widths, modes. The pruning and scoring parameters stay at Table 13's."""
    params = spec["params"]
    run = _open(config, spec)

    with run:
        found, encoder, b, encoded = setup_swipe_eval(config, names=("test",))
        run.input("encoder", found.path, epoch=found.info["epoch"])
        modes, decoder_found, _ = available_modes(config, found)
        modes = {m: modes[m] for m in params["modes"] if m in modes}
        if decoder_found is not None and "encoder_decoder" in modes:
            run.input("decoder", decoder_found.path, epoch=decoder_found.info["epoch"])
        say(f"modes: {list(modes)} (encoder + decoder runs once a decoder is trained)")

        rows = []
        for mode, (decode, scorer) in modes.items():
            for width in params["widths"]:
                beam = dict(config["search"]["beam"], beam_width=width)
                started = time.time()
                acc = beam_topk(decode, scorer, encoded["test"], b, beam)
                seconds = time.time() - started
                row = topk_row(f"{mode.replace('_', ' + ')}, beam width {width}", "test", acc, len(encoded["test"]),
                               mode=mode, beam_width=width, seconds=seconds,
                               ms_per_swipe=1000 * seconds / max(1, len(encoded["test"])))
                rows.append(row)
                run.log({"event": "sweep", "param": "beam_width", "value": width, "split": "test", **row})
                say(f"{mode:>16}  W={width:<4}" + "".join(f"  {k} {row[k]:.2%}" for k in ("top-1", "top-3", "top-10"))
                    + f"  {row['ms_per_swipe']:.2f} ms/swipe")

        run.summary(rows)

    return run
