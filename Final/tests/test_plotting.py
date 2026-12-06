"""swipe plot draws every figure the runs support, from metrics.jsonl and summary.json alone."""
import json

import pytest

from swipe.config import load_config
from swipe.runs import Run
from swipe.utils.plotting import plot_all, result_rows, load_runs, training_kind


@pytest.fixture
def runs(tmp_path):
    config = load_config([f"paths.runs_dir={json.dumps(str(tmp_path))}"])

    with Run(config, "encoder", "main") as run:
        for step in range(1, 7):
            run.log({"event": "train", "epoch": 1 + step // 4, "step": step, "global_step": step * 10, "ctc": 5 / step,
                     "emit": 0.01, "lr": 1e-3 / step})
        for epoch in (1, 2):
            run.log({"event": "val", "epoch": epoch, "global_step": epoch * 30, "ctc": 3 / epoch, "emit": 0.01,
                     "greedy_acc": 0.2 * epoch})

    for name, raw in (("ablation_encoder_control60", 0), ("ablation_raw_xy", 1)):
        with Run(config, "experiments", name) as run:
            for epoch in (1, 2):
                run.log({"event": "val", "epoch": epoch, "global_step": epoch * 30, "ctc": 3 / epoch + raw,
                         "emit": 0.01, "greedy_acc": 0.2 * epoch - 0.05 * raw})
            run.summary([{"method": "beam search: encoder", "split": "test", "top-1": 0.8 - 0.1 * raw,
                          "top-3": 0.9, "top-10": 0.95, "n": 100}])

    with Run(config, "decoder", "main") as run:
        for step in (2, 4, 6):
            run.log({"event": "train", "epoch": 1, "global_step": step, "ctc": 1 / step, "cr": 0.1, "rank": 0.5,
                     "freq_weight": 0.1, "length_weight": 1.8, "lr": 1e-4})
        run.log({"event": "val", "epoch": 1, "global_step": 6, "ctc": 0.9, "greedy_acc": 0.3, "rerank_acc": 0.9,
                 "freq_weight": 0.1, "length_weight": 1.8})

    with Run(config, "lm", "main") as run:
        run.log({"event": "train", "epoch": 0.5, "global_step": 10, "loss": 4.0, "learning_rate": 2e-4})
        run.log({"event": "val", "epoch": 1.0, "global_step": 20, "loss": 3.9, "perplexity": 49.4})

    for mode in ("encoder", "encoder_decoder"):
        with Run(config, "rerank", mode) as run:
            for a in (0.0, 0.5, 1.0):
                run.log({"event": "sweep", "param": "alpha", "value": a, "split": "val", "top-1": 0.8 + 0.1 * a * (1 - a),
                         "top_k": 10, "mode": mode})
            run.log({"event": "sweep", "param": "top_k", "value": 10, "split": "test", "alpha": 0.5, "mode": mode,
                     "top-1": 0.85})
            run.summary([], selected={"alpha": 0.5})

    with Run(config, "experiments", "sweep_beam_width") as run:
        for w in (10, 100, 400):
            run.log({"event": "sweep", "param": "beam_width", "value": w, "split": "test", "mode": "encoder",
                     "top-1": 0.8 + w / 4000, "top-10": 0.9, "ms_per_swipe": w / 100})

    with Run(config, "experiments", "sweep_topk") as run:
        for k in (3, 10):
            run.log({"event": "sweep", "param": "alpha", "value": 0.5, "split": "val", "top-1": 0.9, "top_k": k,
                     "mode": "encoder"})
            run.log({"event": "sweep", "param": "top_k", "value": k, "split": "test", "alpha": 0.5, "mode": "encoder",
                     "top-1": 0.85 + k / 1000})

    with Run(config, "experiments", "greedy_ctc") as run:
        run.summary([{"method": "greedy CTC (no lexicon)", "split": "test", "top-1": 0.3, "n": 100}])
    with Run(config, "experiments", "lm_fusion") as run:
        run.summary([{"method": "encoder_decoder + LM (α = 0.50)", "split": "test", "top-1": 0.9, "top-3": 0.95,
                      "top-10": 0.97, "n": 50}, {"method": "x", "split": "val", "top-1": 0.1, "n": 50}])

    return tmp_path


def test_plot_all_writes_every_figure(runs, tmp_path):
    written = plot_all(runs, tmp_path / "figures", {"dpi": 60})
    names = {p.name for p in written}

    assert names == {
        "curves_encoder_main.png", "curves_decoder_main.png", "curves_lm_main.png",
        "curves_experiments_ablation_encoder_control60.png", "curves_experiments_ablation_raw_xy.png",
        "ablations_encoder_curves.png", "alpha_sweep.png", "alpha_sweep_sweep_topk.png", "sweep_beam_width.png",
        "sweep_topk.png", "results_main.png", "results_ablations.png",
    }
    assert all(p.stat().st_size > 5000 for p in written)


def test_result_rows_and_kinds(runs):
    loaded = load_runs(runs)
    rows = result_rows(loaded, ("greedy_ctc", "lm_fusion"))
    # test rows only, "encoder_decoder" spelled out, and the method scored on fewer swipes says so
    assert rows == [("greedy CTC (no lexicon)", {"top-1": 0.3}),
                    ("encoder + decoder + LM (α = 0.50)  (n = 50)", {"top-1": 0.9, "top-3": 0.95, "top-10": 0.97})]
    kinds = {(r["kind"], r["name"]): training_kind(r["metrics"]) for r in loaded}
    assert kinds[("encoder", "main")] == "encoder" and kinds[("decoder", "main")] == "decoder"
    assert kinds[("lm", "main")] == "lm" and kinds[("rerank", "encoder")] is None


def test_an_empty_runs_directory_draws_nothing(tmp_path):
    assert plot_all(tmp_path / "nothing", tmp_path / "figures") == []
