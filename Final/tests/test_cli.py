"""
    Every CLI command and every experiment, end to end with --dry-run, in order, at tiny sizes (a few hundred swipes,
    one epoch) and into a temporary runs/ directory. Each runs as `python -m swipe.cli` in a subprocess on the fastest
    device (this torch's CPU convolutions are slow), so these are marked slow: `pytest -m "not slow"` skips them.
"""
import json
import os
import subprocess
import sys

import pytest
import torch

from locations import CACHE, CHECKPOINTS, need
from swipe.config import list_experiments
from swipe.runs import Run, find_runs, read_summary

pytestmark = pytest.mark.slow

TINY = ["run.subset.train=512", "run.subset.val=128", "run.subset.test=128", "run.subset.lm_train=64",
        "run.subset.lm_val=16", "run.subset.lm_eval=32", "run.subset.rerank=32", "encoder.train.epochs=1",
        "decoder.train.epochs=1", "decoder.train.batch_size=128", "encoder.train.batch_size=128"]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    need(CHECKPOINTS / "encoder_best.pt", CACHE / "swipe1_train.pt", CACHE / "swipe1_val.pt", CACHE / "swipe1_test.pt")
    return tmp_path_factory.mktemp("runs")


def swipe(runs, *args, extra=()):
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    sets = [f"paths.runs_dir={json.dumps(str(runs))}", *TINY, *extra]
    command = [sys.executable, "-m", "swipe.cli", *args, "--dry-run", "--device", device]
    command += [x for s in sets for x in ("--set", s)]

    env = {k: v for k, v in os.environ.items() if k != "SWIPE_DEVICE"}
    result = subprocess.run(command, capture_output=True, text=True, env=env, timeout=1800)
    assert result.returncode == 0, f"{' '.join(args)} failed:\n{result.stdout[-3000:]}\n{result.stderr[-5000:]}"

    return result.stdout


def done(runs, kind, name):
    directory = runs / "dry_run" / kind / name
    meta = Run.read_meta(directory)
    assert meta is not None and meta["status"] == "done" and meta["dry_run"] is True, directory
    return directory


def test_prepare_data(runs):
    swipe(runs, "prepare-data")
    done(runs, "data", "prepare")


def test_train_encoder(runs):
    swipe(runs, "train-encoder")
    directory = done(runs, "encoder", "main")
    assert (directory / "checkpoints" / "encoder_best.pt").exists() and (directory / "metrics.jsonl").exists()


def test_encode_features(runs):
    swipe(runs, "encode-features")
    assert list((runs / "dry_run" / "encoded").glob("*/swipe1_train.pt"))


def test_train_decoder(runs):
    swipe(runs, "train-decoder")
    assert (done(runs, "decoder", "main") / "checkpoints" / "decoder_best.pt").exists()


def test_train_lm(runs):
    swipe(runs, "train-lm")
    assert (done(runs, "lm", "main") / "checkpoints" / "final").is_dir()


def test_evaluate(runs):
    swipe(runs, "evaluate")
    rows = read_summary(done(runs, "eval", "main"))["rows"]
    assert {(r["method"], r["split"]) for r in rows} >= {("beam: encoder", "test"), ("beam: encoder_decoder", "test")}
    assert all(0 <= r["top-1"] <= 1 for r in rows)


def test_evaluate_lm(runs):
    swipe(runs, "evaluate", "--lm")
    assert {r["method"] for r in read_summary(done(runs, "eval", "lm"))["rows"]} == {"pretrained", "fine-tuned"}


def test_tune_alpha(runs):
    swipe(runs, "tune-alpha")
    for mode in ("encoder", "encoder_decoder"):
        directory = done(runs, "rerank", mode)
        assert 0 <= read_summary(directory)["selected"]["alpha"] <= 1
        assert (directory / "artifacts" / "alpha.json").exists()


@pytest.mark.parametrize("name", list_experiments())
def test_experiment(runs, name):
    swipe(runs, "experiment", "run", name)
    summary = read_summary(done(runs, "experiments", name))
    assert summary["question"] and summary["rows"]
    assert {"val", "test"} >= {r["split"] for r in summary["rows"]} and any(r["split"] == "test" for r in summary["rows"])


def test_plot(runs):
    out = swipe(runs, "plot")
    figures = {p.name for p in (runs / "dry_run" / "figures").glob("*.png")}
    assert {"curves_encoder_main.png", "curves_decoder_main.png", "curves_lm_main.png", "alpha_sweep.png",
            "sweep_beam_width.png", "sweep_topk.png", "results_main.png", "results_ablations.png",
            "ablations_encoder_curves.png", "ablations_decoder_curves.png"} <= figures, out


def test_demo_headless(runs):
    out = swipe(runs, "demo", "--word", "hello", extra=[f"paths.lexicon_dir={json.dumps(str(runs / 'lexicon'))}"])
    assert "ideal swipe of 'hello'" in out and "log P_LM" in out


def test_demo_window(runs):
    """Opens the Tk window, swipes 'hello' with mouse events, checks candidates appear and a click extends the sentence."""
    probe = subprocess.run([sys.executable, "-c", "import tkinter; tkinter.Tk().destroy()"], capture_output=True)
    if probe.returncode != 0:
        pytest.skip("no display for Tk")
    out = swipe(runs, "demo", "--self-test", "--word", "hello",
                extra=[f"paths.lexicon_dir={json.dumps(str(runs / 'lexicon'))}"])
    assert "demo self-test passed" in out


def test_every_run_is_finished(runs):
    unfinished = [str(d) for d in find_runs(runs / "dry_run") if Run.read_meta(d)["status"] != "done"]
    assert not unfinished
