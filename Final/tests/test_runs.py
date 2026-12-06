"""The runs/ format: what a run writes, and the readers the plots, the pipeline and results.ipynb use."""
import hashlib
import json
import math

import pytest

from swipe.config import load_config
from swipe.runs import Run, find_runs, read_metrics, read_summary, runs_root


@pytest.fixture
def config(tmp_path):
    return load_config([f"paths.runs_dir={json.dumps(str(tmp_path))}"])


def test_run_writes_the_documented_files(config, tmp_path):
    with Run(config, "encoder", "main", question="q?", argv=["swipe", "train-encoder"]) as run:
        assert run.dir == tmp_path / "encoder" / "main"
        assert Run.read_meta(run.dir)["status"] == "running"

        run.log({"event": "train", "epoch": 1, "step": 5, "ctc": 1.5, "lr": math.inf})
        run.log({"event": "val", "epoch": 1, "ctc": 1.2})
        weights = run.checkpoints / "encoder_best.pt"
        weights.write_bytes(b"weights")
        run.input("encoder", weights, epoch=1)
        run.input("lm", None, label="pretrained", sha256="abc")
        run.output("checkpoint", weights)
        run.summary([{"method": "m", "split": "test", "top-1": 0.5, "n": 10}], selected={"alpha": 0.6})

    meta = Run.read_meta(run.dir)
    assert meta["status"] == "done" and meta["finished"] and meta["dry_run"] is False
    assert meta["inputs"]["encoder"] == {"path": str(weights), "epoch": 1, "sha256": hashlib.sha256(b"weights").hexdigest()}
    assert meta["inputs"]["lm"] == {"path": None, "label": "pretrained", "sha256": "abc"}

    saved = json.loads((run.dir / "config.json").read_text())
    assert saved["argv"] == ["swipe", "train-encoder"] and saved["config"]["run"]["seed"] == 0

    records = read_metrics(run.dir)
    assert [r["event"] for r in records] == ["train", "val"]
    assert records[0]["lr"] == "inf" and "time" in records[0]

    summary = read_summary(run.dir)
    assert summary["rows"][0]["top-1"] == 0.5 and summary["selected"] == {"alpha": 0.6}
    assert summary["kind"] == "encoder" and summary["question"] == "q?"
    assert find_runs(tmp_path) == [run.dir] and find_runs(tmp_path, "decoder") == []


def test_a_failed_run_says_so(config):
    with pytest.raises(RuntimeError):
        with Run(config, "eval", "broken") as run:
            raise RuntimeError("boom")

    meta = Run.read_meta(run.dir)
    assert meta["status"] == "failed" and meta["error"] == "RuntimeError: boom"


def test_reopening_keeps_inputs_and_fresh_clears_metrics(config):
    with Run(config, "experiments", "x") as run:
        run.input("encoder", None, sha256="1")
        run.log({"event": "train"})

    with Run(config, "experiments", "x") as again:
        assert again.meta["inputs"]["encoder"]["sha256"] == "1" and again.meta["previous_status"] == "done"
        assert again.has_metrics()

    with Run(config, "experiments", "x", fresh=True) as fresh:
        assert not fresh.has_metrics()


def test_dry_runs_write_under_dry_run(tmp_path):
    config = load_config([f"paths.runs_dir={json.dumps(str(tmp_path))}"], dry_run=True)
    assert runs_root(config) == tmp_path / "dry_run"
    with Run(config, "lm", "main") as run:
        pass
    assert run.dir == tmp_path / "dry_run" / "lm" / "main" and Run.read_meta(run.dir)["dry_run"] is True

    with pytest.raises(ValueError):
        Run(config, "nonsense", "x")
