"""
    The runs/ format, written by every training run and experiment and read by the plotting code, the pipeline and
    results.ipynb:

        <runs_dir>/[dry_run/]<kind>/<name>/
            config.json     the resolved configuration and the command line
            meta.json       status, dry_run, git commit, device, versions, times, inputs (with hashes), outputs
            metrics.jsonl   one flat JSON record per line: {"event", "epoch", "step", "time", <metric>: value, ...}
            summary.json    {"name", "kind", "question", "rows": [{"method", "split", "top-1", ...}], "selected": {}}
            checkpoints/    training runs only
            artifacts/      candidate sets, sweeps, logs
            figures/        written by `swipe plot`

    kind is one of encoder, decoder, lm, rerank, eval, experiments.
"""
import datetime
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

KINDS = ("encoder", "decoder", "lm", "rerank", "eval", "experiments", "data", "demo")


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def _jsonable(value):
    """JSON-safe copy: tensors and numpy scalars as numbers, tuples as lists, inf/nan as strings."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item") and callable(value.item) and getattr(value, "ndim", 0) == 0:
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def file_sha256(path, chunk=1 << 20):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            digest.update(block)

    return digest.hexdigest()


def git_commit(cwd=None):
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=cwd, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def runs_root(config):
    """runs/ or runs/dry_run/, as an absolute path."""
    from .config import repo_path

    root = repo_path(config["paths"]["runs_dir"])

    return root / "dry_run" if config.get("dry_run") else root


def run_dir(config, kind, name):
    return runs_root(config) / kind / name


class Run:
    """
        One run directory. Opening it writes config.json and meta.json (status "running"); log() appends to
        metrics.jsonl; summary() writes summary.json; finish() marks it done (or failed, with the error).
    """
    def __init__(self, config, kind, name, question=None, argv=None, fresh=False):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")

        self.config = config
        self.kind = kind
        self.name = name
        self.question = question
        self.dir = run_dir(config, kind, name)
        self.dir.mkdir(parents=True, exist_ok=True)

        if fresh and self.metrics_path.exists():
            self.metrics_path.unlink()

        import torch

        from .utils.device import DEVICE

        self.meta = {
            "kind": kind, "name": name, "status": "running", "dry_run": bool(config.get("dry_run")),
            "question": question, "started": _now(), "finished": None, "git_commit": git_commit(Path(__file__).parent),
            "device": str(DEVICE), "python": platform.python_version(), "torch": torch.__version__,
            "host": platform.platform(), "inputs": {}, "outputs": {},
        }
        previous = self.read_meta(self.dir)
        if previous:  # reopened (an experiment that trains, then evaluates): keep what earlier steps recorded
            self.meta["previous_status"] = previous.get("status")
            self.meta["inputs"] = previous.get("inputs", {})
            self.meta["outputs"] = previous.get("outputs", {})

        self._write("config.json", {"argv": argv if argv is not None else sys.argv, "config": config})
        self._write_meta()

    # ------------------------------------------------------------------------------------------------- paths
    @property
    def metrics_path(self):
        return self.dir / "metrics.jsonl"

    @property
    def checkpoints(self):
        path = self.dir / "checkpoints"
        path.mkdir(exist_ok=True)
        return path

    @property
    def artifacts(self):
        path = self.dir / "artifacts"
        path.mkdir(exist_ok=True)
        return path

    # ------------------------------------------------------------------------------------------------ writing
    def _write(self, name, data):
        path = self.dir / name
        with open(str(path) + ".tmp", "w") as f:
            json.dump(_jsonable(data), f, indent=1)
        os.replace(str(path) + ".tmp", path)

    def _write_meta(self):
        self._write("meta.json", self.meta)

    def log(self, record):
        """Appends one metrics record (a flat dict with an "event"), stamped with the time."""
        record = {"event": record.get("event", "train"), **record, "time": _now()}

        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(_jsonable(record)) + "\n")

    def has_metrics(self):
        return self.metrics_path.exists() and self.metrics_path.stat().st_size > 0

    def input(self, role, path, **info):
        """Records a model or data file this run read, with its hash, so later steps can check they match."""
        entry = {"path": None if path is None else str(path), **info}

        if path is not None and os.path.isfile(path):
            entry["sha256"] = file_sha256(path)

        self.meta["inputs"][role] = entry
        self._write_meta()

        return entry

    def output(self, role, path):
        self.meta["outputs"][role] = str(path)
        self._write_meta()

    def summary(self, rows, selected=None, **extra):
        """rows: [{"method", "split", "top-1", "top-3", "top-10", "n", ...}]."""
        data = {"name": self.name, "kind": self.kind, "question": self.question, "dry_run": self.meta["dry_run"],
                "rows": rows, "selected": selected or {}, **extra}
        self._write("summary.json", data)

        return data

    def write_json(self, name, data):
        self._write(name, data)

    def finish(self, error=None):
        self.meta["status"] = "failed" if error else "done"
        self.meta["finished"] = _now()

        if error:
            self.meta["error"] = f"{type(error).__name__}: {error}"

        self._write_meta()

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        self.finish(error)
        return False

    # ------------------------------------------------------------------------------------------------ reading
    @staticmethod
    def read_meta(directory):
        path = Path(directory) / "meta.json"
        return json.loads(path.read_text()) if path.exists() else None


def read_metrics(directory):
    """metrics.jsonl as a list of dicts ([] if there is none)."""
    path = Path(directory) / "metrics.jsonl"

    if not path.exists():
        return []

    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def read_summary(directory):
    path = Path(directory) / "summary.json"
    return json.loads(path.read_text()) if path.exists() else None


def find_runs(root, kind=None):
    """Every run directory (<kind>/<name>/ holding meta.json) under root, optionally of one kind."""
    root = Path(root)
    pattern = f"{kind}/*/meta.json" if kind else "*/*/meta.json"

    return sorted(p.parent for p in root.glob(pattern) if p.parent.parent.name in KINDS)
