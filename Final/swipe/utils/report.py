"""
    Helpers for results.ipynb: every table and figure there is read from runs/ (or the directory in the RUNS_ROOT
    environment variable, e.g. runs/dry_run), and anything missing prints "not run yet" with the command that
    produces it.
"""
import json
import os
from pathlib import Path

from ..config import FINAL_DIR, load_experiment
from ..runs import Run, read_metrics, read_summary

METRICS = ("top-1", "top-3", "top-10")
EXTRA = {"n": "n", "coverage": "coverage", "pruning_recall": "pruning recall", "alpha": "α", "top_k": "LM top-k",
         "beam_width": "W", "ms_per_swipe": "ms / swipe", "perplexity": "perplexity", "best_epoch": "best epoch"}
TRAIN_COMMANDS = {"encoder": "swipe train-encoder", "decoder": "swipe train-decoder", "lm": "swipe train-lm"}


def runs_root():
    """RUNS_ROOT (relative paths are relative to Final/), default Final/runs."""
    root = Path(os.environ.get("RUNS_ROOT", "runs"))
    return root if root.is_absolute() else FINAL_DIR / root


def _display(obj):
    try:
        from IPython.display import display

        display(obj)
    except ImportError:  # outside IPython
        print(obj)


def markdown(text):
    try:
        from IPython.display import Markdown

        _display(Markdown(text))
    except ImportError:
        print(text)


def image(path):
    if not Path(path).exists():
        return False
    try:
        from IPython.display import Image

        _display(Image(filename=str(path)))
    except ImportError:
        print(path)
    return True


def _cell(key, value):
    if value is None:
        return ""
    if isinstance(value, float):
        if key in METRICS or key in ("coverage", "pruning_recall"):
            return f"{value:.2%}"
        if key == "n":
            return f"{int(value):,}"
        return f"{value:.3g}" if abs(value) < 1000 else f"{value:,.0f}"
    if isinstance(value, int) and key == "n":
        return f"{value:,}"
    return str(value)


def table(rows, split=None):
    """A markdown table of summary rows: method, split, top-1/3/10 and whichever extra columns the rows carry."""
    rows = [r for r in rows if split is None or r.get("split") == split]
    if not rows:
        return "*(no rows)*"

    columns = ["method", "split"] + [k for k in METRICS if any(k in r for r in rows)]
    columns += [k for k in EXTRA if any(k in r for r in rows) and k not in columns]
    header = [EXTRA.get(c, c) for c in columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(_cell(c, r.get(c)) for c in columns) + " |")

    return "\n".join(lines)


def _relative(path):
    from ..config import REPO_ROOT

    try:
        return str(Path(path).relative_to(REPO_ROOT))
    except (TypeError, ValueError):
        return path


def provenance(directory):
    meta = Run.read_meta(directory) or {}
    parts = [f"status **{meta.get('status', '?')}**", f"finished {meta.get('finished') or '-'}"]
    if meta.get("dry_run"):
        parts.append("**dry run** (small subsets, few epochs: not results)")
    for role, entry in (meta.get("inputs") or {}).items():
        if isinstance(entry, dict):
            label = entry.get("label") or _relative(entry.get("path"))
            if entry.get("epoch") is not None:
                label = f"{label} (epoch {entry['epoch']})"
            parts.append(f"{role}: `{label}`")
    return " · ".join(parts)


def not_run(command, what="this"):
    markdown(f"**Not run yet.** To produce {what}, run (from the repository root):\n\n```\n{command}\n```")


def experiment(name, figures=(), root=None):
    """Question, command, provenance, the summary table (test, then validation) and figures of one experiment."""
    root = Path(root or runs_root())
    spec = load_experiment(name)
    directory = root / "experiments" / name
    summary = read_summary(directory)
    command = f"swipe experiment run {name}"

    if summary is None:
        meta = Run.read_meta(directory)
        if meta and meta.get("status") != "done":
            markdown(f"Started but not finished ({provenance(directory)}).")
        not_run(command, "this table")
        return None

    markdown(provenance(directory))
    markdown(table(summary["rows"], "test"))
    if any(r.get("split") == "val" for r in summary["rows"]):
        markdown("Validation:\n\n" + table(summary["rows"], "val"))
    if summary.get("selected"):
        markdown(f"Chosen on validation: `{json.dumps(summary['selected'])}`")

    figure_dir = root / "figures"
    for figure in figures:
        if not image(figure_dir / figure):
            markdown(f"*(figure `{figure}` not drawn yet: `swipe plot`{' --dry-run' if 'dry_run' in root.parts else ''})*")

    return summary


def training(kind, root=None, name="main"):
    """Provenance, the final validation numbers and the curves of a main training run."""
    root = Path(root or runs_root())
    directory = root / kind / name
    if Run.read_meta(directory) is None:
        not_run(TRAIN_COMMANDS[kind], {"lm": "the language model"}.get(kind, f"the {kind}"))
        _legacy(kind)
        return None

    markdown(provenance(directory))
    summary = read_summary(directory)
    if summary and summary.get("rows"):
        markdown(table(summary["rows"]))
    val = [r for r in read_metrics(directory) if r.get("event") == "val"]
    if val:
        last = {k: v for k, v in val[-1].items() if k not in ("event", "time")}
        markdown("Last validation record: `" + json.dumps(last, default=str)[:400] + "`")
    image(root / "figures" / f"curves_{kind}_{name}.png")

    return summary


def _legacy(kind):
    """What the root checkpoints/ directory holds for this model (the pipeline's fallback until a run exists)."""
    from ..config import load_config
    from ..pipeline import checkpoints as ckpt

    config = load_config()
    found = {"encoder": ckpt.find_encoder, "decoder": ckpt.find_decoder, "lm": ckpt.find_lm}[kind](config)
    if found is not None:
        markdown(f"Until then the pipeline uses `{found.label}` (from before `Final/`; `swipe {TRAIN_COMMANDS[kind].split()[1]}` "
                 "continues it).")


def draw_figures(root=None):
    """Redraws every figure from the runs (swipe plot) into <root>/figures."""
    from .plotting import plot_all

    root = Path(root or runs_root())
    return plot_all(root, root / "figures", {"dpi": 110})


def tuned_alpha(root=None):
    """The pipeline's α per swipe decoder (runs/rerank/<mode>), with the models it was tuned on."""
    root = Path(root or runs_root())
    found = False
    for mode in ("encoder", "encoder_decoder"):
        directory = root / "rerank" / mode
        summary = read_summary(directory)
        if summary is None:
            continue
        found = True
        markdown(f"**{mode.replace('_', ' + ')}**: α = {summary['selected'].get('alpha')} · {provenance(directory)}")
        markdown(table(summary["rows"], "test"))
    if not found:
        not_run("swipe tune-alpha", "the tuned α")
    image(root / "figures" / "alpha_sweep.png")
