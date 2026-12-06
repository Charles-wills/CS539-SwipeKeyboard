"""
    Figures from runs/ (`swipe plot`, and results.ipynb). Everything is read from the run directories' metrics.jsonl
    and summary.json (see swipe/runs.py), so a figure can be redrawn at any time without re-running anything.

        training curves    one figure per training run (encoder, decoder, LM, the ablations, the prototype)
        comparisons        validation curves of the main run against its ablation control and ablations
        α sweep            validation top-1 against α for each tuning run (the chosen α marked)
        beam width         test top-k and decoding time against the beam width
        top-k to the LM    test top-1 at the validation-tuned α against how many candidates the LM rescored
        results            test top-1/3/10 of every method: the baselines and decoders, and the ablations

    Style: light surface, one categorical slot per series in a fixed order, 2 px lines, ringed markers, hairline
    grid, no second y-axis (two measures get two panels), a legend whenever there are two or more series.
"""
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import textwrap  # noqa: E402

from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter  # noqa: E402

from ..runs import Run, find_runs, read_metrics, read_summary  # noqa: E402

# categorical slots in their validated order (light mode), and the chart chrome
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SURFACE, INK, INK_2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"

STYLE = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlelocation": "left", "axes.titlepad": 8, "axes.labelsize": 8.5, "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "axes.axisbelow": True, "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0, "xtick.major.pad": 5, "ytick.major.pad": 5,
    "legend.frameon": False, "legend.fontsize": 8, "legend.labelcolor": INK_2, "lines.linewidth": 2,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "axes.formatter.useoffset": False,
}

ENCODER_ABLATIONS = ("ablation_encoder_control60", "ablation_raw_xy", "ablation_no_augment")
DECODER_ABLATIONS = ("ablation_decoder_control50", "ablation_no_rank", "ablation_no_cr")
MAIN_RESULTS = ("baseline_prototype", "baseline_shark2", "greedy_ctc", "beam_encoder", "beam_decoder",
                "lm_pretrained", "lm_fusion")


# --------------------------------------------------------------------------------------------------- reading
def load_runs(root):
    """Every run under root: {"dir", "kind", "name", "meta", "metrics", "summary"}."""
    return [{"dir": d, "kind": d.parent.name, "name": d.name, "meta": Run.read_meta(d) or {},
             "metrics": read_metrics(d), "summary": read_summary(d)} for d in find_runs(root)]


def training_kind(metrics):
    """encoder, decoder, lm, prototype or None, from the fields its records carry."""
    keys = set().union(*(r.keys() for r in metrics)) if metrics else set()
    if "rerank_acc" in keys:
        return "decoder"
    if "emit" in keys and "greedy_acc" in keys:
        return "encoder"
    if "perplexity" in keys and any(r["event"] == "val" for r in metrics):
        return "lm"
    if "ce" in keys and "acc" in keys:
        return "prototype"
    return None


def events(metrics, event, *fields):
    rows = [r for r in metrics if r.get("event") == event and all(_number(r.get(f)) for f in fields)]
    return [[r[f] for r in rows] for f in fields]


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


# ---------------------------------------------------------------------------------------------------- marks
def line(ax, x, y, slot, label=None, markers=False):
    style = dict(color=SERIES[slot], lw=2, label=label, zorder=3)
    if markers:
        style.update(marker="o", ms=6, mfc=SERIES[slot], mec=SURFACE, mew=1.5)
    return ax.plot(x, y, **style)


def end_labels(ax, series, fmt):
    """The final value at each line's end (the legend names the series), for up to 4 well-separated series."""
    ends = [(x[-1], y[-1], label) for x, y, label in series if len(x)]
    if not ends or len(ends) > 4:
        return

    low, high = ax.get_ylim()
    positions = sorted((y - low) / ((high - low) or 1) for _, y, _ in ends)
    if any(b - a < 0.07 for a, b in zip(positions, positions[1:])):
        return  # converging lines: the legend carries identity

    for x, y, _ in ends:
        ax.annotate(fmt(y), (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK,
                    annotation_clip=False)


def percent_axis(ax, axis="y"):
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(PercentFormatter(1.0))


def finish(fig, title, subtitle, path, plot_config):
    height = fig.get_figheight()
    fig.text(0.01, 1 - 0.12 / height, title, ha="left", va="top", fontsize=11.5, fontweight="bold", color=INK)
    lines = textwrap.wrap(subtitle or "", width=int(fig.get_figwidth() * 17)) or [""]
    fig.text(0.01, 1 - 0.40 / height, "\n".join(lines), ha="left", va="top", fontsize=8, color=INK_2, linespacing=1.4)
    for ax in fig.axes:
        if ax.yaxis.get_major_formatter().__class__ is PercentFormatter:
            low, high = ax.get_ylim()
            low, high = max(low, 0.0), min(high, 1.0)
            ax.set_ylim(low, high if high - low > 0.02 else low + 0.05)
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.48 + 0.16 * len(lines)) / height))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=plot_config.get("dpi", 150))
    plt.close(fig)
    return path


def run_subtitle(run, extra=""):
    meta = run["meta"]
    parts = [f"{run['kind']}/{run['name']}"]
    if meta.get("dry_run"):
        parts.append("dry run (small subsets, few epochs)")
    for role, entry in meta.get("inputs", {}).items():  # "encoder/lm" and "encoder_decoder/lm" -> one "lm"
        part = f"{role.split('/')[-1]}: {entry['label']}" if isinstance(entry, dict) and entry.get("label") else None
        if part and part not in parts:
            parts.append(part)
    if extra:
        parts.append(extra)
    return "  ·  ".join(parts)


def _empty(ax, text="not logged"):
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color=INK_2, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def _panel(ax, title, xlabel, ylabel):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if xlabel in ("training step", "epoch"):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def _train_val(ax, metrics, field, val_field=None, title="", ylabel=""):
    """Training records (per logged step) and validation records (per epoch) of one quantity, on one axis."""
    tx, ty = events(metrics, "train", "global_step", field)
    vx, vy = events(metrics, "val", "global_step", val_field or field)
    series = []
    if tx:
        line(ax, tx, ty, 0, "train")
        series.append((tx, ty, "train"))
    if vx:
        line(ax, vx, vy, 1, "validation", markers=True)
        series.append((vx, vy, "validation"))
    if not series:
        return _empty(ax)

    _panel(ax, title, "training step", ylabel)
    if len(series) > 1:
        ax.legend(loc="best")


def _val(ax, metrics, fields, title, ylabel, percent=False):
    series = []
    for slot, (field, label) in enumerate(fields):
        x, y = events(metrics, "val", "global_step", field)
        if x:
            line(ax, x, y, slot, label, markers=True)
            series.append((x, y, label))
    if not series:
        return _empty(ax)

    _panel(ax, title, "training step", ylabel)
    if percent:
        percent_axis(ax)
    if len(series) > 1:
        ax.legend(loc="best")
    if percent:
        end_labels(ax, series, fmt=lambda v: f"{v:.1%}")


def _train(ax, metrics, fields, title, ylabel, log=False):
    series = []
    for slot, (field, label) in enumerate(fields):
        x, y = events(metrics, "train", "global_step", field)
        if x:
            line(ax, x, y, slot, label)
            series.append((x, y, label))
    if not series:
        return _empty(ax)

    _panel(ax, title, "training step", ylabel)
    if log:
        ax.set_yscale("log")
    if len(series) > 1:
        ax.legend(loc="best")


# ------------------------------------------------------------------------------------------- training curves
def training_figure(run, out, plot_config):
    metrics, kind = run["metrics"], training_kind(run["metrics"])
    if kind is None:
        return None

    if kind == "encoder":
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
        _train_val(axes[0], metrics, "ctc", title="CTC loss", ylabel="CTC (nats per swipe)")
        _val(axes[1], metrics, [("greedy_acc", "greedy decode")], "Validation word accuracy", "exact match", True)
        _train(axes[2], metrics, [("lr", "learning rate")], "Learning rate", "lr")
        title = "Encoder training"
    elif kind == "decoder":
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.6))
        _train_val(axes[0, 0], metrics, "ctc", title="CTC loss", ylabel="CTC (nats per swipe)")
        _val(axes[0, 1], metrics, [("greedy_acc", "greedy decode"), ("rerank_acc", "rerank among negatives")],
             "Validation accuracy", "accuracy", True)
        _train(axes[0, 2], metrics, [("rank", "ranking (NDCGLoss2++)")], "Ranking loss", "loss")
        _train(axes[1, 0], metrics, [("cr", "consistency (CR-CTC)")], "Consistency loss", "loss")
        _val(axes[1, 1], metrics, [("freq_weight", "λ_f")], "Equation 3: frequency weight λ_f", "λ_f")
        _val(axes[1, 2], metrics, [("length_weight", "β")], "Equation 3: length bonus β", "β")
        title = "Decoder training"
    elif kind == "lm":
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
        _train_val(axes[0], metrics, "loss", title="Cross-entropy", ylabel="nats per token")
        _val(axes[1], metrics, [("perplexity", "validation")], "Validation perplexity", "perplexity")
        _train(axes[2], metrics, [("learning_rate", "learning rate")], "Learning rate", "lr")
        title = "Language model fine-tuning"
    else:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
        tx, ty = events(metrics, "train", "epoch", "loss")
        vx, vy = events(metrics, "val", "epoch", "ce")
        series = []
        if tx:
            line(axes[0], tx, ty, 0, "train (running mean)", markers=True)
            series.append((tx, ty, "train"))
        if vx:
            line(axes[0], vx, vy, 1, "validation", markers=True)
            series.append((vx, vy, "validation"))
        _panel(axes[0], "Cross-entropy", "epoch", "nats per swipe")
        axes[0].legend(loc="upper right")
        _val_epoch = events(metrics, "val", "epoch", "acc")
        line(axes[1], *_val_epoch, 0, "validation", markers=True)
        _panel(axes[1], "Validation accuracy (in-vocabulary swipes)", "epoch", "accuracy")
        percent_axis(axes[1])
        title = "Prototype classifier training"

    name = f"curves_{run['kind']}_{run['name']}.png"
    return finish(fig, title, run_subtitle(run), out / name, plot_config)


def comparison_figure(runs, names, main, out, filename, title, fields, plot_config):
    """Validation curves (per epoch) of a main training run and the experiment runs `names`, one series each."""
    chosen = [r for r in runs if (r["kind"], r["name"]) == main] + \
             [r for n in names for r in runs if r["kind"] == "experiments" and r["name"] == n]
    chosen = [r for r in chosen if r["metrics"]]
    if len(chosen) < 2:
        return None

    fig, axes = plt.subplots(1, len(fields), figsize=(5.2 * len(fields), 3.8))
    for ax, (field, panel_title, ylabel, percent) in zip(axes, fields):
        series = []
        for slot, run in enumerate(chosen[:8]):
            x, y = events(run["metrics"], "val", "epoch", field)
            label = run["name"] if run["kind"] == "experiments" else f"{run['kind']}/{run['name']}"
            if x:
                line(ax, x, y, slot, label, markers=True)
                series.append((x, y, label))
        _panel(ax, panel_title, "epoch", ylabel)
        if percent:
            percent_axis(ax)
        if series:
            ax.legend(loc="best")

    dry = any(r["meta"].get("dry_run") for r in chosen)
    subtitle = "validation, per epoch" + ("  ·  dry run (small subsets, few epochs)" if dry else "")
    return finish(fig, title, subtitle, out / filename, plot_config)


# ------------------------------------------------------------------------------------------------- sweeps
def alpha_figure(group, out, filename, title, plot_config):
    """Validation top-1 against α: one panel per swipe decoder, one series per top-k (the selected α ringed)."""
    sweeps = [(run, r) for run in group for r in run["metrics"] if r.get("param") == "alpha"]
    if not sweeps:
        return None

    modes = sorted({r.get("mode", run["name"]) for run, r in sweeps}, key=lambda m: (m != "encoder", m))
    fig, axes = plt.subplots(1, len(modes), figsize=(5.4 * len(modes), 3.8), squeeze=False)
    selected_events = [r for run in group for r in run["metrics"] if r.get("param") == "top_k" and "alpha" in r]

    for ax, mode in zip(axes[0], modes):
        ks = sorted({r.get("top_k") for _, r in sweeps if r.get("mode", "") == mode})
        series = []
        for slot, k in enumerate(ks[:8]):
            points = sorted((r["value"], r["top-1"]) for _, r in sweeps if r.get("mode") == mode and r.get("top_k") == k)
            x, y = [p[0] for p in points], [p[1] for p in points]
            label = f"top-{k} to the LM"
            line(ax, x, y, slot, label)
            series.append((x, y, label))

            chosen = [r["alpha"] for r in selected_events if r.get("mode") == mode and r.get("value") == k]
            if chosen and chosen[-1] in x:
                a = chosen[-1]
                v = y[x.index(a)]
                ax.plot([a], [v], marker="o", ms=7, color=SERIES[slot], mec=SURFACE, mew=1.5, zorder=4)
                if len(ks) == 1:
                    ax.annotate(f"α = {a:.2f}: {v:.1%}", (a, v), xytext=(0, 9), textcoords="offset points",
                                ha="center", fontsize=7.5, color=INK_2)

        _panel(ax, mode.replace("_", " + "), "α  (1 = swipe only, 0 = LM only)", "validation top-1")
        percent_axis(ax)
        ax.set_xlim(-0.02, 1.02)
        if len(series) > 1:
            ax.legend(loc="lower center")

    lm = next((r.get("lm") for _, r in sweeps if r.get("lm")), None)
    subtitle = run_subtitle(group[0], extra="") if len(group) == 1 else "  ·  ".join(
        filter(None, ["rerank/" + ", ".join(r["name"] for r in group),
                      "dry run (small subsets)" if group[0]["meta"].get("dry_run") else "", f"LM: {lm}" if lm else ""]))
    return finish(fig, title, subtitle, out / filename, plot_config)


def beam_width_figure(run, out, plot_config):
    records = [r for r in run["metrics"] if r.get("param") == "beam_width"]
    if not records:
        return None

    modes = sorted({r["mode"] for r in records}, key=lambda m: (m != "encoder", m))
    panels = [("top-1", "Test top-1", True), ("top-10", "Test top-10", True), ("ms_per_swipe", "Decoding time", False)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))

    for ax, (field, panel_title, percent) in zip(axes, panels):
        series = []
        for slot, mode in enumerate(modes):
            points = sorted((r["value"], r[field]) for r in records if r["mode"] == mode and _number(r.get(field)))
            x, y = [p[0] for p in points], [p[1] for p in points]
            label = mode.replace("_", " + ")
            line(ax, x, y, slot, label, markers=True)
            series.append((x, y, label))
        _panel(ax, panel_title, "beam width W (log scale)", "accuracy" if percent else "ms per swipe")
        ax.set_xscale("log")
        widths = sorted({r["value"] for r in records})
        ax.set_xticks(widths)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        if percent:
            percent_axis(ax)
        if len(series) > 1:
            ax.legend(loc="best")

    return finish(fig, "Accuracy and cost against the beam width", run_subtitle(run, "W = 100 is the paper's"),
                  out / "sweep_beam_width.png", plot_config)


def topk_figure(run, out, plot_config):
    records = [r for r in run["metrics"] if r.get("param") == "top_k" and r.get("split") == "test" and "top-1" in r]
    if not records:
        return None

    modes = sorted({r["mode"] for r in records}, key=lambda m: (m != "encoder", m))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    series = []
    for slot, mode in enumerate(modes):
        points = sorted((r["value"], r["top-1"]) for r in records if r["mode"] == mode)
        x, y = [p[0] for p in points], [p[1] for p in points]
        label = mode.replace("_", " + ")
        line(ax, x, y, slot, label, markers=True)
        series.append((x, y, label))

    _panel(ax, "Test top-1 at the validation-tuned α", "candidates rescored by the LM (k)", "test top-1")
    ax.set_xticks(sorted({r["value"] for r in records}))
    percent_axis(ax)
    if len(series) > 1:
        ax.legend(loc="best")
    end_labels(ax, series, fmt=lambda v: f"{v:.1%}")

    return finish(fig, "How many candidates should the LM see?", run_subtitle(run), out / "sweep_topk.png", plot_config)


# ------------------------------------------------------------------------------------------------- results
def result_rows(runs, names, split="test"):
    """[(label, {top-k: value})] from the experiments' summaries, in the order of names, one row per method."""
    rows, seen = [], set()
    for name in names:
        run = next((r for r in runs if r["kind"] == "experiments" and r["name"] == name), None)
        if run is None or not run["summary"]:
            continue
        for row in run["summary"]["rows"]:
            if row.get("split") != split or "top-1" not in row:
                continue
            label = row["method"].replace("encoder_decoder", "encoder + decoder")
            if name.startswith("ablation_"):
                label = f"{name.removeprefix('ablation_')}: {label}"
            if label in seen:
                continue
            seen.add(label)
            rows.append((label, {k: row[k] for k in ("top-1", "top-3", "top-10") if _number(row.get(k))}, row.get("n")))

    # a method scored on fewer swipes (dry runs cap LM rescoring) says so in its label
    sizes = [n for _, _, n in rows if n]
    usual = max(set(sizes), key=lambda n: (sizes.count(n), n)) if sizes else None  # ties: the larger
    return [(f"{label}  (n = {n:,})" if n and n != usual else label, metrics) for label, metrics, n in rows]


def results_figure(rows, out, filename, title, subtitle, plot_config):
    """Grouped horizontal bars: test top-1, top-3 and top-10 per method (top-1 labelled at the bar end)."""
    if not rows:
        return None

    ks = ["top-1", "top-3", "top-10"]
    height = 0.8 / len(ks)
    fig, ax = plt.subplots(figsize=(8.6, 0.62 * len(rows) + 1.6))

    for slot, k in enumerate(ks):
        ys, values = [], []
        for i, (_, metrics) in enumerate(rows):
            if k in metrics:
                ys.append(i - 0.4 + height * (slot + 0.5))
                values.append(metrics[k])
        ax.barh(ys, values, height=height - 0.04, color=SERIES[slot], label=k, zorder=3)
        if k == "top-1":
            for y, v in zip(ys, values):
                ax.annotate(f"{v:.1%}", (v, y), xytext=(4, 0), textcoords="offset points", va="center",
                            fontsize=7.5, color=INK)

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for label, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    percent_axis(ax, "x")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlabel("test accuracy (target word within the top k)")
    ax.legend(loc="lower right", ncols=3, bbox_to_anchor=(1, 1.0), handlelength=1, borderaxespad=0.2)

    return finish(fig, title, subtitle, out / filename, plot_config)


# ---------------------------------------------------------------------------------------------------- all
def plot_all(root, out, plot_config=None):
    """Every figure the runs under root support; returns the paths written."""
    plot_config = plot_config or {}
    root, out = Path(root), Path(out)
    runs = load_runs(root)
    dry = " (dry run: small subsets, few epochs)" if "dry_run" in root.parts else ""
    written = []

    with plt.rc_context(STYLE):
        for run in runs:
            written.append(training_figure(run, out, plot_config))

        written.append(comparison_figure(
            runs, ENCODER_ABLATIONS, ("encoder", "main"), out, "ablations_encoder_curves.png",
            "Encoder ablations: validation curves",
            [("ctc", "Validation CTC", "CTC (nats per swipe)", False),
             ("greedy_acc", "Validation greedy accuracy", "exact match", True)], plot_config))
        written.append(comparison_figure(
            runs, DECODER_ABLATIONS, ("decoder", "main"), out, "ablations_decoder_curves.png",
            "Decoder ablations: validation curves",
            [("ctc", "Validation CTC", "CTC (nats per swipe)", False),
             ("rerank_acc", "Validation rerank accuracy", "accuracy", True)], plot_config))

        rerank = [r for r in runs if r["kind"] == "rerank"]
        if rerank:
            written.append(alpha_figure(rerank, out, "alpha_sweep.png",
                                        "Choosing α on validation (the pipeline's α)", plot_config))
        for run in runs:
            if run["kind"] == "experiments" and run["name"] in ("lm_fusion", "lm_pretrained", "sweep_topk"):
                written.append(alpha_figure([run], out, f"alpha_sweep_{run['name']}.png",
                                            f"Choosing α on validation ({run['name']})", plot_config))
            if run["kind"] == "experiments" and run["name"] == "sweep_beam_width":
                written.append(beam_width_figure(run, out, plot_config))
            if run["kind"] == "experiments" and run["name"] == "sweep_topk":
                written.append(topk_figure(run, out, plot_config))

        written.append(results_figure(
            result_rows(runs, MAIN_RESULTS), out, "results_main.png", "Baselines, decoders and LM fusion",
            "test split; α and SHARK² parameters chosen on validation" + dry, plot_config))
        written.append(results_figure(
            result_rows(runs, ENCODER_ABLATIONS + DECODER_ABLATIONS), out, "results_ablations.png",
            "Ablations against their matched controls",
            "test split; encoder ablations scored with the encoder-only beam, decoder ablations with the decoder" + dry,
            plot_config))

    return [p for p in written if p is not None]
