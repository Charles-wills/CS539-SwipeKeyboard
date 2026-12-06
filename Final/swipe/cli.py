"""
    swipe: one command per step, run in this order to train everything (see README.md, "Training runbook"):

        swipe prepare-data          preprocess the splits, the LM corpus and the lexicon (reuses cache/)
        swipe train-encoder         gesture encoder (continues checkpoints/encoder_last.pt)
        swipe encode-features       the frozen encoder's outputs for the decoder (cache/encoded/)
        swipe train-decoder         DFSMN decoder with CTC + ranking + consistency
        swipe train-lm              DistilGPT2 + LoRA (continues checkpoints/context_lm/checkpoint-*)
        swipe tune-alpha            export beam candidates, tune α on validation, report test
        swipe evaluate [--lm]       top-1/3/10 of the current checkpoints (or LM perplexity)
        swipe experiment run NAME   a baseline or ablation (swipe experiment list)
        swipe plot                  figures from runs/
        swipe demo                  a QWERTY panel to swipe on

    Every command takes --dry-run (the notebook's DRY_RUN sizes, writing to runs/dry_run/), --set
    file.section.field=value (any config field, e.g. --set encoder.train.epochs=2) and --device (cuda, mps, cpu;
    default: the first available). Runs go to runs/<kind>/<name>/; --run-name changes <name> for training steps.
"""
import argparse
import os
import sys
from pathlib import Path


def _common(parser):
    parser.add_argument("--dry-run", action="store_true", help="small subsets, few epochs, outputs under runs/dry_run/")
    parser.add_argument("--set", action="append", default=[], metavar="FILE.SECTION.FIELD=VALUE",
                        help="override a config field (repeatable)")
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"], help="default: cuda, then mps, then cpu")


def build_parser():
    parser = argparse.ArgumentParser(prog="swipe", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, help_, run_name=False):
        sub = commands.add_parser(name, help=help_, description=help_)
        _common(sub)
        if run_name:
            sub.add_argument("--run-name", default="main", help="runs/<kind>/<run-name>/ (default: main)")
        return sub

    command("prepare-data", "preprocess the splits, kept-row indices, LM corpus and lexicon (cached ones are reused)")
    command("train-encoder", "train the gesture encoder (paper Sec. 2.1, Table 10)", run_name=True)
    command("encode-features", "store the frozen encoder's outputs for the decoder")
    command("train-decoder", "train the DFSMN decoder on the frozen encoder (Sec. 2.3)", run_name=True)
    command("train-lm", "fine-tune DistilGPT2 with LoRA on Swipe-1 sentences", run_name=True)

    evaluate = command("evaluate", "top-1/3/10 on validation and test with the current checkpoints", run_name=True)
    evaluate.add_argument("--lm", action="store_true", help="LM perplexity and next-word accuracy instead")

    tune = command("tune-alpha", "export beam candidates, tune α on validation, report test (per swipe decoder)")
    tune.add_argument("--lm-model", help="LM directory or hub name (default: the newest trained LM)")

    experiment = command("experiment", "run or list the baselines and ablations")
    experiment.add_argument("action", choices=["run", "list"])
    experiment.add_argument("name", nargs="?", help="experiment name (swipe experiment list)")

    plot = command("plot", "figures from runs/: training curves, α sweep, comparisons")
    plot.add_argument("--runs", help="runs directory to read (default: runs/, or runs/dry_run/ with --dry-run)")
    plot.add_argument("--out", help="where to write the figures (default: <runs>/figures)")

    demo = command("demo", "a QWERTY panel to swipe on with the mouse or trackpad (--dry-run: no window, decode "
                           "the ideal swipe of --word and print the candidates)")
    demo.add_argument("--self-test", action="store_true",
                      help="open the window, swipe --word with mouse events, check candidates appear, pick one, close")
    demo.add_argument("--measure-aspect", action="store_true",
                      help="print the median canvas aspect ratio of the training split and exit")
    demo.add_argument("--word", default="hello", help="the word whose ideal swipe --dry-run / --self-test injects")
    demo.add_argument("--no-lm", action="store_true", help="swipe scores only")

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.device:
        os.environ["SWIPE_DEVICE"] = args.device  # read once, when swipe.utils.device is first imported
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    # paths given on the command line are relative to where it was typed; the configs' to the repository root
    for name in ("runs", "out", "lm_model"):
        value = getattr(args, name, None)
        if value and (os.path.exists(value) or name != "lm_model"):
            setattr(args, name, str(Path(value).resolve()))

    from .config import REPO_ROOT, list_experiments, load_config, load_experiment

    os.chdir(REPO_ROOT)

    if args.command == "experiment":
        if args.action == "list" or not args.name:
            for name in list_experiments():
                spec = load_experiment(name)
                print(f"{name:<28} {spec['question']}\n{'':<28} trains: {spec['training']}; cost: {spec['cost']}")
            return

        from .experiments import run_experiment

        run_experiment(args.name, overrides=args.set, dry_run=args.dry_run)
        return

    config = load_config(args.set, dry_run=args.dry_run)

    if args.command == "prepare-data":
        from .steps.train import prepare_data

        prepare_data(config)
    elif args.command == "train-encoder":
        from .steps.train import train_encoder_step

        train_encoder_step(config, name=args.run_name)
    elif args.command == "encode-features":
        from .steps.train import encode_features_step

        encode_features_step(config)
    elif args.command == "train-decoder":
        from .steps.train import train_decoder_step

        train_decoder_step(config, name=args.run_name)
    elif args.command == "train-lm":
        from .steps.train import train_lm_step

        train_lm_step(config, name=args.run_name)
    elif args.command == "evaluate":
        from .steps import evaluate as steps

        if args.lm:
            steps.evaluate_lm_step(config, name=f"{args.run_name}-lm" if args.run_name != "main" else "lm")
        else:
            steps.evaluate_step(config, name=args.run_name)
    elif args.command == "tune-alpha":
        from .steps.evaluate import tune_alpha_step

        tune_alpha_step(config, lm_path=args.lm_model)
    elif args.command == "plot":
        from .runs import runs_root
        from .utils.plotting import plot_all

        root = Path(args.runs) if args.runs else runs_root(config)
        written = plot_all(root, Path(args.out) if args.out else root / "figures", config["plot"])
        for path in written:
            print(path)
    elif args.command == "demo":
        from .utils import demo

        if args.measure_aspect:
            demo.measure_aspect(config)
        elif args.dry_run and not args.self_test:
            demo.headless(config, word=args.word, use_lm=not args.no_lm)
        else:
            demo.launch(config, self_test=args.self_test, word=args.word, use_lm=not args.no_lm)


if __name__ == "__main__":
    sys.exit(main())
