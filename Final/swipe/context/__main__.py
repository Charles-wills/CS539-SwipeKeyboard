"""
    Command line of the language model alone, run from the repository root (paths in configs/lm.toml are relative
    to it). The unified CLI (`swipe train-lm`, `swipe evaluate --lm`, `swipe tune-alpha`) covers the same steps
    and writes runs/; this one is kept from P3/context_lm:

        python -m swipe.context prepare
        python -m swipe.context train
        python -m swipe.context evaluate [--model checkpoints/context_lm/final]
        python -m swipe.context score "I left my keys over" there their "they're"
        python -m swipe.context rerank candidates_val.jsonl candidates_test.jsonl

    Any config field can be overridden: --set train.epochs=1 --set lora.enabled=false (sections: lm, data,
    lora, train, eval, rerank), or from a JSON file of the same shape with --config overrides.json.
"""
import argparse
import copy
import json
import os

from . import config as defaults

SECTIONS = {
    "lm": "LM_CONFIG",
    "data": "DATA_CONFIG",
    "lora": "LORA_CONFIG",
    "train": "LM_TRAIN_CONFIG",
    "eval": "EVAL_CONFIG",
    "rerank": "RERANK_CONFIG",
}


def load_configs(path=None, overrides=()):
    configs = {name: copy.deepcopy(getattr(defaults, attr)) for name, attr in SECTIONS.items()}

    if path:
        with open(path) as f:
            for section, values in json.load(f).items():
                configs[section].update(values)

    for item in overrides:
        key, _, raw = item.partition("=")
        section, _, field = key.partition(".")

        if section not in configs or field not in configs[section]:
            raise SystemExit(f"unknown setting {key}: use section.field with a section from {list(SECTIONS)}")

        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw

        configs[section][field] = value

    return configs


def default_model(configs):
    final = os.path.join(configs["train"]["output_dir"], "final")

    return final if os.path.isdir(final) else configs["lm"]["model_name"]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m swipe.context", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="JSON file of {section: {field: value}} overrides")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.FIELD=VALUE")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("prepare", help="extract, deduplicate and split Swipe-1 sentences")
    commands.add_parser("train", help="fine-tune DistilGPT2 (LoRA) on the prepared sentences")

    evaluate = commands.add_parser("evaluate", help="perplexity and next-word accuracy on held-out sentences")
    evaluate.add_argument("--model", help="hub name or directory (default: the fine-tuned model if present)")
    evaluate.add_argument("--out", help="write the metrics to this JSON file")

    score = commands.add_parser("score", help="log P(word | context) for candidate words")
    score.add_argument("context")
    score.add_argument("words", nargs="+")
    score.add_argument("--model")

    rerank = commands.add_parser("rerank", help="tune α on validation candidate sets and report on test sets")
    rerank.add_argument("validation", help="JSONL candidate sets exported by model.ipynb")
    rerank.add_argument("test", nargs="?", help="JSONL candidate sets to report on with the tuned α")
    rerank.add_argument("--model")
    rerank.add_argument("--out", help="write the results to this JSON file")

    args = parser.parse_args(argv)
    configs = load_configs(args.config, args.set)

    from .data import load_or_prepare_corpus

    if args.command == "prepare":
        corpus = load_or_prepare_corpus(configs["data"])
        print(json.dumps(corpus["stats"], indent=1))
        print(f"{len(corpus['train']):,} LM train and {len(corpus['validation']):,} LM validation sentences"
              f" -> {configs['data']['corpus_path']}")
        return

    if args.command == "train":
        from .train import fine_tune

        fine_tune(load_or_prepare_corpus(configs["data"]), configs["lm"], configs["lora"], configs["train"])
        return

    from .model import ContextualLM

    lm = ContextualLM.from_pretrained(args.model or default_model(configs), configs["lm"]["max_length"],
                                      configs["lm"]["device"])
    print(f"model {args.model or default_model(configs)} on {lm.device}")

    if args.command == "score":
        from .scoring import candidate_log_probs

        scores = lm.score_candidates(args.context, args.words, end_of_word=configs["rerank"]["end_of_word"])
        share = candidate_log_probs(scores).exp()

        for word, s, p in sorted(zip(args.words, scores.tolist(), share.tolist()), key=lambda t: -t[1]):
            print(f"  {word:>16}  log P = {s:8.3f}   {p:6.1%} of the candidates")
        return

    if args.command == "evaluate":
        from .evaluate import evaluate_lm

        corpus = load_or_prepare_corpus(configs["data"])
        results = evaluate_lm(lm, {
            "lm_validation": corpus["validation"],
            "test": corpus["held_out"]["test"],
        }, configs["eval"])
        _write(args.out, results)
        return

    if args.command == "rerank":
        from .scoring import compare, lm_scores, load_candidate_sets, tune_alpha

        val_sets = load_candidate_sets(args.validation)
        alpha, sweep = tune_alpha(val_sets, lm_scores(lm, val_sets, configs["rerank"]), configs["rerank"]["alpha_grid"])
        print("validation top-1 by α: " + "  ".join(f"{a:.2f}:{v:.2%}" for a, v in sweep.items()))
        print(f"best α = {alpha:.2f}")

        results = {"alpha": alpha, "validation_sweep": sweep}

        if args.test:
            test_sets = load_candidate_sets(args.test)
            results["test"] = compare(test_sets, lm_scores(lm, test_sets, configs["rerank"]), alpha)
            print(json.dumps(results["test"], indent=1))

        _write(args.out, results)


def _write(path, results):
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        with open(path, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
