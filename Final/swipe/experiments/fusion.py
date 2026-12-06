"""
    The sentence-context experiments: S(w) = α log P_swipe + (1 − α) log P_LM with α tuned on validation, reported
    on test next to α = 1 (no LM) and α = 0 (LM only); the same with the pretrained DistilGPT2; and the number of
    beam candidates handed to the LM (top-k sweep, α re-tuned per k).
"""
from ..steps.common import open_run, say
from ..steps.evaluate import tune_alpha_step


def run_fusion(config, spec):
    """params: lm ("fine-tuned" or "pretrained"), top_ks (optional sweep), modes (optional)."""
    params = spec["params"]
    run = open_run(config, "experiments", spec["name"], question=spec["question"])

    with run:
        lm_path, lm_label = None, None
        if params.get("lm") == "pretrained":
            lm_path, lm_label = config["lm"]["model"]["model_name"], "pretrained DistilGPT2"

        _, rows, selected = tune_alpha_step(config, lm_path=lm_path, lm_label=lm_label, modes=params.get("modes"),
                                            top_ks=params.get("top_ks"), run=run)
        tag = "pretrained" if params.get("lm") == "pretrained" else "fine-tuned"
        for row in rows:  # name the LM, so the two fusion experiments' rows stay apart in comparisons
            if "no LM" not in row["method"]:
                row["method"] = row["method"].replace("LM", f"{tag} LM", 1)
        run.summary(rows, selected=selected)
        say(f"selected: {selected}")

    return run
