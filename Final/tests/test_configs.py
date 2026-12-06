"""The TOML defaults are model.ipynb's dicts; --set, --dry-run and experiment overrides behave."""
import math

import pytest

from notebook_ref import plain
from swipe.config import list_experiments, load_config, load_experiment, parse_value


def test_defaults_equal_the_notebook(nb):
    config = load_config()
    assert config["encoder"]["model"] == plain(nb["CONFIG"])
    assert config["encoder"]["train"] == plain(nb["TRAIN_CONFIG"])
    augment = dict(config["encoder"]["augment"])
    assert augment.pop("enabled") is True
    assert augment == plain(nb["AUGMENT_CONFIG"])
    assert config["decoder"]["model"] == plain(nb["DECODER_CONFIG"])
    assert config["decoder"]["train"] == plain(nb["DECODER_TRAIN_CONFIG"])
    assert config["search"]["beam"] == plain(nb["BEAM_CONFIG"])
    assert config["search"]["lexicon"]["wordlist_url"] == nb["AOSP_WORDLIST_URL"]
    assert config["run"]["seed"] == nb["SEED"]


def test_dry_run_sizes_are_the_notebook_dry_run(nb):
    cells = nb["CELLS"]
    assert "train_data.head(20_000), val_data.head(5_000)" in cells[18] and "epochs=2" in cells[18]
    assert 'swipes["test"].head(5_000)' in cells[27] and "epochs=2" in cells[27]
    assert "[:2_000]" in cells[33] and "[:200]" in cells[33] and "epochs=1" in cells[33]
    assert "[:500]" in cells[34] and "max_sentences=100" in cells[34] and "head(2_000)" in cells[35]

    config = load_config(dry_run=True)
    assert config["dry_run"] is True
    assert config["run"]["subset"] == {"train": 20000, "val": 5000, "test": 5000, "lm_train": 2000, "lm_val": 200,
                                       "lm_eval": 500, "rerank": 2000}
    assert (config["encoder"]["train"]["epochs"], config["decoder"]["train"]["epochs"], config["lm"]["train"]["epochs"]) == (2, 2, 1)
    assert config["decoder"]["train"]["rank_gate"] == math.inf and config["lm"]["eval"]["max_sentences"] == 100
    assert load_config()["run"]["subset"]["train"] == 0


def test_set_overrides():
    config = load_config(["encoder.train.epochs=3", "decoder.train.rank_gate=inf", "lm.train.precision=bf16",
                          "encoder.model.TCN.dilations=[1, 2]", "lm.eval.max_sentences=null", "encoder.augment.rotate=false"])
    assert config["encoder"]["train"]["epochs"] == 3
    assert config["decoder"]["train"]["rank_gate"] == math.inf
    assert config["lm"]["train"]["precision"] == "bf16"
    assert config["encoder"]["model"]["TCN"]["dilations"] == [1, 2]
    assert config["lm"]["eval"]["max_sentences"] is None and config["encoder"]["augment"]["rotate"] is False
    assert parse_value("1e-3") == 1e-3 and parse_value("-inf") == -math.inf

    for bad in ("encoder.train.epoch=3", "nope.x=1", "encoder.train.epochs"):
        with pytest.raises(KeyError):
            load_config([bad])



def test_every_experiment_config_is_valid():
    names = list_experiments()
    assert len(names) == 15

    for name in names:
        spec = load_experiment(name)
        assert {"entry", "question", "change", "training", "cost"} <= set(spec), name
        load_config(experiment=spec)            # its overrides name existing keys
        load_config(experiment=spec, dry_run=True)


def test_dry_run_wins_over_experiment_budgets():
    """An ablation sets 60 or 50 epochs; with --dry-run it trains for the dry run's 2, and --set beats both."""
    assert load_config(experiment="ablation_raw_xy")["encoder"]["train"]["epochs"] == 60
    config = load_config(dry_run=True, experiment="ablation_raw_xy")
    assert config["encoder"]["train"]["epochs"] == 2 and config["encoder"]["features"] == "raw"
    config = load_config(["decoder.train.epochs=1"], dry_run=True, experiment="ablation_no_rank")
    assert config["decoder"]["train"]["epochs"] == 1 and config["decoder"]["train"]["rank_weight"] == 0
