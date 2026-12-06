"""Fine-tuning, checkpointing and reloading on the tiny model, on the CPU."""
import json
import os

import pytest
import torch

from swipe.context import ContextualLM
from swipe.context.config import LM_TRAIN_CONFIG, LORA_CONFIG

SENTENCES = [f"The {a} {b} sat on the mat." for a in ("red", "big", "old", "small") for b in ("cat", "dog", "fox", "owl")]
CORPUS = {"train": SENTENCES[:12], "validation": SENTENCES[12:], "stats": {"note": "test corpus"}}
CONTEXTS = ["The red", "The", "", "The big dog sat on the"]
WORDS = ["cat", "dog", "antidisestablishment", "mat."]


def configs(tiny_dir, tmp_path, **train):
    lm_config = {"model_name": tiny_dir, "max_length": 32, "device": "cpu"}
    train_config = dict(LM_TRAIN_CONFIG, epochs=1, batch_size=4, eval_batch_size=4, lr=5e-3, log_every=1,
                        output_dir=str(tmp_path / "run"), **train)

    return lm_config, train_config


def test_lora_checkpoint_saves_and_reloads(tiny_dir, tmp_path):
    from swipe.context import fine_tune

    lm_config, train_config = configs(tiny_dir, tmp_path)
    model, tokenizer, history = fine_tune(CORPUS, lm_config, LORA_CONFIG, train_config)

    final = os.path.join(train_config["output_dir"], "final")
    files = set(os.listdir(final))
    assert {"adapter_config.json", "adapter_model.safetensors", "tokenizer.json", "context_lm.json"} <= files
    assert any(name.startswith("checkpoint-") for name in os.listdir(train_config["output_dir"]))

    with open(os.path.join(final, "context_lm.json")) as f:
        saved = json.load(f)
    assert saved["lm_config"] == lm_config and saved["base_model_config"]["n_layer"] == 2
    assert [row["epoch"] for row in history] == [1]
    assert history[0]["train_loss"] is not None and history[0]["val_perplexity"] > 1

    trained = ContextualLM(model, tokenizer, max_length=32)
    reloaded = ContextualLM.from_pretrained(final, max_length=32, device="cpu")        # merged on load
    unmerged = ContextualLM.from_pretrained(final, max_length=32, device="cpu", merge_lora=False)
    base = ContextualLM.from_pretrained(tiny_dir, max_length=32, device="cpu")

    expected = trained.score_pairs(CONTEXTS, WORDS)
    assert torch.allclose(reloaded.score_pairs(CONTEXTS, WORDS), expected, atol=1e-4)
    assert torch.allclose(unmerged.score_pairs(CONTEXTS, WORDS), expected, atol=1e-4)
    assert not torch.allclose(base.score_pairs(CONTEXTS, WORDS), expected, atol=1e-3)  # training changed it


def test_training_resumes_from_last_checkpoint(tiny_dir, tmp_path, capsys):
    from swipe.context import fine_tune

    lm_config, train_config = configs(tiny_dir, tmp_path)
    fine_tune(CORPUS, lm_config, LORA_CONFIG, train_config)

    _, _, history = fine_tune(CORPUS, lm_config, LORA_CONFIG, dict(train_config, epochs=2))

    assert "resuming from" in capsys.readouterr().out
    assert [row["epoch"] for row in history] == [1, 2]


def test_full_fine_tuning_without_lora(tiny_dir, tmp_path):
    from swipe.context import fine_tune

    lm_config, train_config = configs(tiny_dir, tmp_path, save_total_limit=1)
    model, tokenizer, _ = fine_tune(CORPUS, lm_config, dict(LORA_CONFIG, enabled=False), train_config)

    final = os.path.join(train_config["output_dir"], "final")
    assert "adapter_config.json" not in os.listdir(final) and "config.json" in os.listdir(final)

    reloaded = ContextualLM.from_pretrained(final, max_length=32, device="cpu")
    expected = ContextualLM(model, tokenizer, max_length=32).score_pairs(CONTEXTS, WORDS)
    assert torch.allclose(reloaded.score_pairs(CONTEXTS, WORDS), expected, atol=1e-4)


def test_fp16_is_refused_off_cuda(tiny_dir, tmp_path):
    from swipe.context import fine_tune

    if torch.cuda.is_available():
        pytest.skip("fp16 is allowed on CUDA")

    lm_config, train_config = configs(tiny_dir, tmp_path, precision="fp16")
    with pytest.raises(ValueError):
        fine_tune(CORPUS, lm_config, LORA_CONFIG, train_config)
