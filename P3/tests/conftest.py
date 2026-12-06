import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # P3/, which holds the context_lm package

MODEL_NAME = "distilbert/distilgpt2"


@pytest.fixture(scope="session")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL_NAME)


@pytest.fixture(scope="session")
def tiny_model(tokenizer):
    """
        A 2-layer GPT-2 with DistilGPT2's vocabulary and random weights, large enough in scale that next-token
        distributions differ from position to position (so an off-by-one in scoring shows up).
    """
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=len(tokenizer), n_positions=128, n_embd=32, n_layer=2, n_head=2,
        bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id, initializer_range=0.3,
    )

    return GPT2LMHeadModel(config).eval()


@pytest.fixture(scope="session")
def tiny_dir(tiny_model, tokenizer, tmp_path_factory):
    """The tiny model and the real tokenizer saved like a hub model, for loading and fine-tuning tests."""
    path = tmp_path_factory.mktemp("tiny_gpt2")
    tiny_model.save_pretrained(path)
    tokenizer.save_pretrained(path)

    return str(path)


@pytest.fixture
def lm(tiny_model, tokenizer):
    from context_lm import ContextualLM

    return ContextualLM(tiny_model, tokenizer, max_length=64)
