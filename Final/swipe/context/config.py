"""
    Default configuration for the contextual language model, kept apart from the code that reads it.
    The values live in Final/configs/lm.toml (one table per dict below; P3/context_lm/config.py had them inline).
    Every function takes one of these dicts; copy one and change fields rather than editing the defaults,
    or override fields from the command line: `swipe ... --set lm.train.epochs=1`, or
    `python -m swipe.context --set train.epochs=1` (see __main__.py).
"""
from ..config import load_file

_LM = load_file("lm")

LM_CONFIG = _LM["model"]
DATA_CONFIG = _LM["data"]
LORA_CONFIG = _LM["lora"]
LM_TRAIN_CONFIG = _LM["train"]
EVAL_CONFIG = _LM["eval"]
RERANK_CONFIG = _LM["rerank"]
