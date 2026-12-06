"""
    Shared fixtures. Tests run on the CPU and offline (everything they need is in the Hugging Face cache and the
    repository's cache/ and checkpoints/), so the moved code can be compared bit for bit with the notebook's.
"""
import os

os.environ["SWIPE_DEVICE"] = "cpu"          # before swipe is imported: swipe.utils.device reads it once
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pytest
import torch

from locations import CACHE, CHECKPOINTS, LM_CHECKPOINT, NOTEBOOK, P3_CONTEXT_LM


def need(*paths):
    missing = [str(p) for p in paths if not os.path.exists(p)]
    if missing:
        pytest.skip(f"needs {', '.join(missing)}")


@pytest.fixture(scope="session")
def nb():
    """The notebook's own definitions (the reference implementation), executed on the CPU."""
    need(NOTEBOOK)
    from notebook_ref import load_notebook

    return load_notebook(NOTEBOOK)


@pytest.fixture(scope="session")
def p3_context_lm():
    """P3/context_lm imported as the package p3_context_lm (no sys.path change, no bytecode written into P3)."""
    need(P3_CONTEXT_LM)
    from notebook_ref import import_p3_context_lm

    return import_p3_context_lm(P3_CONTEXT_LM)


@pytest.fixture(scope="session")
def encoder_state():
    need(CHECKPOINTS / "encoder_best.pt")
    return torch.load(CHECKPOINTS / "encoder_best.pt", map_location="cpu")


@pytest.fixture(scope="session")
def val_swipes():
    need(CACHE / "swipe1_val.pt")
    from swipe.data.swipes import SwipeTensors

    return SwipeTensors.load(str(CACHE / "swipe1_val.pt"))


@pytest.fixture(scope="session")
def val_split():
    """The raw Swipe-1 validation split from the Hugging Face cache."""
    from swipe.data.dataset import load_splits

    try:
        return load_splits(names=("val",))["val"]
    except Exception as error:  # not downloaded yet
        pytest.skip(f"Swipe-1 is not in the Hugging Face cache: {error}")


@pytest.fixture(scope="session")
def wordlist():
    need(CACHE / "en_wordlist.combined.gz")
    from swipe.search.lexicon import load_aosp_wordlist

    return load_aosp_wordlist(str(CACHE / "en_wordlist.combined.gz"))
