"""Where the tests find the repository's data, checkpoints and the reference implementation."""
from swipe.config import REPO_ROOT

CACHE = REPO_ROOT / "cache"
CHECKPOINTS = REPO_ROOT / "checkpoints"
NOTEBOOK = REPO_ROOT / "P3" / "model.ipynb"
P3_CONTEXT_LM = REPO_ROOT / "P3" / "context_lm"
LM_CHECKPOINT = CHECKPOINTS / "context_lm" / "checkpoint-5639"


def need(*paths):
    """Skips the calling test unless every path exists."""
    import os

    import pytest

    missing = [str(p) for p in paths if not os.path.exists(p)]
    if missing:
        pytest.skip(f"needs {', '.join(missing)}")
