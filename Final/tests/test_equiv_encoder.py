"""The moved encoder against model.ipynb's: same parameters, keys, initialisation, outputs, loss and metrics."""
import pytest
import torch

from swipe.config import load_config
from swipe.data.augment import CoAugment
from swipe.data.layout import qwerty
from swipe.gesture.encoder import GestureEncoder, build_encoder
from swipe.gesture.losses import SwipeLoss
from swipe.gesture.training import evaluate
from swipe.search.greedy import greedy_decode

NOTEBOOK_PARAMETERS = 628_577  # model.ipynb cell 17's output


def model_config():
    return load_config()["encoder"]["model"]


def augment_config():
    config = dict(load_config()["encoder"]["augment"])
    config.pop("enabled")
    return config


def pair(nb, seed=0):
    torch.manual_seed(seed)
    ours = GestureEncoder(model_config())
    torch.manual_seed(seed)
    theirs = nb["GestureEncoder"](nb["CONFIG"])
    return ours, theirs


def batch(val_swipes, n=32):  # small: conv1d is slow on this CPU build (no MKLDNN)
    return next(val_swipes.head(n).batches(n))


def assert_same_state(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb)
    for key in sa:
        assert torch.equal(sa[key], sb[key]), key


def test_parameter_count(nb):
    ours, theirs = pair(nb)
    assert sum(p.numel() for p in ours.parameters()) == NOTEBOOK_PARAMETERS
    assert sum(p.numel() for p in theirs.parameters()) == NOTEBOOK_PARAMETERS


def test_same_seed_gives_same_initialisation_and_keys(nb):
    ours, theirs = pair(nb)
    assert_same_state(ours, theirs)
    assert isinstance(build_encoder(model_config()), GestureEncoder)


def test_existing_checkpoints_load_strict(encoder_state):
    from locations import CHECKPOINTS

    for name in ("encoder_best.pt", "encoder_last.pt"):
        state = torch.load(CHECKPOINTS / name, map_location="cpu")  # weights_only (torch's default)
        model = build_encoder(state["model_config"])
        model.load_state_dict(state["model"], strict=True)
        assert list(model.state_dict()) == list(state["model"])
        assert state["model_config"] == model_config()


def test_forward_and_loss_match(nb, encoder_state, val_swipes):
    ours, theirs = pair(nb)
    ours.load_state_dict(encoder_state["model"])
    theirs.load_state_dict(encoder_state["model"])
    x, targets, lengths = batch(val_swipes)
    keys, mask = qwerty().tensors("cpu")

    ours.eval(), theirs.eval()
    with torch.no_grad():
        assert torch.equal(ours(x, keys, mask), theirs(x, nb["QWERTY"].keys, nb["QWERTY"].mask))

    # training mode: dropout under the same seed, the loss terms and the gradients
    ours.train(), theirs.train()
    torch.manual_seed(1)
    a = ours(x, keys, mask)
    ctc_a, emit_a = SwipeLoss().terms(a, targets, lengths)
    (ctc_a + 0.05 * emit_a).backward()
    torch.manual_seed(1)
    b = theirs(x, keys, mask)
    ctc_b, emit_b = nb["SwipeLoss"]().terms(b, targets, lengths)
    (ctc_b + 0.05 * emit_b).backward()

    assert torch.equal(a, b) and torch.equal(ctc_a, ctc_b) and torch.equal(emit_a, emit_b)
    for (name, p), q in zip(ours.named_parameters(), theirs.parameters()):
        assert torch.equal(p.grad, q.grad), name


def test_coaugment_matches(nb, val_swipes):
    x, targets, lengths = batch(val_swipes, 256)
    keys, mask = qwerty().tensors("cpu")
    b = x.size(0)
    args = (x, keys.expand(b, -1, -1), mask.expand(b, -1), targets, lengths)

    torch.manual_seed(3)
    ours = CoAugment(**augment_config())(*args)
    torch.manual_seed(3)
    theirs = nb["CoAugment"](**nb["AUGMENT_CONFIG"])(*args)

    for a, c in zip(ours, theirs):
        assert torch.equal(a, c)


def test_greedy_decode_and_evaluate_match(nb, encoder_state, val_swipes):
    ours, theirs = pair(nb)
    ours.load_state_dict(encoder_state["model"])
    theirs.load_state_dict(encoder_state["model"])
    data = val_swipes.head(128)

    with torch.no_grad():
        log_probs = ours.eval()(data.x, *qwerty().tensors("cpu"))
    for a, c in zip(greedy_decode(log_probs), nb["greedy_decode"](log_probs)):
        assert torch.equal(a, c)

    m_ours = evaluate(ours, data, qwerty(), SwipeLoss(), 64)
    m_theirs = nb["evaluate"](theirs, data, nb["QWERTY"], nb["SwipeLoss"](), 64)
    assert m_ours == m_theirs


@pytest.mark.slow
def test_checkpoint_reproduces_its_logged_validation_metrics(encoder_state):
    """
        The epoch-1 checkpoint, evaluated by the moved code on all 52,779 validation swipes, gives the metrics its
        training run logged. Runs in a subprocess on the default device (MPS here, as in training): the CPU build
        used for the other tests has no MKLDNN and would take most of an hour.
    """
    import json
    import os
    import subprocess
    import sys

    script = (
        "import json, torch\n"
        "from swipe.config import load_config\n"
        "from swipe.data.layout import qwerty\n"
        "from swipe.gesture.losses import SwipeLoss\n"
        "from swipe.gesture.training import evaluate\n"
        "from swipe.pipeline.checkpoints import find_encoder, load_encoder\n"
        "from swipe.steps.common import load_swipes\n"
        "from swipe.utils.device import DEVICE\n"
        "config = load_config()\n"
        "model = load_encoder(find_encoder(config))\n"
        "val = load_swipes(config, ('val',))['val'].to(DEVICE)\n"
        "print(json.dumps(evaluate(model, val, qwerty(), SwipeLoss(), 4096)))\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "SWIPE_DEVICE"}
    out = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True)
    metrics = json.loads(out.stdout.strip().splitlines()[-1])
    logged = encoder_state["history"][-1]

    assert metrics["ctc"] == pytest.approx(logged["ctc"], abs=2e-3)
    assert metrics["greedy_acc"] == pytest.approx(logged["greedy_acc"], abs=2e-3)
