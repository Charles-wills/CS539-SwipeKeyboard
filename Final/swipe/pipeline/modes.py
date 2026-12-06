"""
    The two swipe decoders of model.ipynb cells 30 and 35, as functions from stored encoder outputs to
    log-probabilities [B, T, K + 1], each with its Equation 3 scorer:

        encoder           the encoder's own log-emissions, scored with the Table 13 tune (BEAM_CONFIG["encoder_scoring"])
        encoder_decoder   the decoder's log-softmax, scored with the (γ, λ_f, β) the decoder learned
"""
import torch.nn.functional as F

from ..gesture.decoder import WordScorer
from ..utils.device import DEVICE

LABELS = {"encoder": "encoder", "encoder_decoder": "encoder + decoder"}


def encoder_mode(emissions, beam_config, device=DEVICE):
    return (
        lambda features: emissions(features)[..., :emissions.num_classes],
        WordScorer(*beam_config["encoder_scoring"]).to(device),
    )


def decoder_mode(emissions, decoder, scorer):
    return (
        lambda features: F.log_softmax(decoder(emissions(features)), dim=-1),
        scorer,
    )
