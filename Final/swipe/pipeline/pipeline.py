"""
    One swipe plus the words before it -> ranked words: the end-to-end system.

        trajectory -> resample_points (the training preprocessing) -> encoder -> [decoder] -> trie beam search
        (Equation 3) -> top-k candidates -> DistilGPT2 log P(w | context) -> S(w) = α log P_swipe + (1 − α) log P_LM

    SwipePipeline.load() loads whatever has been trained (see checkpoints.py) and falls back where something is
    missing, saying so in .status: no decoder -> encoder-only beam search with the Table 13 scoring; no LM -> swipe
    scores only (α = 1); an untuned α -> the config's α, labelled untuned.
"""
from dataclasses import dataclass

import torch

from ..context.scoring import candidate_log_probs, combined_scores, lm_scores
from ..data.encoded import EncodedSwipes
from ..data.layout import qwerty
from ..data.swipes import T_IN, SwipeTensors, resample_points
from ..gesture.decoder import EncoderEmissions
from ..search.beam import beam_search
from ..utils.device import DEVICE, INDEX_DTYPE
from . import checkpoints as ckpt
from .candidates import wordlist_spellings
from .modes import LABELS, decoder_mode, encoder_mode


@dataclass
class Candidate:
    word: str            # lexicon form (lower case a-z)
    display: str         # the wordlist's most frequent spelling ("dont" -> "don't")
    swipe_score: float   # Equation 3 beam score
    swipe_logp: float    # log P_swipe(w | x): the beam scores log-softmaxed over the candidates
    lm_logp: float       # log P_LM(w | context), or nan without an LM
    combined: float      # S(w)


@dataclass
class Decoded:
    candidates: list     # [Candidate], best first by S(w)
    trajectory: torch.Tensor  # xy [2, T_IN]: what the encoder saw
    alpha: float
    context: str


class SwipePipeline:
    def __init__(self, config, layout, encoder, bundle, decode, scorer, mode, lm=None, alpha=1.0, status=None,
                 spellings=None, device=DEVICE):
        self.config = config
        self.layout = layout
        self.encoder = encoder
        self.bundle = bundle
        self.decode_features = decode
        self.scorer = scorer
        self.mode = mode
        self.lm = lm
        self.alpha = alpha if lm is not None else 1.0
        self.status = status or {}
        self.spellings = spellings or {}
        self.device = device

    # ----------------------------------------------------------------------------------------------- loading
    @classmethod
    def load(cls, config, use_decoder=True, use_lm=True, device=DEVICE, verbose=True):
        from ..steps.common import bundle as shared_bundle
        from ..steps.common import eval_splits_config, load_swipes

        layout = qwerty()
        status = {}

        found_encoder = ckpt.find_encoder(config)
        if found_encoder is None:
            raise FileNotFoundError("no encoder checkpoint: train one with `swipe train-encoder`")
        encoder = ckpt.load_encoder(found_encoder, device)
        status["encoder"] = found_encoder.label

        beam = config["search"]["beam"]
        emissions = EncoderEmissions(layout, encoder.config["KeyboardHead"]["spatial_resolution"]).to(device)

        found_decoder = ckpt.find_decoder(config) if use_decoder else None
        if found_decoder is not None:
            decoder, scorer = ckpt.load_decoder(found_decoder, device)
            decode, scorer = decoder_mode(emissions, decoder, scorer)
            mode = "encoder_decoder"
            status["decoder"] = found_decoder.label
        else:
            decode, scorer = encoder_mode(emissions, beam, device)
            mode = "encoder"
            status["decoder"] = ("not trained: encoder-only beam search with the Table 13 scoring" if use_decoder
                                 else "off: encoder-only beam search")

        # the evaluation lexicon (wordlist + validation and test targets, Sec. 4.1), as every experiment uses it
        swipes = load_swipes(eval_splits_config(config), ("val", "test"))
        bundle = shared_bundle(config, swipes, negatives=False, device=device, verbose=verbose)
        del swipes
        spellings = wordlist_spellings(bundle.wordlist, bundle.lexicon)

        lm, alpha = None, 1.0
        found_lm = ckpt.find_lm(config) if use_lm else None
        if found_lm is not None:
            lm = ckpt.load_lm(found_lm, config)
            alpha, status["alpha"] = ckpt.find_alpha(config, mode, found_encoder, found_decoder, found_lm)
            status["lm"] = found_lm.label
        else:
            status["lm"] = "not trained: swipe scores only (α = 1)" if use_lm else "off: swipe scores only (α = 1)"
            status["alpha"] = "α = 1 (no LM)"

        status["mode"] = LABELS[mode]
        pipeline = cls(config, layout, encoder, bundle, decode, scorer, mode, lm, alpha, status, spellings, device)

        if verbose:
            for key, value in status.items():
                print(f"  {key:>8}: {value}")

        return pipeline

    # ---------------------------------------------------------------------------------------------- decoding
    def display(self, word):
        forms = self.spellings.get(word)
        if not forms:
            return word
        return max(sorted(forms), key=lambda form: self.bundle.wordlist.get(form, 0))

    def features(self, xy):
        """Stored-encoder-output form of one trajectory, exactly as EncodedSwipes.encode computes it offline."""
        # on the CPU like the cached splits: encode() moves each batch to the device
        swipes = SwipeTensors(xy.cpu().unsqueeze(0), torch.zeros((1, 1), dtype=torch.uint8),
                              torch.ones(1, dtype=torch.uint8))
        encoded = EncodedSwipes.encode(self.encoder, swipes, torch.zeros(1, dtype=INDEX_DTYPE), 1, device=self.device)
        features, _, _, _ = next(encoded.batches(1))

        return features

    @torch.no_grad()
    def decode(self, trajectory, context="", top_k=None):
        """
            trajectory: points [{"x", "y", "t"}] in the dataset frame (x, y in [0, 1] of the keyboard canvas, t in
            milliseconds) or an already resampled xy [2, T_IN]. context: the words before this one ("" at the start of
            a sentence). Returns a Decoded whose candidates are best first by S(w).
        """
        if isinstance(trajectory, torch.Tensor):
            xy = trajectory.to(torch.float32)
        else:
            xy = resample_points(trajectory)
            if xy is None:
                raise ValueError("the swipe needs at least two points at two different times")
        if xy.shape != (2, T_IN):
            raise ValueError(f"expected xy [2, {T_IN}], got {tuple(xy.shape)}")

        rerank = self.config["lm"]["rerank"]
        k = max(top_k or rerank["top_k"], 1)
        beam = self.config["search"]["beam"]

        log_probs = self.decode_features(self.features(xy))
        ids, scores = beam_search(log_probs, self.bundle.trie, self.bundle.lexicon, self.scorer,
                                  beam_width=beam["beam_width"], prune_gamma=beam["prune_gamma"],
                                  prune_beta=beam["prune_beta"], top_k=max(k, rerank["top_k"]))

        found = [(self.bundle.lexicon.words[i], s) for i, s in zip(ids[0].tolist(), scores[0].tolist()) if i >= 0]
        if not found:
            return Decoded([], xy, self.alpha, context)

        words = [w for w, _ in found]
        swipe = torch.tensor([s for _, s in found])
        swipe_logp = candidate_log_probs(swipe)

        if self.lm is not None:
            candidate_set = {"context": context, "candidates": words, "swipe_scores": swipe.tolist(),
                             "spellings": [sorted(self.spellings.get(w, ())) for w in words]}
            lm_logp = lm_scores(self.lm, [candidate_set], rerank)[0]
            combined = combined_scores(swipe_logp, lm_logp, self.alpha)
        else:
            lm_logp = torch.full_like(swipe_logp, float("nan"))
            combined = swipe_logp.clone()

        order = combined.argsort(descending=True, stable=True).tolist()[:k]
        candidates = [Candidate(words[i], self.display(words[i]), swipe[i].item(), swipe_logp[i].item(),
                                lm_logp[i].item(), combined[i].item()) for i in order]

        return Decoded(candidates, xy, self.alpha, context)
