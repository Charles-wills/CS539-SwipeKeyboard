"""Trie-constrained CTC prefix beam search and its top-k accuracy (model.ipynb, cell 25; paper Sec. 4.1, Eq. 3)."""
import math

import torch

from ..data.layout import BLANK
from ..utils.device import DEVICE, DTYPE, INDEX_DTYPE


@torch.no_grad()
def beam_search(log_probs, trie, lexicon, scorer, beam_width, prune_gamma, prune_beta, top_k):
    """
        Trie-constrained CTC prefix beam search (paper, Sec. 4.1), batched over swipes. Each beam is a trie
        node with the log-probabilities of its prefix ending in blank and in its last character. Beams are
        pruned by s_prune = s_ctc / max(d, 1)^γp + βp·d at depth d; after the last frame, the beams that end
        a word are ranked by Equation 3.
        log_probs [B, T, C] -> lexicon ids [B, top_k] (-1 where fewer words survive) and their scores
    """
    b, frames, classes = log_probs.shape
    device = log_probs.device
    rows = torch.arange(b, device=device).unsqueeze(-1).expand(b, beam_width)
    class_ids = torch.arange(classes, device=device)

    node = torch.full((b, beam_width), trie.sentinel, dtype=INDEX_DTYPE, device=device)
    node[:, 0] = trie.ROOT
    ends_blank = torch.full((b, beam_width), -math.inf, dtype=DTYPE, device=device)
    ends_blank[:, 0] = 0
    ends_label = torch.full_like(ends_blank, -math.inf)

    for t in range(frames):
        lp = log_probs[:, t].to(DTYPE)                                     # [B, C]
        total = torch.logaddexp(ends_blank, ends_label)
        last = trie.label[node]                                            # [B, W]

        # stay on the node: emit blank, or repeat its last character
        stay_blank = total + lp[:, BLANK].unsqueeze(-1)
        stay_label = ends_label + lp.gather(1, last)

        # move to a child: repeating the last character needs a blank in between
        child = trie.child[node]                                           # [B, W, C]
        start = torch.where(class_ids == last.unsqueeze(-1), ends_blank.unsqueeze(-1), total.unsqueeze(-1))
        move = (start + lp.unsqueeze(1)).masked_fill(child == trie.sentinel, -math.inf).flatten(1)
        child = child.flatten(1)                                           # [B, W·C]

        # a move into a node already on the beam joins that beam rather than competing with it
        joins = trie.parent[node].unsqueeze(-1) == node.unsqueeze(1)       # [B, W, W]: beam v is w's parent
        has_parent = joins.any(dim=-1)
        source = joins.to(DTYPE).argmax(dim=-1) * classes + last           # the move into beam w
        stay_label = torch.where(has_parent, torch.logaddexp(stay_label, move.gather(1, source)), stay_label)
        move[rows[has_parent], source[has_parent]] = -math.inf

        candidates = torch.cat([node, child], dim=1)
        candidate_blank = torch.cat([stay_blank, torch.full_like(move, -math.inf)], dim=1)
        candidate_label = torch.cat([stay_label, move], dim=1)

        depth = trie.depth[candidates].to(DTYPE)
        prune = (
            torch.logaddexp(candidate_blank, candidate_label) / depth.clamp(min=1).pow(prune_gamma)
            + prune_beta * depth
        )
        keep = prune.topk(beam_width, dim=1).indices

        ends_blank = candidate_blank.gather(1, keep)
        ends_label = candidate_label.gather(1, keep)
        node = torch.where(
            torch.isfinite(torch.logaddexp(ends_blank, ends_label)), candidates.gather(1, keep), trie.sentinel
        )

    word = trie.word[node]
    nll = -torch.logaddexp(ends_blank, ends_label)
    score = scorer(nll, trie.depth[node], lexicon.freq[word.clamp(min=0)]).masked_fill(word < 0, -math.inf)

    top = score.topk(min(top_k, beam_width), dim=1)
    words = word.gather(1, top.indices).masked_fill(~torch.isfinite(top.values), -1)

    return words, top.values


@torch.no_grad()
def beam_accuracy(decode, data, trie, lexicon, scorer, config, ks=(1, 3, 10)):
    """
        Top-k word accuracy of trie beam search (paper, Tables 2-3).
        decode maps a batch of stored encoder outputs to log-probabilities [B, T, K + 1].
    """
    hits = torch.zeros(len(ks), dtype=DTYPE, device=DEVICE)

    for features, _, _, word_ids in data.batches(config["batch_size"]):
        words, _ = beam_search(
            decode(features), trie, lexicon, scorer,
            beam_width=config["beam_width"],
            prune_gamma=config["prune_gamma"],
            prune_beta=config["prune_beta"],
            top_k=max(ks),
        )
        found = words == word_ids.unsqueeze(-1)
        hits += torch.stack([found[:, :k].any(dim=-1).sum() for k in ks]).to(DTYPE)

    return {f"top-{k}": h / len(data) for k, h in zip(ks, hits.tolist())}
