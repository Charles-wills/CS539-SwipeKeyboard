"""
    Beam candidates with their sentence context, as context-LM candidate sets (model.ipynb, cell 35).
"""
import torch

from ..search.beam import beam_search


def default_beam_config():
    from ..config import load_config

    return load_config()["search"]["beam"]


def wordlist_spellings(wordlist, lexicon):
    """The spellings a lexicon word stands for ("dont" -> "don't"), from the wordlist only: never the test text."""
    spellings = {}
    for surface in wordlist:
        spellings.setdefault(lexicon.normalize(surface), set()).add(surface)

    return spellings


def sentence_contexts(hf_split, rows):
    """Each kept swipe's sentence context: the words before it (word_idx indexes sentence.split())."""
    meta = hf_split.select_columns(["word", "sentence", "word_idx"]).select(rows)

    return [" ".join(s.split()[:i]) for s, i in zip(meta["sentence"], meta["word_idx"])], list(meta["word"])


@torch.no_grad()
def export_candidate_sets(encoded_split, contexts, decode, word_scorer, lexicon, trie, spellings, top_k, config=None):
    """
        Each swipe's top_k beam candidates (lexicon words, best first) and their Equation 3 scores, with its
        sentence context, target word and the wordlist spellings of each candidate, as context_lm candidate sets.
    """
    config = config or default_beam_config()
    sets = []

    for start, (features, _, _, word_ids) in zip(range(0, len(encoded_split), config["batch_size"]),
                                                 encoded_split.batches(config["batch_size"])):
        words, scores = beam_search(
            decode(features), trie, lexicon, word_scorer,
            beam_width=config["beam_width"], prune_gamma=config["prune_gamma"], prune_beta=config["prune_beta"],
            top_k=top_k,
        )

        for k, (row, row_scores, target) in enumerate(zip(words.tolist(), scores.tolist(), word_ids.tolist())):
            found = [(lexicon.words[w], s) for w, s in zip(row, row_scores) if w >= 0]
            sets.append({
                "context": contexts[start + k],
                "candidates": [w for w, _ in found],
                "swipe_scores": [s for _, s in found],
                "target": lexicon.words[target],
                "spellings": [sorted(spellings.get(w, ())) for w, _ in found],
            })

    return sets
