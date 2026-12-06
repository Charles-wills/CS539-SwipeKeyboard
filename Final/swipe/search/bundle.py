"""
    The decoding vocabulary, built once in model.ipynb cell 27's order and shared by every step and experiment:

    1. the lexicon from the AOSP wordlist (paper, Sec. 4.1);
    2. every split's target words added to it (their lexicon ids, per swipe);
    3. the trie over the wordlist extended with the validation and test targets (Sec. 4.1);
    4. the hard negatives of every target word, which join the lexicon (Sec. 2.3); then lexicon.build().

    Cells 27 and 35 built this twice with different ids; here there is one bundle. Step 4 must follow step 2:
    HardNegatives sizes its row map to the lexicon at construction, so a word added afterwards has no row.
    The result is cached to `lexicon_dir` (one file per set of inputs), and rebuilt only when that file is missing.
"""
import hashlib
import json
import os
import time

import torch

from ..data.layout import qwerty
from ..utils.device import DEVICE
from .lexicon import Lexicon, load_aosp_wordlist
from .trie import Trie

CACHE_VERSION = 1


class Bundle:
    """lexicon (built), trie, negatives (HardNegatives or None), word_ids {split: [N]}, wordlist {word: f}."""
    def __init__(self, lexicon, trie, negatives, word_ids, wordlist, wordlist_ids):
        self.lexicon = lexicon
        self.trie = trie
        self.negatives = negatives
        self.word_ids = word_ids
        self.wordlist = wordlist
        self.wordlist_ids = wordlist_ids

    def describe(self):
        pooled = ""
        if self.negatives is not None:
            pooled = f", pools for {self.negatives.table.size(0) - 1:,} words"

        return (f"lexicon {len(self.lexicon.words):,} words ({len(self.wordlist_ids):,} from the wordlist), "
                f"trie {self.trie.words:,} words / {self.trie.sentinel:,} nodes{pooled}")


def _key(splits, config, negatives):
    sizes = {name: [int(len(data)), hashlib.sha1(data.targets.cpu().numpy().tobytes()).hexdigest()[:12]]
             for name, data in splits.items()}
    parts = {"version": CACHE_VERSION, "sizes": sizes, "lexicon": config["search"]["lexicon"],
             "wordlist": str(config["paths"]["wordlist"]), "negatives": negatives}

    return hashlib.sha1(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def build_bundle(splits, config, layout=None, negatives=True, cache_dir=None, device=DEVICE, verbose=True):
    """
        splits: {name: SwipeTensors} with any of train / val / test (the trie adds the val and test targets).
        negatives=False skips the hard-negative pool (it is only needed to train or validate the decoder).
    """
    from ..config import repo_path

    layout = layout or qwerty()
    lexicon_config = config["search"]["lexicon"]
    path = None

    if cache_dir is not None:
        path = os.path.join(cache_dir, f"bundle_{_key(splits, config, negatives)}.pt")

        if os.path.exists(path):
            bundle = load_bundle(path, layout, device)
            if verbose:
                print(f"{bundle.describe()} (cached: {path})")
            return bundle

    started = time.time()
    wordlist = load_aosp_wordlist(str(repo_path(config["paths"]["wordlist"])), url=lexicon_config["wordlist_url"])

    # the lexicon (Sec. 4.1), the dataset's target words and their hard negatives (Sec. 2.3)
    lexicon = Lexicon(layout, wordlist)
    wordlist_ids = lexicon.add_wordlist()
    word_ids = {name: lexicon.word_ids(data) for name, data in splits.items()}

    # beam search runs over the wordlist extended with the evaluation targets (Sec. 4.1)
    eval_ids = [word_ids[name] for name in ("val", "test") if name in word_ids]
    if lexicon_config["trie_includes_eval_targets"] and eval_ids:
        trie_ids = sorted(set(wordlist_ids) | set(torch.cat(eval_ids).unique().tolist()))
    else:
        trie_ids = sorted(set(wordlist_ids))
    trie = Trie(lexicon, trie_ids, num_classes=1 + len(layout.letters), device=device)

    pool = None
    if negatives:
        from ..data.negatives import HardNegatives

        pool = HardNegatives(lexicon, torch.cat(list(word_ids.values())).unique().tolist(),
                             repo_id=lexicon_config["negatives_repo"], name=lexicon_config["negatives_name"],
                             size=lexicon_config["negatives_size"], device=device)

    lexicon.build(device=device)
    bundle = Bundle(lexicon, trie, pool, word_ids, wordlist, wordlist_ids)

    if verbose:
        print(f"{bundle.describe()} (built in {time.time() - started:.0f}s)")

    if path is not None:
        save_bundle(bundle, path)

    return bundle


def save_bundle(bundle, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lexicon, trie, negatives = bundle.lexicon, bundle.trie, bundle.negatives

    state = {
        "words": lexicon.words, "sequences": lexicon.sequences, "frequencies": lexicon.frequencies,
        "max_frames": lexicon.max_frames,
        "trie": {name: getattr(trie, name).cpu() for name in ("child", "parent", "label", "depth", "word")},
        "trie_words": trie.words,
        "negatives": None if negatives is None else {"table": negatives.table.cpu(), "row": negatives.row.cpu()},
        "word_ids": {name: ids.cpu() for name, ids in bundle.word_ids.items()},
        "wordlist": bundle.wordlist, "wordlist_ids": bundle.wordlist_ids,
    }
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_bundle(path, layout=None, device=DEVICE):
    from ..data.negatives import HardNegatives

    layout = layout or qwerty()
    state = torch.load(path, weights_only=False)

    lexicon = Lexicon(layout, {}, max_frames=state["max_frames"])
    lexicon.frequencies = state["frequencies"]
    lexicon.words, lexicon.sequences = state["words"], state["sequences"]
    lexicon.index = {word: i for i, word in enumerate(lexicon.words)}
    lexicon.build(device=device)

    trie = Trie.__new__(Trie)
    for name, value in state["trie"].items():
        setattr(trie, name, value.to(device))
    trie.sentinel = trie.child.size(0) - 1
    trie.words = state["trie_words"]

    negatives = None
    if state["negatives"] is not None:
        negatives = HardNegatives.__new__(HardNegatives)
        negatives.table = state["negatives"]["table"].to(device)
        negatives.row = state["negatives"]["row"].to(device)

    return Bundle(lexicon, trie, negatives, state["word_ids"], state["wordlist"], state["wordlist_ids"])
