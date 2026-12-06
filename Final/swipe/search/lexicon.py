"""The deployment wordlist and the lexicon of CTC targets (model.ipynb, cell 20; paper Sec. 4.1)."""
import gzip
import os
import ssl
import urllib.request

import certifi
import torch

from ..data.layout import BLANK
from ..data.swipes import T_OUT
from ..utils.device import DEVICE, DTYPE, INDEX_DTYPE


AOSP_WORDLIST_URL = (
    "https://raw.githubusercontent.com/futo-org/android-keyboard/master/dictionaries/en_wordlist.combined.gz"
)


def load_aosp_wordlist(path, url=AOSP_WORDLIST_URL):
    """
        The deployment lexicon (paper, Sec. 4.1): an AOSP-format wordlist as {word: f}, where f is the
        0-255 frequency field round(255 · (log10 f_raw − log_min) / log_range). Downloaded once to `path`.
    """
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        # certifi's CA bundle: python.org builds of Python ship without one
        context = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(url, context=context) as response, open(path + ".tmp", "wb") as f:
            f.write(response.read())

        os.replace(path + ".tmp", path)

    wordlist = {}

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.startswith(" word="):  # skips the header and the indented shortcut lines
                continue

            fields = dict(field.split("=", 1) for field in line.strip().split(",") if "=" in field)

            if fields.get("not_a_word") != "true":
                wordlist[fields["word"]] = int(fields["f"])

    return wordlist


class Lexicon:
    """
        Every word the decoder scores, encoded once as CTC targets on one layout. Words are normalized
        like prepare_swipe's targets (lower case, swipeable characters only) and must pass its filters.
        After build(): targets [V, max_frames] (0-padded), lengths [V] and freq [V], the AOSP frequency
        field that Equation 3 reads as log f_w (0 for words outside the wordlist).
    """
    def __init__(self, layout, wordlist, max_frames=T_OUT):
        self.layout = layout
        self.max_frames = max_frames
        self.words, self.sequences, self.index = [], [], {}
        self.frequencies = {}

        for word, f in wordlist.items():
            word = self.normalize(word)
            self.frequencies[word] = max(f, self.frequencies.get(word, 0))

    def normalize(self, word):
        return "".join(c for c in word.lower() if c in self.layout.char_to_idx)

    def add(self, word):
        """Lexicon id of a word, adding it if new; None if it fails prepare_swipe's target filters."""
        word = self.normalize(word)

        if word not in self.index:
            sequence = [self.layout.char_to_idx[c] for c in word]
            repeats = sum(a == b for a, b in zip(sequence, sequence[1:]))

            if len(sequence) < 2 or len(sequence) + repeats > self.max_frames:
                return None

            self.index[word] = len(self.words)
            self.words.append(word)
            self.sequences.append(sequence)

        return self.index[word]

    def add_wordlist(self):
        """Lexicon ids of the wordlist entries usable on this layout."""
        return sorted({i for i in map(self.add, self.frequencies) if i is not None})

    def word_ids(self, data):
        """Lexicon id of each swipe's target word in a SwipeTensors split: [N]."""
        rows, inverse = torch.unique(data.targets.cpu(), dim=0, return_inverse=True)
        words = ["".join(self.layout.letters[c - 1] for c in row[row != BLANK].tolist()) for row in rows]

        return torch.tensor([self.add(word) for word in words], dtype=INDEX_DTYPE)[inverse]

    def build(self, device=DEVICE):
        """Tensors for every word added so far: call once all words are in."""
        self.targets = torch.tensor(
            [sequence + [BLANK] * (self.max_frames - len(sequence)) for sequence in self.sequences],
            dtype=INDEX_DTYPE, device=device,
        )
        self.lengths = torch.tensor([len(s) for s in self.sequences], dtype=INDEX_DTYPE, device=device)
        self.freq = torch.tensor([self.frequencies.get(w, 0) for w in self.words], dtype=DTYPE, device=device)

        return self
