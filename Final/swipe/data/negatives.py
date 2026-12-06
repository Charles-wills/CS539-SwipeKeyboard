"""The hard-negative pool for the decoder's ranking loss (model.ipynb, cell 20; paper Sec. 2.3)."""
import torch
from datasets import load_dataset

from ..utils.device import DEVICE, INDEX_DTYPE


class HardNegatives:
    """
        The hard-negative pool (paper, Sec. 2.3), as released in futo-org/swipe-negatives: for each target
        word, up to 128 words with similar swipe shapes, mined offline from SwipeALot trajectory embeddings
        and fixed for all of training. table [R, P] holds lexicon ids (-1 = empty slot) and row [V] maps a
        lexicon id to its table row; words without a pool map to row 0, which is empty. Negatives join the
        lexicon, so build this after every target word is in it and before lexicon.build().
    """
    def __init__(self, lexicon, word_ids, repo_id="futo-org/swipe-negatives", name="en_qwerty", size=128,
                 device=DEVICE):
        wanted = {lexicon.words[i] for i in word_ids}

        pool = load_dataset(repo_id, name, split="train").select_columns(["word", "negatives"])
        pool = pool.filter(lambda words: [w in wanted for w in words], input_columns="word", batched=True)

        table, rows = [[-1] * size], {}

        for batch in pool.iter(batch_size=1024):
            for word, candidates in zip(batch["word"], batch["negatives"]):
                target = lexicon.index[lexicon.normalize(word)]
                ids = [i for i in map(lexicon.add, candidates) if i is not None and i != target]
                ids = list(dict.fromkeys(ids))[:size]  # normalization can merge words

                rows[target] = len(table)
                table.append(ids + [-1] * (size - len(ids)))

        self.table = torch.tensor(table, dtype=INDEX_DTYPE, device=device)
        self.row = torch.zeros(len(lexicon.words), dtype=INDEX_DTYPE)
        self.row[list(rows)] = torch.tensor(list(rows.values()), dtype=INDEX_DTYPE)
        self.row = self.row.to(device)

    def all(self, word_ids):
        """The whole pool of each word: ids [B, P] and valid [B, P]; empty slots hold the word itself."""
        return self._fill(self.table[self.row[word_ids]], word_ids)

    def sample(self, word_ids, k):
        """k pool negatives per word, uniformly without replacement, as ids [B, k] and valid [B, k]."""
        negatives = self.table[self.row[word_ids]]
        keys = torch.rand(negatives.shape, device=negatives.device).masked_fill(negatives < 0, -1)
        pick = keys.topk(min(k, negatives.size(1)), dim=-1).indices

        return self._fill(negatives.gather(1, pick), word_ids)

    @staticmethod
    def _fill(negatives, word_ids):
        valid = negatives >= 0

        return torch.where(valid, negatives, word_ids.unsqueeze(-1)), valid
