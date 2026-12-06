"""The lexicon trie as tensors for batched beam search (model.ipynb, cell 20; paper Sec. 4.1)."""
import torch

from ..data.layout import BLANK
from ..utils.device import DEVICE, INDEX_DTYPE


class Trie:
    """
        Lexicon trie as tensors for batched beam search (paper, Sec. 4.1). Node 0 is the root and node
        `sentinel` (the last) stands for an empty beam. Per node: child [nodes, C] (sentinel where there is
        no edge), parent, label (the class on the edge into it), depth and word (lexicon id, -1 if none).
    """
    ROOT = 0

    def __init__(self, lexicon, word_ids, num_classes, device=DEVICE):
        children, parent, label, depth, word = [{}], [-1], [BLANK], [0], [-1]

        for i in word_ids:
            node = self.ROOT

            for c in lexicon.sequences[i]:
                if c not in children[node]:
                    children[node][c] = len(children)
                    children.append({})
                    parent.append(node)
                    label.append(c)
                    depth.append(depth[node] + 1)
                    word.append(-1)

                node = children[node][c]

            word[node] = i

        self.sentinel = len(children)
        self.words = len(word_ids)

        child = torch.full((self.sentinel + 1, num_classes), self.sentinel, dtype=INDEX_DTYPE)
        child[
            [n for n, edges in enumerate(children) for _ in edges],
            [c for edges in children for c in edges],
        ] = torch.tensor([m for edges in children for m in edges.values()], dtype=INDEX_DTYPE)

        def tensor(values, pad):
            return torch.tensor(values + [pad], dtype=INDEX_DTYPE, device=device)

        self.child = child.to(device)
        self.parent = tensor(parent, -2)  # matches no node, so empty beams never merge
        self.label = tensor(label, BLANK)
        self.depth = tensor(depth, 0)
        self.word = tensor(word, -1)
