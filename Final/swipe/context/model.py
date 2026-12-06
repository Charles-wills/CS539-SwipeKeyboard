"""
    DistilGPT2 as a contextual next-word model, independent of the swipe trajectory model.

    A context is the text that precedes a word in its sentence ("" at the start of a sentence). It is
    encoded as BOS + its words' tokens, exactly as training encodes sentences (data.word_token_ids), and a
    candidate word w = (t_1 .. t_m) after it is scored as

        log P(w | c) = Σ_j log P(t_j | c, t_<j)                     (+ log P(boundary | c, w) if end_of_word)

    Scoring encodes each sentence-like context once and reuses its keys and values for every candidate:
    contexts that are word-prefixes of one another (the contexts of one sentence's words) share a single
    forward pass, and each candidate then costs a forward over its own few tokens only.
"""
import inspect
import json
import os
from collections import defaultdict

import torch
import torch.nn.functional as F

from .config import LM_CONFIG
from .data import word_token_ids

APOSTROPHES = "'’"


def resolve_device(name="auto"):
    """cuda > mps > cpu for "auto"; a named device that is not available falls back to the CPU."""
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }

    if name == "auto":
        name = next(n for n in ("cuda", "mps", "cpu") if available[n])
    elif not available.get(torch.device(name).type, False):
        print(f"{name} is not available: using the CPU")
        name = "cpu"

    return torch.device(name)


def load_model(path_or_name=LM_CONFIG["model_name"], device="auto", merge_lora=True):
    """
        (model, tokenizer) from a hub name, a full model directory, or a directory written by train.fine_tune.
        A LoRA adapter is loaded onto its base model and, with merge_lora, merged into it in place, so only
        one copy of the weights is ever in memory.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = resolve_device(device) if isinstance(device, str) else device
    adapter = os.path.isdir(path_or_name) and os.path.exists(os.path.join(path_or_name, "adapter_config.json"))

    if adapter:
        from peft import PeftModel

        with open(os.path.join(path_or_name, "adapter_config.json")) as f:
            base_name = json.load(f)["base_model_name_or_path"]

        model = AutoModelForCausalLM.from_pretrained(base_name, dtype=torch.float32)
        model = PeftModel.from_pretrained(model, path_or_name)

        if merge_lora:
            model = model.merge_and_unload()
    else:
        model = AutoModelForCausalLM.from_pretrained(path_or_name, dtype=torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(path_or_name)

    return model.to(device).eval(), tokenizer


def _cache_layers(cache):
    """Per-layer (keys, values) [B, heads, L, head_dim] of a transformers cache, across cache API versions."""
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    if hasattr(cache, "key_cache"):
        return list(zip(cache.key_cache, cache.value_cache))

    return [(k, v) for k, v in cache]


class ContextualLM:
    """
        Next-token distributions and whole-word log-probabilities given a preceding sentence context.
        Wraps any Hugging Face causal LM whose base model takes position_ids and a cache (GPT-2 does).
    """
    def __init__(self, model, tokenizer, max_length=LM_CONFIG["max_length"]):
        if hasattr(model, "get_base_model"):  # an unmerged peft model: LoRA layers are inside its base model
            model = model.get_base_model()

        self.model = model.eval()
        self.body = model.base_model                  # the transformer stack, without the LM head
        self.head = model.get_output_embeddings()     # hidden state -> vocabulary logits
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.bos = tokenizer.bos_token_id
        self.eos = tokenizer.eos_token_id
        self.vocab_size = self.head.weight.size(0)
        self._masks = None

        parameters = inspect.signature(self.body.forward).parameters
        self._cache_arg = "cache" if "cache" in parameters else "past_key_values"

    @classmethod
    def from_pretrained(cls, path_or_name=LM_CONFIG["model_name"], max_length=LM_CONFIG["max_length"],
                        device=LM_CONFIG["device"], merge_lora=True):
        return cls(*load_model(path_or_name, device, merge_lora), max_length=max_length)

    @property
    def device(self):
        return self.head.weight.device

    # ---------------------------------------------------------------------------------------------- vocabulary

    @property
    def masks(self):
        """
            Boolean [V] token classes, from each token's decoded text:
            word_start: a space then a letter or digit, so it opens a new word after other words;
            initial: a letter or digit first, so it can open the first word of a sentence;
            continuation: a letter, digit or apostrophe first with no space, so it extends the current word.
            Anything else (a space before punctuation, punctuation, EOS) ends the current word.
        """
        if self._masks is None:
            texts = self.tokenizer.batch_decode([[i] for i in range(len(self.tokenizer))])
            texts += [""] * (self.vocab_size - len(texts))

            def mask(test):
                return torch.tensor([test(t) for t in texts], dtype=torch.bool, device=self.device)

            self._masks = {
                "word_start": mask(lambda t: len(t) > 1 and t[0] == " " and t[1].isalnum()),
                "initial": mask(lambda t: t[:1].isalnum()),
                "continuation": mask(lambda t: t[:1].isalnum() or t[:1] in APOSTROPHES),
            }
            self._masks["continuation"][self.eos] = False
            self._masks["initial"][self.eos] = False

        return self._masks

    # ------------------------------------------------------------------------------------------------ encoding

    def _words(self, text):
        return text.split()

    def encode_word(self, word, sentence_start):
        return word_token_ids(self.tokenizer, [word.strip()], sentence_start)[0]

    def _plan(self, contexts, budget):
        """
            Groups contexts into host sequences: a context whose words are a prefix of a longer context is
            read off that context's forward pass. Returns hosts (token id lists) and, per context, its
            (host index, token length). A context longer than max_length - budget tokens keeps only its
            last tokens and gets a host of its own.
        """
        unique = sorted({tuple(self._words(c)) for c in contexts}, key=lambda words: (-len(words), words))
        limit = self.max_length - budget
        hosts, place = [], {}

        for words in unique:
            if words in place:
                continue

            pieces = word_token_ids(self.tokenizer, list(words), sentence_start=True)
            ids = [self.bos] + [t for p in pieces for t in p]

            if len(ids) > limit:
                place[words] = (len(hosts), limit)
                hosts.append(ids[-limit:])
                continue

            host, length = len(hosts), 1
            hosts.append(ids)

            for i in range(len(words) + 1):
                place.setdefault(words[:i], (host, length))
                length += len(pieces[i]) if i < len(words) else 0

        return hosts, [place[tuple(self._words(c))] for c in contexts]

    def _pad(self, sequences, value):
        width = max(len(s) for s in sequences)
        ids = torch.full((len(sequences), width), value, dtype=torch.long)
        mask = torch.zeros((len(sequences), width), dtype=torch.long)

        for i, s in enumerate(sequences):
            ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, :len(s)] = 1

        return ids.to(self.device), mask.to(self.device)

    def _encode_hosts(self, hosts):
        """One forward pass over right-padded host sequences: hidden [G, L, H] and per-layer keys and values."""
        ids, mask = self._pad(hosts, self.eos)
        out = self.body(input_ids=ids, attention_mask=mask, use_cache=True)

        return out.last_hidden_state, _cache_layers(out.past_key_values)

    def _continue(self, layers, owner, length, tokens):
        """
            Hidden states [P, M, H] of continuation tokens [P, M] (right-padded) read after the first length[p]
            tokens of host owner[p], from the hosts' cached keys and values: the host's later tokens are masked
            out and positions resume at length[p].
        """
        from transformers import DynamicCache

        cache = DynamicCache()

        for i, (keys, values) in enumerate(layers):
            cache.update(keys.index_select(0, owner), values.index_select(0, owner), i)

        width = layers[0][0].size(2)
        context_mask = torch.arange(width, device=self.device) < length.unsqueeze(-1)
        mask = torch.cat([context_mask, torch.ones_like(tokens, dtype=torch.bool)], dim=-1).long()
        positions = length.unsqueeze(-1) + torch.arange(tokens.size(1), device=self.device)

        out = self.body(
            input_ids=tokens, attention_mask=mask, position_ids=positions, use_cache=True,
            **{self._cache_arg: cache},
        )

        return out.last_hidden_state

    def _log_softmax(self, hidden):
        return F.log_softmax(self.head(hidden).float(), dim=-1)

    def _host_chunks(self, contexts, budget, host_batch):
        """
            Yields (context indices, layers, owner [n], length [n], first [n, V]) per chunk of hosts, where first
            is each context's next-token log-distribution. Indices refer to `contexts`.
        """
        hosts, placement = self._plan(contexts, budget)
        members = defaultdict(list)

        for i, (host, _) in enumerate(placement):
            members[host].append(i)

        for start in range(0, len(hosts), host_batch):
            chunk = range(start, min(start + host_batch, len(hosts)))
            hidden, layers = self._encode_hosts([hosts[h] for h in chunk])

            index = [i for h in chunk for i in members[h]]
            owner = torch.tensor([placement[i][0] - start for i in index], device=self.device)
            length = torch.tensor([placement[i][1] for i in index], device=self.device)

            first = self._log_softmax(hidden[owner, length - 1])

            yield index, layers, owner, length, first

    # ------------------------------------------------------------------------------------------------- scoring

    @torch.no_grad()
    def next_token_log_probs(self, contexts, host_batch=32):
        """log P(next token | context) for each context: [len(contexts), V] on the CPU."""
        out = torch.empty((len(contexts), self.vocab_size))

        for index, _, _, _, first in self._host_chunks(contexts, budget=1, host_batch=host_batch):
            out[index] = first.cpu()

        return out

    @torch.no_grad()
    def score_pairs(self, contexts, words, end_of_word=False, host_batch=32, pair_batch=512):
        """
            log P(words[i] | contexts[i]) for each pair: [N] on the CPU. A multi-token word sums its tokens'
            log-probabilities, each conditioned on the context and the word's earlier tokens; end_of_word adds
            the log-probability that the word ends there (the next token is not a continuation).
        """
        words = [w.strip() for w in words]
        if not all(words):
            raise ValueError("candidate words must not be empty")

        # each distinct (context, word) is scored once, and each distinct word form tokenized once
        keys = list(dict.fromkeys(zip(contexts, words)))
        opens = [not self._words(c) for c, _ in keys]
        forms = list(dict.fromkeys((w, o) for (_, w), o in zip(keys, opens)))
        texts = [w if o else " " + w for w, o in forms]  # as word_token_ids: bare only when opening a sentence
        form_ids = dict(zip(forms, self.tokenizer(texts, add_special_tokens=False)["input_ids"]))
        word_ids = [form_ids[w, o] for (_, w), o in zip(keys, opens)]

        budget = max(len(t) for t in word_ids) + 1
        if budget > self.max_length // 2:
            raise ValueError(f"a candidate takes {budget - 1} tokens: max_length {self.max_length} is too short")

        by_context = defaultdict(list)
        for p, (c, _) in enumerate(keys):
            by_context[c].append(p)

        unique = list(by_context)
        scores = torch.zeros(len(keys))
        boundary = ~self.masks["continuation"]

        for index, layers, owner, length, first in self._host_chunks(unique, budget, host_batch):
            # every pair whose context is in this chunk: its row in `first`, and its id
            pairs = [(row, p) for row, i in enumerate(index) for p in by_context[unique[i]]]
            rows = torch.tensor([r for r, _ in pairs], device=self.device)
            ids = [p for _, p in pairs]

            head = torch.tensor([word_ids[p][0] for p in ids], device=self.device)
            total = first[rows, head]  # indexed directly: first[rows] would copy a [pairs, V] matrix

            # A word's later tokens, and with end_of_word what follows it, need its own tokens run after the
            # context: all of them but the last (whose successor is not needed), or all for end_of_word.
            # Shortest first, so each batch pads little.
            drop = 0 if end_of_word else 1
            feed = sorted((len(word_ids[p]) - drop, k) for k, p in enumerate(ids) if len(word_ids[p]) > drop)

            for start in range(0, len(feed), pair_batch):
                part = [k for _, k in feed[start:start + pair_batch]]
                tokens = [word_ids[ids[k]] for k in part]
                select = torch.tensor(part, device=self.device)

                inputs, _ = self._pad([t[:len(t) - drop] for t in tokens], self.eos)
                targets, _ = self._pad([t[1:] for t in tokens], self.eos)
                hidden = self._continue(layers, owner[rows[select]], length[rows[select]], inputs)

                # hidden at position j predicts token j + 1 of the word, and at position m - 1 what follows it
                inner_count = torch.tensor([len(t) - 1 for t in tokens], device=self.device)
                inner = torch.arange(targets.size(1), device=self.device) < inner_count.unsqueeze(-1)

                if inner.any():
                    e, j = inner.nonzero(as_tuple=True)
                    lp = self._log_softmax(hidden[e, j]).gather(1, targets[e, j].unsqueeze(-1)).squeeze(-1)
                    total = total.index_add(0, select[e], lp)

                if end_of_word:
                    last = self._log_softmax(hidden[torch.arange(len(part), device=self.device), inner_count])
                    total = total.index_add(0, select, last.masked_fill(~boundary, -torch.inf).logsumexp(-1))

            scores[ids] = total.cpu()

        position = {key: p for p, key in enumerate(keys)}

        return scores[[position[key] for key in zip(contexts, words)]]

    def log_prob(self, context, word, end_of_word=False):
        """log P(word | context) for a single pair."""
        return self.score_pairs([context], [word], end_of_word=end_of_word)[0].item()

    def score_candidates(self, context, candidates, end_of_word=False):
        """log P(w | context) for each candidate w: [K] on the CPU."""
        return self.score_pairs([context] * len(candidates), list(candidates), end_of_word=end_of_word)

    def score_candidate_sets(self, contexts, candidate_lists, variants=None, end_of_word=False,
                             host_batch=32, pair_batch=512):
        """
            One [K_i] tensor of log P_LM(w | c_i) per candidate list. variants(word, context) gives the surface
            strings a candidate stands for (e.g. "dont" -> ["dont", "don't", "Dont", "Don't"]); a candidate's
            probability is then the sum over its variants, which are disjoint events.
        """
        pair_contexts, pair_words, slots = [], [], []

        for i, (context, candidates) in enumerate(zip(contexts, candidate_lists)):
            for k, word in enumerate(candidates):
                for form in (variants(word, context) if variants else [word]):
                    pair_contexts.append(context)
                    pair_words.append(form)
                    slots.append((i, k))

        flat = self.score_pairs(pair_contexts, pair_words, end_of_word, host_batch, pair_batch)
        grouped = [[[] for _ in candidates] for candidates in candidate_lists]

        for (i, k), score in zip(slots, flat.tolist()):
            grouped[i][k].append(score)

        return [
            torch.tensor([torch.tensor(s).logsumexp(0).item() if s else -torch.inf for s in g])
            for g in grouped
        ]

    # ----------------------------------------------------------------------------------------------- prediction

    @torch.no_grad()
    def predict_next_words(self, contexts, k=5, max_word_tokens=4, host_batch=32, pair_batch=512):
        """
            The k most likely next words after each context: the k best word-opening tokens, each extended
            greedily while the most likely next token continues the word. Ranked by the opening token's
            probability, as a keyboard's suggestion strip would show them.
        """
        predictions = [None] * len(contexts)

        for index, layers, owner, length, first in self._host_chunks(contexts, max_word_tokens + 1, host_batch):
            opening = torch.where(
                (length == 1).unsqueeze(-1), self.masks["initial"], self.masks["word_start"]
            )
            top = first.masked_fill(~opening, -torch.inf).topk(k, dim=-1).indices               # [n, k]

            rows = torch.arange(len(index), device=self.device).repeat_interleave(k)
            words = top.flatten().unsqueeze(-1)                                                 # [n·k, 1]
            active = torch.ones(len(words), dtype=torch.bool, device=self.device)

            for _ in range(max_word_tokens - 1):
                live = active.nonzero(as_tuple=True)[0]
                if len(live) == 0:
                    break

                step = torch.full((len(words),), self.eos, dtype=torch.long, device=self.device)

                for s in range(0, len(live), pair_batch):
                    part = live[s:s + pair_batch]
                    hidden = self._continue(layers, owner[rows[part]], length[rows[part]], words[part])
                    step[part] = self._log_softmax(hidden[:, -1]).argmax(dim=-1)

                active &= self.masks["continuation"][step]
                words = torch.cat([words, torch.where(active, step, self.eos).unsqueeze(-1)], dim=-1)

            texts = [
                self.tokenizer.decode([t for t in row if t != self.eos]).strip()
                for row in words.tolist()
            ]

            for n, i in enumerate(index):
                predictions[i] = texts[n * k:(n + 1) * k]

        return predictions
