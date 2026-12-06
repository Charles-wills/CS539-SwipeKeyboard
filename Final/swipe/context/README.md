# context_lm: contextual next-word model for the swipe decoder

A pretrained [DistilGPT2](https://huggingface.co/distilbert/distilgpt2), fine-tuned with LoRA on Swipe-1
sentences, that scores a swipe decoder's candidate words given the words before them in the sentence:

$$S(w) = \alpha \log P_{\text{swipe}}(w \mid x) + (1 - \alpha) \log P_{\text{LM}}(w \mid c)$$

It is independent of the swipe model in `model.ipynb`: it reads sentences and returns word probabilities. The
notebook's last section hands it the beam search's candidates and measures the effect.

## Where it plugs in

| Swipe pipeline (`model.ipynb`) | What this package uses |
|---|---|
| `load_dataset("futo-org/swipe.futo.org", "swipe-1")` (cell 2) | the `sentence`, `word_idx` and `potentially_invalid_sentence` columns |
| `preprocess` / `prepare_swipe` (cell 4) | nothing; the notebook re-applies `prepare_swipe` to map each kept swipe to its row, hence its sentence |
| `beam_search(...) -> (lexicon ids [B, k], Eq. 3 scores [B, k])` (cell 25) | the top-k candidates and their scores, per swipe |
| `Lexicon.normalize` (cell 20) | candidates are lowercase a–z; the AOSP wordlist supplies their spellings (`dont` → `don't`) |

Every Swipe-1 row is one swiped word; `word == sentence.split()[word_idx]` holds for every row of all three
splits, so a swipe's context is `" ".join(sentence.split()[:word_idx])` (empty at the start of a sentence).

## Commands

From the repository root (paths in `config.py` are relative to it, like the notebook's):

```bash
pip install -U transformers peft          # torch and datasets as for the notebook

PYTHONPATH=P3 python -m context_lm prepare      # sentences -> cache/context_lm/corpus.json
PYTHONPATH=P3 python -m context_lm train        # LoRA fine-tuning -> checkpoints/context_lm/final
PYTHONPATH=P3 python -m context_lm evaluate --out checkpoints/context_lm/eval.json
PYTHONPATH=P3 python -m context_lm evaluate --model distilbert/distilgpt2   # the pretrained baseline
PYTHONPATH=P3 python -m context_lm score "I left my keys over" there their "they're"

# after the notebook's export cell has written the candidate sets:
PYTHONPATH=P3 python -m context_lm rerank cache/context_lm/candidates_encoder_val.jsonl \
                                          cache/context_lm/candidates_encoder_test.jsonl

python -m pytest P3/tests                       # ~1 minute, CPU (plus one MPS check if available)
```

Override any setting with `--set section.field=value` (sections `lm`, `data`, `lora`, `train`, `eval`,
`rerank`), e.g. `--set train.epochs=1 --set lora.enabled=false`, or pass a JSON file with `--config`. In the
notebook, edit the copied dicts (`LM_TRAIN_CONFIG`, `RERANK_CONFIG`, ...) in the section's first code cell.

Training resumes from the newest epoch checkpoint in `checkpoints/context_lm/` (`train.resume`). Delete that
directory to start over.

### In the notebook

The last section of `model.ipynb` ("Contextual language model (DistilGPT2)") runs the same steps after the swipe
encoder and decoder: it fine-tunes (or loads `checkpoints/context_lm/final`), evaluates the pretrained and
fine-tuned LMs, exports each validation and test swipe's top-10 beam candidates with its context to
`cache/context_lm/candidates_<mode>_<split>.jsonl`, and reranks them. It follows the notebook's `DRY_RUN` flag
(2,000 sentences for one epoch, 2,000 swipes per split, everything under `dry_run/` subdirectories), and needs
only cells 1–16 and 20–26 plus the encoder checkpoint (and the decoder checkpoint, if present, for the
"encoder + decoder" mode); it builds its own lexicon and trie so cell 27's are left untouched.

## Files

| File | Contents |
|---|---|
| `config.py` | every default: model, data, LoRA, training, evaluation, reranking |
| `data.py` | sentence extraction, cleaning, deduplication, sentence-level split, tokenization, the collator |
| `model.py` | `ContextualLM`: loading (adapter merged in place), next-token distributions, candidate scoring, next-word prediction |
| `train.py` | `fine_tune`: Trainer + LoRA, per-epoch validation and checkpoints, resume, history |
| `scoring.py` | the combined score, reranking, accuracy metrics, α tuning, candidate-set files |
| `evaluate.py` | perplexity and next-word top-k accuracy |
| `__main__.py` | the command line above |

## Data preparation

`prepare_corpus` (in `data.py`):

1. Takes the `sentence` column of each split (one value per swiped word, so each sentence repeats once per word).
2. Cleans each sentence: collapses whitespace; drops empty ones, ones without letters, and ones with control or
   format characters or U+FFFD (malformed).
3. Deduplicates by a key of the case-folded, whitespace-collapsed text, keeping each key's most frequent spelling.
4. Drops every sentence that any of its rows flags `potentially_invalid_sentence`, and sentences under
   `min_words` (2) words.
5. Removes from the training pool every sentence whose key occurs anywhere in the validation or test split
   (flagged ones included), so the swipe evaluation splits are never seen by the LM.
6. Splits the remaining training sentences 95/5 at the sentence level (seeded shuffle of unique keys), into LM
   train and LM validation. The validation and test splits' own sentences are kept as held-out evaluation sets.

| | train split | validation split | test split |
|---|---:|---:|---:|
| rows (swiped words) | 939,550 | 54,269 | 49,970 |
| distinct sentences | 96,164 | 5,809 | 5,362 |
| malformed / spelling variants merged | 0 / 0 | 0 / 0 | 0 / 0 |
| flagged `potentially_invalid_sentence` | 439 | 16 | 29 |
| kept | 95,725 | 5,793 | 5,333 |
| also in validation or test (removed) | 762 | | |
| **LM train / LM validation** | **90,215 / 4,748** | held out | held out |

Each sentence is tokenized as `<|endoftext|> sentence <|endoftext|>`: the leading token marks the sentence start
(so the first word is predicted from "start of sentence", not from the previous sentence), the trailing one the
end. Sentences are never packed together. They are cut at `max_length` = 128 tokens (none is that long; the
longest is 40 words). Each word is tokenized as it appears in running text (first word bare, others after one
space), the same way at training and scoring time, so a context is always a token prefix of its sentence.

Labels: `CausalLMCollator` pads on the right with EOS and sets labels = input ids with −100 on padding, found
from the attention mask. transformers' `DataCollatorForLanguageModeling(mlm=False)` was not used: GPT-2 has no
pad token, and that collator masks labels by token id, which would hide every real EOS as well.

## Model and fine-tuning

`distilbert/distilgpt2` (82M parameters), FP32, with LoRA (r 16, α 32, dropout 0.05) on the attention and MLP
projections `c_attn`, `c_proj`, `c_fc`: 1.18M trainable parameters (1.4%). GPT-2's projections are
`transformers` `Conv1D` layers, so the adapters use `fan_in_fan_out=True`. `lora.enabled=false` switches to full
fine-tuning.

`fine_tune` uses the `transformers` `Trainer`: the causal LM loss
$\mathcal{L} = -\sum_t \log P(x_t \mid x_{<t})$ (mean over real tokens, EOS included), AdamW (lr 2e-4, linear
decay, no warmup), batch 16, 3 epochs, gradient clipping at 1.0, batches of similar-length sentences, validation
and a checkpoint (adapter, optimizer, scheduler, RNG state) every epoch, the best epoch by validation loss
restored at the end, seeds from `train.seed`. On Apple Silicon it trains on MPS (`PYTORCH_ENABLE_MPS_FALLBACK`
is set so a missing kernel falls back to the CPU); `lm.device=cpu` forces the CPU.

`checkpoints/context_lm/final/` holds the adapter (`adapter_model.safetensors`, `adapter_config.json`), the
tokenizer, and `context_lm.json` (all configs, the base model config, data statistics, per-epoch history).
`train.save_merged=true` also writes a merged full model to `checkpoints/context_lm/merged/`.

## Scoring candidates

```python
import context_lm as clm

lm = clm.ContextualLM.from_pretrained("checkpoints/context_lm/final")   # or "distilbert/distilgpt2"
lm.log_prob("I left my keys over", "there")                    # log P(w | c)
lm.score_candidates("I left my keys over", ["there", "their", "they're"])
lm.next_token_log_probs(["I left my keys over"])               # [1, 50257]
lm.predict_next_words(["I left my keys over"], k=5)            # suggestion-strip words
```

A word of several tokens sums its tokens' log-probabilities, each conditioned on the context and the word's
earlier tokens: $\log P(w \mid c) = \sum_j \log P(t_j \mid c, t_{<j})$. A word opening a sentence is scored
without a leading space (`The`), any other word with one (` there`). With `end_of_word=True` the score also
includes the probability that the word ends there (the next token is not a continuation), so `the` is not
credited with the probability mass of `theater`.

Contexts are encoded once and their keys and values reused: contexts that are word-prefixes of each other (the
contexts of one sentence's words) share one forward pass, and each candidate then costs only its own tokens. The
tests check this against a plain full forward pass to 1e-4. Contexts longer than `max_length` keep their last
tokens.

`score_candidate_sets(..., variants=...)` scores a lexicon word as the sum of the probabilities of the surface
strings it stands for (`surface_variants`: its wordlist spellings and their capitalized forms), since the swipe
lexicon is lowercase without punctuation while the LM sees cased text.

## Combined scoring and tuning α

`scoring.combined_scores(swipe, lm, alpha)` implements $S(w)$ above. In the notebook, $\log P_{\text{swipe}}$ is
the beam's Equation 3 score, log-softmaxed over the candidate set. The two terms are not calibrated:

- the Equation 3 score is a length-normalized CTC term plus a unigram frequency prior and a length bonus,
  whose scale depends on the learned $(\gamma, \lambda_f, \beta)$; the LM term is a whole-word log-probability
  over the full vocabulary, and partly repeats the frequency prior;
- renormalizing either term over the candidate set changes no ranking, so α is the only knob that matters: it
  sets the exchange rate between the two.

Tune α on validation swipes (`tune_alpha`, grid `rerank.alpha_grid`), report test at that α only, and re-tune
whenever the swipe model, its scoring parameters, `top_k`, `end_of_word` or `case_variants` change. α = 1 is the
swipe decoder alone, α = 0 the LM alone.

## Evaluation

- `train`: per-epoch train loss, validation loss and perplexity (`context_lm.json`, `history`).
- `evaluate`: token-weighted perplexity, and next-word top-1/top-5 accuracy, on LM validation and on the test
  split's sentences. A prediction is the LM's k best word-opening tokens, each extended greedily while the next
  token continues the word; words compare case-insensitively without outer punctuation. Next-word accuracy uses
  `eval.max_sentences` (2,000) sampled sentences per set.
- `rerank` / the notebook: test top-1 and top-3 of the swipe decoder alone, the LM alone, and combined at the
  validation-tuned α; rerank accuracy (top-1 among swipes whose target is in the candidate set); the oracle
  (target among the top-k); and how many top-1 predictions reranking fixed and broke.

## Limitations

- Contexts are the dataset's reference sentences, not what a user would actually have committed: a real
  keyboard's context contains its own earlier mistakes.
- Only the beam's top-k candidates can be promoted; a target the beam misses cannot be recovered (the oracle
  row bounds the gain).
- The Swipe-1 sentences are a fixed prompt set, so many LM train sentences resemble the held-out ones in style;
  exact duplicates (case-insensitive) are removed, near duplicates are not.
- Next-word predictions are ranked by their opening token, and completed greedily: a word that needs a less
  likely continuation is missed.
