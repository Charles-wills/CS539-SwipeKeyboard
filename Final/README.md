# Swipe keyboard decoder

This package turns a swipe across a QWERTY keyboard (plus the words typed before it) into a ranked list of words. It is trained and evaluated on [futo-org/swipe.futo.org](https://huggingface.co/datasets/futo-org/swipe.futo.org), subset `swipe-1`.

The decoder runs in five stages:

1. **Features.** The trajectory is resampled to 64 points at 60 Hz. Savitzky-Golay derivatives and curvature are computed from it.
2. **Gesture encoder.** A dilated TCN with GRN/SE blocks feeds a DCT keyboard head trained with CTC (paper Eq. 1, 2 and 6).
3. **Decoder.** A DFSMN decoder over the frozen encoder, trained with CTC, a ranking loss and a consistency loss.
4. **Search.** A trie-constrained CTC prefix beam search scores words with Equation 3.
5. **Rerank.** DistilGPT2 with LoRA rescores the top-k words given the sentence so far: `S(w) = α·log P_swipe(w) + (1 − α)·log P_LM(w | context)`. α is tuned on validation only.

Origins: the code comes from `P3/model.ipynb` (the reference implementation) and `P3/context_lm/`, moved here unchanged. The tests in `tests/test_equiv_*.py` check that the moved code produces the same outputs as the notebook, and that the existing checkpoints still load with `strict=True`.

## Setup

You need Python ≥ 3.12 (developed on 3.14, macOS, MPS). Install from the repository root:

```bash
pip install -e "Final[dev]"
```

For the exact versions everything was tested with, install `pip install -r Final/requirements.txt` first, then `pip install -e Final --no-deps`.

This installs the `swipe` command and the `swipe` package. The `dev` extra adds pytest and Jupyter for the tests and `results.ipynb`.

Data and paths:

- **Dataset and models.** The dataset, the QWERTY layout, the hard-negative pool and DistilGPT2 download from the Hugging Face Hub on first use and are cached in `~/.cache/huggingface`. After that, set `HF_HUB_OFFLINE=1` to stay offline.
- **Reused files.** The root `cache/` (preprocessed swipes, AOSP wordlist, LM corpus) and `checkpoints/` (encoder epoch 1 of 120, LM `checkpoint-5639`, epoch 1 of 3) are reused. `checkpoints/` is only read: training continues from it but writes under `Final/runs/`.
- **Device.** It is chosen automatically: CUDA, then MPS, then CPU. Use `--device cpu` (or the `SWIPE_DEVICE` environment variable) to override.

## Command line

Run these from anywhere. Paths in the configs are relative to the repository root.

| Command | What it does | Writes |
|---|---|---|
| `swipe prepare-data` | Preprocesses the splits, the kept-row indices, the LM corpus and the lexicon. Anything already cached is reused. | `cache/`, `runs/data/prepare` |
| `swipe train-encoder` | Trains the gesture encoder. It continues from `checkpoints/encoder_last.pt`. | `runs/encoder/main` |
| `swipe encode-features` | Runs the frozen encoder over every split and stores its outputs for the decoder. | `cache/encoded/<encoder-hash>/` |
| `swipe train-decoder` | Trains the DFSMN decoder. | `runs/decoder/main` |
| `swipe train-lm` | Fine-tunes DistilGPT2 with LoRA. It continues from `checkpoints/context_lm/checkpoint-*`. | `runs/lm/main` |
| `swipe tune-alpha` | For each swipe decoder: exports beam candidates, chooses α on validation and reports test. | `runs/rerank/<mode>` |
| `swipe evaluate [--lm]` | Top-1/3/10 on validation and test for the current checkpoints. With `--lm`: perplexity and next-word accuracy. | `runs/eval/…` |
| `swipe experiment list` | Lists the baselines and ablations, each with its question and cost. | — |
| `swipe experiment run NAME` | Runs one experiment (see the table below). | `runs/experiments/NAME` |
| `swipe plot` | Draws every figure the runs support. | `runs/figures/` |
| `swipe demo` | Opens a QWERTY window to swipe on with the mouse or trackpad. | — |

Options:

- **On every command:**
  - `--dry-run`: small subsets and few epochs, written to `runs/dry_run/`.
  - `--set FILE.SECTION.FIELD=VALUE`: any config field. Values are parsed as JSON, and unknown keys are an error. Examples: `--set encoder.train.epochs=2`, `--set search.beam.beam_width=50`.
  - `--device`: `cuda`, `mps` or `cpu`.
- **On training commands and `evaluate`:** `--run-name NAME` writes to `runs/<kind>/NAME`.
- **On `demo`:**
  - `--no-lm`: swipe scores only.
  - `--self-test`: opens the window, swipes `--word` with synthetic mouse events, checks that candidates appear, picks one and closes.
  - `--dry-run`: no window. It decodes the ideal swipe of `--word` and prints the candidates.
  - `--measure-aspect`: prints the training split's median canvas aspect ratio, which sets the window shape in `configs/demo.toml`.

`python Final/cli.py …` and `python -m swipe.cli …` are equivalent to `swipe …`. `python -m swipe.context …` is the LM's own command line, carried over from `P3/context_lm`.

### Using the pipeline from Python

```python
from swipe.config import load_config
from swipe.pipeline.pipeline import SwipePipeline

pipeline = SwipePipeline.load(load_config())
print(pipeline.status)    # what is loaded, and any fallback (no decoder, partial LM, untuned α)
result = pipeline.decode(points, context="see you")  # points: [{"x", "y", "t"}], x and y in [0, 1] of the keyboard, t in ms
for c in result.candidates:
    print(c.display, c.combined, c.swipe_logp, c.lm_logp)
```

`SwipePipeline.load` uses whatever has been trained most recently, and `status` reports any fallback:

- **Encoder.** The newest encoder run, or the root `checkpoints/encoder_best.pt` if there is none.
- **Decoder.** The newest decoder run. If none exists, it falls back to encoder-only beam search with the Table 13 scoring.
- **Language model.** The newest LM run. If none is finished, it uses the newest partial checkpoint, labelled with its epoch. If there is none, it scores swipes only.
- **α.** The value tuned for exactly these models (matched by their hashes). Otherwise it uses `lm.rerank.alpha` from the config, labelled *untuned*.

## Layout

```
Final/
  pyproject.toml          the package (pip install -e "Final[dev]"); console script `swipe`
  cli.py                  thin shim for swipe.cli:main
  configs/                every hyperparameter, as TOML (see below)
    experiments/          one file per baseline or ablation
  swipe/
    cli.py                the `swipe` command
    config.py             loads configs/, applies --dry-run, experiment overrides and --set
    runs.py               the runs/ format: Run (writer), read_metrics, read_summary, find_runs
    data/                 layout (QWERTY), swipes (prepare_swipe, resample_points, preprocess), augment (CoAugment),
                          encoded (stored encoder outputs), negatives (HardNegatives), dataset (Hugging Face splits)
    gesture/              features (SG filters, curvature), encoder (TCN, DCT head, GestureEncoder), decoder (DFSMN,
                          WordScorer), losses, optim (Lion, warmup-cosine), training (train/evaluate loops)
    search/               lexicon (AOSP wordlist), trie, beam (Equation 3 beam search), greedy, bundle (one shared
                          lexicon + trie + negatives, built in the notebook's order and cached)
    context/              the contextual LM (from P3/context_lm): data, model, train, scoring, evaluate
    pipeline/             pipeline (decode one swipe end to end), checkpoints (find and load what is trained),
                          modes (encoder-only / encoder + decoder), candidates (export candidate sets for the LM)
    steps/                the work behind each CLI command
    experiments/          the baselines and ablations
    utils/                device, plotting, demo (Tkinter), report (results.ipynb helpers)
  tests/                  pytest: notebook equivalence, configs, runs, pipeline, plotting, demo, CLI dry runs
  results.ipynb           every result, read from runs/
  legacy/prototype/       the early Colab prototype, unchanged (its model is the baseline_prototype experiment)
  runs/                   outputs (git-ignored)
```

### Configs

Each file in `configs/` is one namespace for `--set`:

| File | Contents |
|---|---|
| `paths` | Where things are |
| `run` | Seed and subset sizes |
| `encoder` | Model, training and augmentation; `features = "raw"` is the raw-xy ablation |
| `decoder` | Model and training |
| `search` | Beam search and lexicon |
| `lm` | Model, data, LoRA, training, evaluation and rerank |
| `demo` | The demo window |
| `plot` | Figure output |

Every value is the notebook's (or `context_lm`'s) unless a comment says otherwise. Where the paper does not specify a value, the notebook's choice and its comment are kept.

`dry_run.toml` is applied on top with `--dry-run`. It uses the notebook's `DRY_RUN` sizes:

- swipes: 20k train, 5k val, 5k test, for 2 epochs;
- LM: 2,000 sentences for 1 epoch;
- rerank: 2,000 swipes per split.

It overrides an experiment's epoch budget, so a dry-run ablation also stays small.

### The runs/ format

```
runs/[dry_run/]<kind>/<name>/          kind: encoder, decoder, lm, rerank, eval, experiments, data
  config.json     the resolved configuration and the command line
  meta.json       status (running, done, failed), dry_run, git commit, device, versions, times,
                  inputs {encoder, decoder, lm: {path, epoch, sha256}}, outputs
  metrics.jsonl   one flat JSON record per line: {"event": "train" | "val" | "test" | "sweep", "epoch",
                  "global_step", "time", <metric>: value, ...}
  summary.json    {"name", "kind", "question", "rows": [{"method", "split", "top-1", "top-3", "top-10", "n", ...}],
                   "selected": {"alpha": ...}}
  checkpoints/    training runs
  artifacts/      candidate sets (.jsonl), alpha.json, preprocessed dry-run data
runs/[dry_run/]figures/                 written by `swipe plot`
```

A run that continues a root checkpoint first copies that checkpoint's training history into `metrics.jsonl`, so the curves start at epoch 1.

## Experiments

Every experiment follows the same protocol:

- the same splits;
- the same search lexicon: the AOSP wordlist plus the validation and test targets, as in paper Sec. 4.1;
- test top-1/3/10 reported;
- anything tuned is tuned on validation only.

Costs are estimated on an M-series Mac (MPS).

| Name | Question | Trains | Cost |
|---|---|---|---|
| `baseline_prototype` | How much does CTC with a lexicon beat a closed-vocabulary classifier? | small CNN | ~0.5 h |
| `baseline_shark2` | How far does training-free template matching (SHARK²-style) get? | no | ~0.5 h |
| `greedy_ctc` | What do the lexicon and the beam add over best-path decoding? | no | minutes |
| `beam_encoder` | Encoder-only beam search (paper Table 3, row 1) | no | ~10 min |
| `beam_decoder` | What does the decoder add? | no | ~10 min |
| `sweep_beam_width` | Accuracy against cost for W ∈ {10, 25, 50, 100, 200, 400} | no | ~0.5 h |
| `lm_fusion` | What does sentence context add? Compares α = 1, α = 0 and the tuned α. | no | ~1–2 h |
| `lm_pretrained` | Does fine-tuning the LM help? | no | ~1–2 h |
| `sweep_topk` | How many candidates should the LM see (k ∈ {3, 5, 10, 20})? | no | ~2–3 h |
| `ablation_encoder_control60` | Control for the encoder ablations (60 epochs, Table 5) | encoder | ~13 h |
| `ablation_raw_xy` | Do the SG derivatives and curvature help over raw (x, y)? | encoder | ~13 h |
| `ablation_no_augment` | Does co-augmentation help? | encoder | ~13 h |
| `ablation_decoder_control50` | Control for the decoder ablations (50 epochs, Table 6) | decoder | ~6–12 h |
| `ablation_no_rank` | What does the ranking loss add? | decoder | ~6–12 h |
| `ablation_no_cr` | What does the consistency loss add? | decoder | ~6–12 h |

`results.ipynb` has one section per experiment. Each section gives the question, the command, tables and figures from `runs/`, and an analysis placeholder. A missing run prints *not run yet* with the command that produces it. To view the dry-run outputs instead of real ones:

```bash
RUNS_ROOT=runs/dry_run jupyter nbconvert --to notebook --execute Final/results.ipynb --output-dir /tmp/nb
```

## Training runbook

Run the steps in this order. Times are for MPS on an Apple-silicon Mac, measured from the logged epochs and the dry runs. `swipe <command> --dry-run` checks each step in seconds to minutes first.

| # | Command | Needs | Time | Disk |
|---|---|---|---|---|
| 1 | `swipe prepare-data` | the dataset (cached in `cache/` already) | minutes (reuses `cache/`) | ~1 GB in `cache/` (exists) |
| 2 | `swipe train-encoder` | 1 | ~26 h: epochs 2–120 at ~13 min each, resumable | ~15 MB |
| 3 | `swipe encode-features` | 2 | ~10 min | ~4.1 GB in `cache/encoded/<hash>/` |
| 4 | `swipe train-decoder` | 3 | ~11–25 h for 100 epochs: ~6.5 min/epoch until the ranking loss switches on (val CTC < 0.205), ~15 min/epoch after | ~10 MB |
| 5 | `swipe train-lm` | the corpus (`cache/context_lm/corpus.json`) | ~1.3 h: epochs 2–3 at ~38 min each | ~50 MB |
| 6 | `swipe tune-alpha` | 2, 5 (and 4 for the encoder + decoder mode) | ~0.5–1 h per mode (LM scoring of ~100k candidate sets) | ~100 MB |
| 7 | `swipe evaluate`, `swipe evaluate --lm` | 2 (4, 5) | ~15 min | — |
| 8 | `swipe experiment run <name>` | see the table above | ~60–80 h for the six that train, a few hours for the rest | ~5 GB |
| 9 | `swipe plot`, then `results.ipynb` | anything above | minutes | — |

Training steps 2, 4 and 5 can be stopped and restarted: each continues from its last checkpoint (`resume = true` in its config). Steps 2 and 5 are independent and can run on different machines. The ablations train their own models and depend only on step 1 (encoder ablations) or step 3 (decoder ablations).

## Tests

```bash
cd Final
pytest -m "not slow"     # ~2 min, on the CPU: notebook equivalence, configs, runs, pipeline, plotting, demo
pytest                   # + every CLI command and experiment end to end at tiny sizes (~20 min, uses MPS/CUDA)
```

The equivalence tests run the notebook's own cells from `P3/model.ipynb` on the CPU and compare them with the package:

- **Encoder:** parameter count (628,577), initialisation, the strict load of both encoder checkpoints, the forward pass, losses and gradients, augmentation, and greedy decoding.
- **Data and search:** preprocessing against `cache/`, and the lexicon, trie and beam-search candidates.
- **Decoder:** outputs and losses, plus two epochs of `train_decoder`.
- **LM:** scores against `P3/context_lm`, on a tiny model and on `checkpoint-5639`.

Tests that need `cache/`, `checkpoints/` or the Hugging Face cache skip themselves when those are missing.

## Known limitations

- **Partial checkpoints.** The encoder in `checkpoints/` has trained for 1 of 120 epochs and the LM for 1 of 3. The pipeline uses them, labelled as partial, until the runbook has been run.
- **Optimistic vocabulary.** Every method's lexicon includes the validation and test targets (the paper's protocol), so the numbers are higher than a real keyboard with an open vocabulary would get.
- **Mouse input.** In the demo a mouse is not a finger: speed, jitter and start/end behaviour differ from the recorded touches, so mouse swipes can decode worse than test swipes.
