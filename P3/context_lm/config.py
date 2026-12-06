"""
    Default configuration for the contextual language model, kept apart from the code that reads it.
    Every function takes one of these dicts; copy one and change fields rather than editing the defaults,
    or override fields from the command line with --set key=value (see context_lm/__main__.py).
"""

LM_CONFIG = {
    "model_name": "distilbert/distilgpt2",
    "max_length": 128,        # tokens per sequence, BOS and EOS included
    "device": "auto",         # auto: cuda > mps > cpu; or name one of them
}

DATA_CONFIG = {
    "dataset": "futo-org/swipe.futo.org",
    "subset": "swipe-1",
    "val_fraction": 0.05,     # share of the training split's unique sentences held out for LM validation
    "drop_flagged": True,     # drop sentences any row marks potentially_invalid_sentence
    "min_words": 2,           # shorter "sentences" are mostly flagged fragments such as "The"
    "seed": 0,
    "corpus_path": "cache/context_lm/corpus.json",
}

LORA_CONFIG = {
    "enabled": True,          # False: full fine-tuning of every weight instead
    "r": 16,
    "alpha": 32,
    "dropout": 0.05,
    # GPT-2's attention (c_attn, attn.c_proj) and MLP (c_fc, mlp.c_proj) projections; they are
    # transformers Conv1D layers, so peft needs fan_in_fan_out=True (set in train.py)
    "target_modules": ["c_attn", "c_proj", "c_fc"],
}

LM_TRAIN_CONFIG = {
    "epochs": 3,
    "batch_size": 16,
    "eval_batch_size": 64,
    "lr": 2e-4,
    "weight_decay": 0.0,
    "lr_scheduler": "linear",  # decays to 0 over training (the transformers default)
    "warmup_steps": 0,
    "grad_clip": 1.0,
    "precision": "fp32",       # fp32, bf16 (CUDA or MPS) or fp16 (CUDA only)
    "sampling": "group_by_length",  # batches of similar-length sentences (less padding); or "random"
    "seed": 0,
    # bookkeeping
    "output_dir": "checkpoints/context_lm",
    "resume": True,            # continue from the newest checkpoint in output_dir
    "log_every": 200,
    "save_total_limit": 2,     # epoch checkpoints kept besides the best one
    "save_merged": False,      # also write the LoRA-merged full model to output_dir/merged
}

EVAL_CONFIG = {
    "ks": (1, 5),              # next-word top-k accuracies
    "max_sentences": 2000,     # sentences sampled for next-word accuracy (None: all of them)
    "max_word_tokens": 4,      # subword tokens a predicted word may take
    "batch_size": 64,          # sentences per perplexity batch
    "host_batch": 32,          # sentences encoded together when scoring
    "pair_batch": 512,         # (context, word) continuations scored together
    "seed": 0,
}

RERANK_CONFIG = {
    "alpha": 0.5,              # S(w) = α log P_swipe(w | x) + (1 - α) log P_LM(w | c); tune on validation
    "alpha_grid": [i / 20 for i in range(21)],
    "top_k": 10,               # beam candidates handed to the language model
    "end_of_word": False,      # add log P(word boundary | c, w), so a prefix of a longer word is not credited
    "case_variants": True,     # score a candidate as the sum over its casings and wordlist spellings
    "host_batch": 32,
    "pair_batch": 512,
}
