"""
    Contextual next-word language model (DistilGPT2) for reranking swipe-decoder candidates.
    Independent of the swipe trajectory model (swipe.gesture): it reads sentences and scores words.
"""
from .config import DATA_CONFIG, EVAL_CONFIG, LM_CONFIG, LM_TRAIN_CONFIG, LORA_CONFIG, RERANK_CONFIG
from .data import (
    CausalLMCollator,
    encode_sentences,
    extract_sentences,
    load_or_prepare_corpus,
    prepare_corpus,
    split_sentences,
    tokenize_sentences,
)
from .evaluate import evaluate_lm, next_word_accuracy, perplexity
from .model import ContextualLM, load_model, resolve_device
from .scoring import (
    candidate_log_probs,
    combined_scores,
    compare,
    lm_scores,
    load_candidate_sets,
    rerank,
    rerank_metrics,
    save_candidate_sets,
    surface_variants,
    sweep_alpha,
    tune_alpha,
)
from .train import fine_tune
