"""
    Causal language-model fine-tuning of DistilGPT2 on Swipe-1 sentences, with LoRA by default:

        L_CLM = − Σ_t log P(x_t | x_<t)      over each sentence's tokens, EOS included, padding excluded

    The transformers Trainer runs the loop: AdamW, validation and a checkpoint every epoch, resume from the
    newest checkpoint, and the best epoch (by validation loss) restored at the end.
"""
import json
import math
import os
from collections import defaultdict

import torch

from .config import LM_CONFIG, LM_TRAIN_CONFIG, LORA_CONFIG
from .data import CausalLMCollator, tokenize_sentences
from .model import resolve_device

FINAL_DIR = "final"
MERGED_DIR = "merged"


def epoch_history(log_history):
    """Per-epoch train loss (mean of the step logs), validation loss and validation perplexity."""
    train = defaultdict(list)

    for entry in log_history:
        if "loss" in entry:
            train[math.ceil(entry["epoch"] - 1e-9)].append(entry["loss"])

    history = []

    for entry in log_history:
        if "eval_loss" in entry:
            epoch = round(entry["epoch"])
            losses = train.get(epoch, [])
            history.append({
                "epoch": epoch,
                "train_loss": sum(losses) / len(losses) if losses else None,
                "val_loss": entry["eval_loss"],
                "val_perplexity": math.exp(entry["eval_loss"]),
            })

    return history


def _precision(name, device):
    if name == "fp16" and device.type != "cuda":
        raise ValueError("fp16 training needs CUDA: use fp32 or bf16")

    return {"bf16": name == "bf16", "fp16": name == "fp16"}


def build_model(lm_config=LM_CONFIG, lora_config=LORA_CONFIG):
    """The pretrained model and tokenizer, with LoRA adapters attached when lora_config["enabled"]."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(lm_config["model_name"])
    tokenizer.pad_token = tokenizer.eos_token  # GPT-2 has no pad token; the collator masks padding by position
    model = AutoModelForCausalLM.from_pretrained(lm_config["model_name"], dtype=torch.float32)
    model.config.pad_token_id = tokenizer.eos_token_id

    if lora_config["enabled"]:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(
            task_type="CAUSAL_LM",
            r=lora_config["r"],
            lora_alpha=lora_config["alpha"],
            lora_dropout=lora_config["dropout"],
            target_modules=list(lora_config["target_modules"]),
            fan_in_fan_out=True,  # GPT-2's projections are Conv1D, which store weights as [in, out]
        ))

    return model, tokenizer


def fine_tune(corpus, lm_config=LM_CONFIG, lora_config=LORA_CONFIG, train_config=LM_TRAIN_CONFIG, resume_from=None,
              callbacks=()):
    """
        Fine-tunes on corpus["train"] and validates on corpus["validation"] every epoch (data.prepare_corpus).
        Writes epoch checkpoints to output_dir, then the best model's adapter (or weights), tokenizer,
        configs and history to output_dir/final. Returns (model, tokenizer, history).
        resume_from names a Trainer checkpoint to continue from while output_dir has none of its own yet;
        callbacks are extra transformers TrainerCallbacks (the CLI's metrics.jsonl writer).
    """
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # CPU for any op MPS lacks, rather than an error

    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
    from transformers.trainer_utils import get_last_checkpoint

    set_seed(train_config["seed"])
    device = resolve_device(lm_config["device"])
    output_dir = train_config["output_dir"]

    model, tokenizer = build_model(lm_config, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"{lm_config['model_name']} on {device}: {trainable:,} of {total:,} parameters trainable"
          f" ({'LoRA' if lora_config['enabled'] else 'full fine-tuning'})")

    train_data, train_stats = tokenize_sentences(corpus["train"], tokenizer, lm_config["max_length"])
    val_data, val_stats = tokenize_sentences(corpus["validation"], tokenizer, lm_config["max_length"])
    print(f"{train_stats['sentences']:,} train sentences ({train_stats['tokens']:,} tokens, "
          f"{train_stats['truncated']} truncated), {val_stats['sentences']:,} validation sentences")

    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=train_config["epochs"],
        per_device_train_batch_size=train_config["batch_size"],
        per_device_eval_batch_size=train_config["eval_batch_size"],
        train_sampling_strategy=train_config["sampling"],
        optim="adamw_torch",
        learning_rate=train_config["lr"],
        weight_decay=train_config["weight_decay"],
        lr_scheduler_type=train_config["lr_scheduler"],
        warmup_steps=train_config["warmup_steps"],
        max_grad_norm=train_config["grad_clip"],
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=train_config["log_every"],
        save_total_limit=train_config["save_total_limit"],
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=train_config["seed"],
        data_seed=train_config["seed"],
        use_cpu=device.type == "cpu",
        dataloader_pin_memory=device.type == "cuda",
        remove_unused_columns=False,
        report_to="none",
        **_precision(train_config["precision"], device),
    )

    class EpochSummary(TrainerCallback):
        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if metrics and "eval_loss" in metrics:
                print(f"epoch {round(state.epoch)}/{train_config['epochs']}  val loss {metrics['eval_loss']:.4f}"
                      f"  val ppl {math.exp(metrics['eval_loss']):.2f}")

    trainer = Trainer(
        model=model,
        args=args,
        data_collator=CausalLMCollator(tokenizer.eos_token_id),
        train_dataset=train_data,
        eval_dataset=val_data,
        processing_class=tokenizer,
        callbacks=[EpochSummary(), *callbacks],
    )

    last = get_last_checkpoint(output_dir) if train_config["resume"] and os.path.isdir(output_dir) else None
    if last is None and train_config["resume"] and resume_from:
        last = resume_from
    if last:
        print(f"resuming from {last}")

    trainer.train(resume_from_checkpoint=last)
    history = epoch_history(trainer.state.log_history)

    final_dir = os.path.join(output_dir, FINAL_DIR)
    trainer.save_model(final_dir)  # adapter weights and adapter_config.json (or the full model), and the tokenizer
    model = trainer.model

    with open(os.path.join(final_dir, "context_lm.json"), "w") as f:
        json.dump({
            "lm_config": lm_config,
            "lora_config": lora_config,
            "train_config": train_config,
            "base_model_config": (model.get_base_model() if lora_config["enabled"] else model).config.to_dict(),
            "data_stats": {**corpus["stats"], "train_tokens": train_stats, "validation_tokens": val_stats},
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "history": history,
        }, f, indent=1)

    if train_config["save_merged"] and lora_config["enabled"]:
        model = model.merge_and_unload()  # folds the adapters into the base weights in place
        model.save_pretrained(os.path.join(output_dir, MERGED_DIR))
        tokenizer.save_pretrained(os.path.join(output_dir, MERGED_DIR))

    for row in history:
        train_loss = "n/a" if row["train_loss"] is None else f"{row['train_loss']:.4f}"
        print(f"epoch {row['epoch']}: train loss {train_loss}  val loss {row['val_loss']:.4f}"
              f"  val ppl {row['val_perplexity']:.2f}")
    print(f"saved to {final_dir}")

    return model.eval(), tokenizer, history
