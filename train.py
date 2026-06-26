"""
QLoRA instruction fine-tuning.

Steps implemented here:
  1. Load a pretrained LLaMA checkpoint in 4-bit (quantized base weights).
  4. Attach LoRA adapters via PEFT (only the adapters train).
  5. Standard causal-LM training loop on the loss-masked dataset.
  6. Hold out a validation slice and watch eval loss for overfitting.

Run:
  python -m src.train \
      --base_model meta-llama/Llama-3.1-8B \
      --train_file data/sample_data.jsonl \
      --output_dir outputs/adapter

See README for the full hyperparameter discussion.
"""

import argparse
import os

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from .data_prep import build_datasets
from .collator import CausalDataCollator


def parse_args():
    p = argparse.ArgumentParser(description="QLoRA instruction fine-tuning")
    # --- Step 1: base model ---
    p.add_argument("--base_model", required=True,
                   help="HF id or local path of the base LLaMA checkpoint.")
    p.add_argument("--load_in_4bit", action="store_true", default=True,
                   help="QLoRA: load base weights in 4-bit (default on).")
    p.add_argument("--no_4bit", dest="load_in_4bit", action="store_false",
                   help="Disable 4-bit loading (needs much more VRAM).")

    # --- Data ---
    p.add_argument("--train_file", required=True, help="Path to JSONL dataset.")
    p.add_argument("--max_len", type=int, default=1024,
                   help="Max sequence length (prompt + response).")
    p.add_argument("--val_fraction", type=float, default=0.1,
                   help="Fraction held out for validation. 0 disables eval.")

    # --- Step 4: LoRA config ---
    p.add_argument("--lora_r", type=int, default=16, help="LoRA rank.")
    p.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha (~2*r).")
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--target_modules", nargs="+",
                   default=["q_proj", "k_proj", "v_proj", "o_proj"],
                   help="Modules to adapt. Add gate/up/down_proj for more capacity.")

    # --- Step 5: training loop ---
    p.add_argument("--output_dir", default="outputs/adapter")
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--lr_scheduler", default="cosine")
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- Tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        # LLaMA has no pad token by default; reuse EOS for padding.
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ---- Step 1: load base model (4-bit for QLoRA) ----
    quant_config = None
    if args.load_in_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quant_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.config.use_cache = False  # required when gradient checkpointing

    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True
        )

    # ---- Step 4: attach LoRA adapters ----
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ---- Data: tokenize + mask + split ----
    train_ds, val_ds = build_datasets(
        args.train_file, tokenizer, args.max_len, args.val_fraction
    )
    print(f"Train examples: {len(train_ds)}"
          + (f" | Val examples: {len(val_ds)}" if val_ds else " | no validation"))

    collator = CausalDataCollator(tokenizer=tokenizer)

    # ---- Step 5/6: training args (with eval for overfitting watch) ----
    do_eval = val_ds is not None
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler,
        logging_steps=args.logging_steps,
        bf16=True,
        gradient_checkpointing=True,
        # Evaluate + checkpoint each epoch; keep the best by eval loss so we
        # don't ship an overfit checkpoint.
        eval_strategy="epoch" if do_eval else "no",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=do_eval,
        metric_for_best_model="eval_loss" if do_eval else None,
        greater_is_better=False,
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    trainer.train()

    # ---- Save the adapter (small — just the LoRA weights) ----
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"\nAdapter saved to: {args.output_dir}")
    print("To merge into a standalone model, run: python -m src.merge --help")


if __name__ == "__main__":
    main()
