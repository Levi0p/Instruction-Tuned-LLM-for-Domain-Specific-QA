"""
Step 7 (merge path): fold the trained LoRA adapter back into the base weights
to produce a standalone fine-tuned model.

Merging is convenient for deployment (single artifact, no PEFT at inference).
Keeping the adapter separate is convenient if you want to hot-swap adapters.

Note: merging is done in full/half precision, NOT on the 4-bit quantized base.
We reload the base in bf16, apply the adapter, then merge.

Run:
  python -m src.merge \
      --base_model meta-llama/Llama-3.1-8B \
      --adapter_dir outputs/adapter \
      --merged_dir outputs/merged
"""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def parse_args():
    p = argparse.ArgumentParser(description="Merge LoRA adapter into base weights")
    p.add_argument("--base_model", required=True)
    p.add_argument("--adapter_dir", required=True)
    p.add_argument("--merged_dir", required=True)
    return p.parse_args()


def main():
    args = parse_args()

    print("Loading base model in bf16 (full precision, not 4-bit)...")
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    print("Applying adapter...")
    model = PeftModel.from_pretrained(base, args.adapter_dir)

    print("Merging...")
    model = model.merge_and_unload()

    print(f"Saving merged model to {args.merged_dir} ...")
    model.save_pretrained(args.merged_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.adapter_dir).save_pretrained(args.merged_dir)
    print("Done.")


if __name__ == "__main__":
    main()
