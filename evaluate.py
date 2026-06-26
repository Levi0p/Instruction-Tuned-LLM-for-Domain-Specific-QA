"""
Step 8 (evaluation): the fair comparison is *same prompts, same decoding
settings, fine-tuned vs. base*. This script runs a set of held-out instructions
through both the base (zero-shot) model and the fine-tuned model and writes a
side-by-side file you can eyeball or feed to an LLM/human judge.

Run:
  python -m src.evaluate \
      --base_model meta-llama/Llama-3.1-8B \
      --adapter_dir outputs/adapter \
      --eval_file data/eval_prompts.jsonl \
      --out_file outputs/comparison.jsonl
"""

import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from .prompt_template import build_prompt


def parse_args():
    p = argparse.ArgumentParser(description="Compare fine-tuned vs zero-shot base")
    p.add_argument("--base_model", required=True)
    p.add_argument("--adapter_dir", required=True)
    p.add_argument("--eval_file", required=True,
                   help="JSONL with 'instruction' and optional 'input'.")
    p.add_argument("--out_file", default="outputs/comparison.jsonl")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.0,
                   help="0 = greedy. Use the SAME setting for both models.")
    p.add_argument("--load_in_4bit", action="store_true")
    return p.parse_args()


def gen(model, tok, prompt, args):
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.temperature > 0,
            temperature=args.temperature if args.temperature > 0 else None,
            pad_token_id=tok.pad_token_id,
        )
    return tok.decode(out[0][inputs["input_ids"].shape[1]:],
                      skip_special_tokens=True).strip()


def main():
    args = parse_args()

    quant = None
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )

    tok = AutoTokenizer.from_pretrained(args.adapter_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print("Loading base (zero-shot) model...")
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16,
        device_map="auto", quantization_config=quant,
    )
    base.eval()

    print("Loading fine-tuned (base + adapter) model...")
    # Load a second base instance so the adapter doesn't mutate the zero-shot one.
    base2 = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16,
        device_map="auto", quantization_config=quant,
    )
    ft = PeftModel.from_pretrained(base2, args.adapter_dir)
    ft.eval()

    rows = []
    with open(args.eval_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    results = []
    for r in rows:
        prompt = build_prompt(r["instruction"], r.get("input", ""))
        zero = gen(base, tok, prompt, args)
        tuned = gen(ft, tok, prompt, args)
        results.append({
            "instruction": r["instruction"],
            "input": r.get("input", ""),
            "zero_shot": zero,
            "fine_tuned": tuned,
        })
        print("\n" + "=" * 70)
        print("INSTRUCTION:", r["instruction"])
        print("-- ZERO-SHOT --\n", zero)
        print("-- FINE-TUNED --\n", tuned)

    with open(args.out_file, "w", encoding="utf-8") as f:
        for res in results:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
    print(f"\nWrote {len(results)} comparisons to {args.out_file}")


if __name__ == "__main__":
    main()
