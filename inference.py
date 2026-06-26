"""
Step 8 (inference): format a prompt with the *exact same* template used in
training (prompt portion only, up to "### Response:") and generate.

Works with either:
  - a merged model directory (--model_dir), or
  - base + adapter (--base_model + --adapter_dir)

Run (interactive):
  python -m src.inference --base_model meta-llama/Llama-3.1-8B \
      --adapter_dir outputs/adapter

Run (single shot):
  python -m src.inference --model_dir outputs/merged \
      --instruction "Summarize the second law of thermodynamics."
"""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from .prompt_template import build_prompt


def parse_args():
    p = argparse.ArgumentParser(description="Generate from a fine-tuned model")
    p.add_argument("--model_dir", help="Merged model dir (standalone).")
    p.add_argument("--base_model", help="Base model id/path (with --adapter_dir).")
    p.add_argument("--adapter_dir", help="LoRA adapter dir (with --base_model).")
    p.add_argument("--instruction", help="Single instruction; omit for interactive.")
    p.add_argument("--input", default="", help="Optional input/context.")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--load_in_4bit", action="store_true",
                   help="Load in 4-bit for low-VRAM inference.")
    return p.parse_args()


def load_model(args):
    quant = None
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    if args.model_dir:
        tok = AutoTokenizer.from_pretrained(args.model_dir)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir, torch_dtype=torch.bfloat16,
            device_map="auto", quantization_config=quant,
        )
    else:
        if not (args.base_model and args.adapter_dir):
            raise SystemExit("Provide either --model_dir OR --base_model + --adapter_dir")
        tok = AutoTokenizer.from_pretrained(args.adapter_dir)
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model, torch_dtype=torch.bfloat16,
            device_map="auto", quantization_config=quant,
        )
        model = PeftModel.from_pretrained(base, args.adapter_dir)

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.eval()
    return model, tok


def generate(model, tok, instruction, input_text, args):
    prompt = build_prompt(instruction, input_text)
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.temperature > 0,
            temperature=args.temperature,
            top_p=args.top_p,
            pad_token_id=tok.pad_token_id,
        )
    text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return text.strip()


def main():
    args = parse_args()
    model, tok = load_model(args)

    if args.instruction:
        print(generate(model, tok, args.instruction, args.input, args))
        return

    print("Interactive mode. Type an instruction (empty line to quit).")
    while True:
        try:
            instr = input("\nInstruction> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not instr:
            break
        print(generate(model, tok, instr, "", args))


if __name__ == "__main__":
    main()
