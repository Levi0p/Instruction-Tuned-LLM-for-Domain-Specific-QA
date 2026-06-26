# LLaMA Instruction Fine-Tuning (QLoRA)

Fine-tune a pretrained LLaMA model to follow instructions in your domain's
style, using **QLoRA** — a 4-bit quantized base with small trainable LoRA
adapters on top. The whole thing runs on a single 16–24 GB GPU for a 7–8B model.

The pipeline is the standard small-dataset instruction tune, with one detail
made explicit because it's where most people quietly go wrong: **the loss is
masked to the response tokens only**, so the model learns to *answer*, not to
echo the prompt.

---

## What's in here

```
llama-instruction-tune/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── data/
│   ├── sample_data.jsonl      # 10 example instruction triples
│   └── eval_prompts.jsonl     # held-out prompts for the comparison
└── src/
    ├── prompt_template.py     # single source of truth for the prompt format
    ├── data_prep.py           # load + tokenize + MASK the prompt tokens
    ├── collator.py            # dynamic padding (labels padded with -100)
    ├── train.py               # load 4-bit base, attach LoRA, train, eval
    ├── merge.py               # fold adapter into base for deployment
    ├── inference.py           # generate from the fine-tuned model
    └── evaluate.py            # fine-tuned vs. zero-shot, side by side
```

---

## Quickstart

```bash
# 1. install
pip install -r requirements.txt

# 2. train (uses the sample dataset; swap in your own JSONL)
python -m src.train \
    --base_model meta-llama/Llama-3.1-8B \
    --train_file data/sample_data.jsonl \
    --output_dir outputs/adapter

# 3. try it interactively
python -m src.inference \
    --base_model meta-llama/Llama-3.1-8B \
    --adapter_dir outputs/adapter

# 4. prove it helped — fine-tuned vs. zero-shot base, same prompts
python -m src.evaluate \
    --base_model meta-llama/Llama-3.1-8B \
    --adapter_dir outputs/adapter \
    --eval_file data/eval_prompts.jsonl \
    --out_file outputs/comparison.jsonl

# 5. (optional) merge for deployment as a standalone model
python -m src.merge \
    --base_model meta-llama/Llama-3.1-8B \
    --adapter_dir outputs/adapter \
    --merged_dir outputs/merged
```

> You'll need access to the gated LLaMA weights on Hugging Face and to be
> logged in (`huggingface-cli login`). Any LLaMA-family checkpoint works —
> `meta-llama/Llama-3.1-8B`, `meta-llama/Llama-2-7b-hf`, etc.

---

## Your dataset format

JSONL, one object per line. `instruction` and `response` are required;
`input` is optional extra context.

```json
{"instruction": "Summarize the purpose of a validation set.", "response": "A validation set is a held-out slice used during training to detect overfitting and decide when to stop."}
{"instruction": "Convert this temperature to Celsius.", "input": "98.6 degrees Fahrenheit", "response": "98.6 F is 37 C."}
```

**Consistency beats volume.** A few hundred clean, uniformly-phrased examples
train better than thousands of inconsistent ones — the model is learning a
pattern, and inconsistent phrasing/answer style is noise that blurs it.

---

## How it works — step by step

The code maps one-to-one onto the standard process:

**1. Pick + load the base model** (`train.py`). The base already knows
language; it just doesn't reliably follow instructions in your style. It's
loaded in 4-bit via `bitsandbytes` (NF4, double quant, bf16 compute) — that's
the QLoRA setup: quantized frozen base, LoRA adapters trained on top.

**2. Build the instruction dataset** (`data/`, `prompt_template.py`). Each
example is an `instruction` / optional `input` / `response` triple, formatted
into one consistent template. The template lives in exactly one file so train
and inference can't drift apart.

**3. Tokenize + mask** (`data_prep.py`). Each example is tokenized as
`prompt + response`, then every prompt token's label is set to `-100` so the
loss ignores it. Only response tokens contribute to the gradient. **This is the
common silent bug** — without masking, training still "works" but quality is
worse than it should be.

**4. Attach LoRA adapters** (`train.py`). PEFT wraps the base with a LoRA
config: rank `r`, alpha (≈ `2r`), dropout, and target modules (the attention
projections `q/k/v/o_proj` by default). Base weights stay frozen; only the
small adapter matrices train.

**5. Training loop** (`train.py`). Standard next-token objective over the
masked dataset. Defaults: LR `2e-4`, 3 epochs, batch size 2 with grad
accumulation 8 (effective batch 16), 3% warmup + cosine decay. Watch training
loss fall smoothly — spikes or high plateaus usually mean LR or a data
formatting problem.

**6. Watch for overfitting** (`train.py`). A 10% validation slice is held out,
eval runs each epoch, and `load_best_model_at_end` keeps the checkpoint with
the lowest eval loss. Small instruction sets overfit fast — the model starts
parroting training answers verbatim — so stop when eval loss stops improving
even if train loss keeps dropping. **This is the #1 failure mode here.**

**7. Save / merge** (`train.py`, `merge.py`). Training leaves you just the
adapter (megabytes). Keep it separate (swap adapters at will) or merge it into
the base for a standalone deployment artifact.

**8. Inference + evaluation** (`inference.py`, `evaluate.py`). At inference you
format the prompt with the *exact same* template (instruction portion only, up
to `### Response:`) and generate. The fair comparison is **same prompts, same
decoding settings, fine-tuned vs. base** — that's what `evaluate.py` produces.

**One-line summary:** freeze a pretrained LLaMA, train small low-rank adapters
on a consistently-formatted instruction dataset with the loss masked to the
response tokens only, watch for overfitting because the dataset is small, then
compare against the zero-shot baseline.

---

## Hyperparameters worth touching

| Flag | Default | Notes |
|------|---------|-------|
| `--lora_r` | 16 | 8–16 is a sane start for small datasets. Higher = more capacity + overfit risk. |
| `--lora_alpha` | 32 | Usually ≈ 2×r. |
| `--target_modules` | q/k/v/o_proj | Add `gate_proj up_proj down_proj` for more capacity. |
| `--lr` | 2e-4 | LoRA tolerates higher LR than full fine-tuning (1e-4–2e-4 typical). |
| `--epochs` | 3 | 2–4; small sets overfit fast, so watch eval loss. |
| `--batch_size` / `--grad_accum` | 2 / 8 | Effective batch = product. Raise accum if you OOM. |
| `--max_len` | 1024 | Prompt + response token budget. |
| `--val_fraction` | 0.1 | Set `0` to disable eval (not recommended). |
| `--no_4bit` | off | Disable QLoRA quantization (needs much more VRAM). |

---

## Hardware notes

- 7–8B + QLoRA (4-bit) + LoRA fits on a single 16–24 GB GPU.
- Larger models need more VRAM or multi-GPU; bump `--grad_accum` and lower
  `--batch_size` / `--max_len` if you hit OOM.
- Merging (`merge.py`) reloads the base in **bf16**, not 4-bit — make sure you
  have the RAM/VRAM for a full-precision load of the base at merge time.

---

## License

MIT — see [LICENSE](LICENSE).
