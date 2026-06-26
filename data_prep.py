"""
Dataset loading, formatting, tokenization, and — the important part — loss
masking.

We tokenize each example as prompt + response, but set the label of every
prompt token to -100 so the loss is computed on response tokens only. The
model should learn to *answer*, not to regurgitate the instruction. Getting
this wrong is a silent bug: training loss still goes down, but it goes down
for the wrong reason and quality suffers.
"""

import json
from typing import Dict, List

from datasets import Dataset

from .prompt_template import build_prompt, build_full_example

IGNORE_INDEX = -100


def load_jsonl(path: str) -> List[Dict]:
    """Load a JSONL file. Each line is an object with keys:
    `instruction` (str), `response` (str), and optional `input` (str)."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Bad JSON on line {i} of {path}: {e}") from e
            if "instruction" not in obj or "response" not in obj:
                raise ValueError(
                    f"Line {i} of {path} missing 'instruction' or 'response'."
                )
            rows.append(obj)
    if not rows:
        raise ValueError(f"No examples found in {path}.")
    return rows


def tokenize_example(example: Dict, tokenizer, max_len: int) -> Dict:
    """Tokenize one example and mask the prompt portion of the labels."""
    prompt = build_prompt(example["instruction"], example.get("input", ""))
    full = build_full_example(
        example["instruction"], example["response"], example.get("input", "")
    )
    # Append EOS so the model learns where an answer ends.
    full = full + tokenizer.eos_token

    full_ids = tokenizer(
        full,
        truncation=True,
        max_length=max_len,
        add_special_tokens=True,
    )["input_ids"]

    # Length of the prompt in tokens, tokenized the same way (so boundaries
    # line up). We do NOT add EOS here — it's only part of the response side.
    prompt_ids = tokenizer(
        prompt,
        truncation=True,
        max_length=max_len,
        add_special_tokens=True,
    )["input_ids"]
    prompt_len = len(prompt_ids)

    labels = list(full_ids)
    # Mask everything that belongs to the prompt.
    for i in range(min(prompt_len, len(labels))):
        labels[i] = IGNORE_INDEX

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def build_datasets(train_path: str, tokenizer, max_len: int, val_fraction: float):
    """Load, tokenize, mask, and split into train/validation Datasets."""
    rows = load_jsonl(train_path)
    ds = Dataset.from_list(rows)

    ds = ds.map(
        lambda ex: tokenize_example(ex, tokenizer, max_len),
        remove_columns=ds.column_names,
        desc="Tokenizing + masking",
    )

    if val_fraction and val_fraction > 0:
        split = ds.train_test_split(test_size=val_fraction, seed=42)
        return split["train"], split["test"]
    return ds, None
