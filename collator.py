"""
A small data collator that dynamically pads a batch. We pad input_ids with the
pad token, attention_mask with 0, and labels with -100 (so padding never
contributes to the loss). HF's DataCollatorForSeq2Seq can do most of this, but
a tiny explicit one keeps the masking behavior obvious and dependency-light.
"""

from dataclasses import dataclass
from typing import Dict, List

import torch

from .data_prep import IGNORE_INDEX


@dataclass
class CausalDataCollator:
    tokenizer: object

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        pad_id = self.tokenizer.pad_token_id

        input_ids, attention, labels = [], [], []
        for f in features:
            n = len(f["input_ids"])
            pad = max_len - n
            input_ids.append(f["input_ids"] + [pad_id] * pad)
            attention.append(f["attention_mask"] + [0] * pad)
            labels.append(f["labels"] + [IGNORE_INDEX] * pad)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
