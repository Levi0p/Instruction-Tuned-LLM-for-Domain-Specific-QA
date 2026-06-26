"""
Single source of truth for the prompt format.

This is deliberately the *only* place the template is defined. Both training
and inference import from here, which guarantees the model sees byte-identical
formatting in both phases. Drift between the train-time and inference-time
template is one of the most common reasons a fine-tune "works in training but
is bad in practice" — so we centralize it.

The model learns to produce text *after* the RESPONSE_MARKER. At inference we
build the prompt up to and including that marker, then let it generate.
"""

RESPONSE_MARKER = "### Response:\n"

PROMPT_WITH_INPUT = (
    "Below is an instruction that describes a task, paired with an input that "
    "provides further context. Write a response that appropriately completes "
    "the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    + RESPONSE_MARKER
)

PROMPT_NO_INPUT = (
    "Below is an instruction that describes a task. Write a response that "
    "appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    + RESPONSE_MARKER
)


def build_prompt(instruction: str, input_text: str = "") -> str:
    """Return the prompt portion only (everything up to and including the
    response marker). Use this at inference time."""
    instruction = (instruction or "").strip()
    input_text = (input_text or "").strip()
    if input_text:
        return PROMPT_WITH_INPUT.format(instruction=instruction, input=input_text)
    return PROMPT_NO_INPUT.format(instruction=instruction)


def build_full_example(instruction: str, response: str, input_text: str = "") -> str:
    """Return prompt + response. Use this at training time. The response is
    followed by an EOS-friendly newline; the tokenizer adds EOS separately."""
    prompt = build_prompt(instruction, input_text)
    return prompt + (response or "").strip()
