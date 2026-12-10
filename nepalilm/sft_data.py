import json
import logging
import random
from typing import Any, Dict, List, Optional

import torch
from datasets import Dataset

logger = logging.getLogger(__name__)

TURN_MARKERS = (("<|turn>", "<turn|>"), ("<start_of_turn>", "<end_of_turn>"))

FALLBACK_TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}"
    "{{ '@START@' + ('model' if m['role'] == 'assistant' else m['role']) + '\n'"
    " + m['content'] | trim + '@END@\n' }}"
    "{% endfor %}{% if add_generation_prompt %}{{ '@START@model\n' }}{% endif %}"
)


def turn_markers(tokenizer):
    vocab = tokenizer.get_vocab()
    for start, end in TURN_MARKERS:
        if start in vocab and end in vocab:
            return start, end
    return TURN_MARKERS[0]


def end_of_turn_id(tokenizer) -> Optional[int]:
    _, end = turn_markers(tokenizer)
    return tokenizer.get_vocab().get(end)


def ensure_chat_template(tokenizer) -> None:
    if getattr(tokenizer, "chat_template", None):
        return
    start, end = turn_markers(tokenizer)
    logger.warning(f"Tokenizer has no chat template; using fallback with {start} ... {end}")
    tokenizer.chat_template = FALLBACK_TEMPLATE.replace("@START@", start).replace("@END@", end)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    records, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if obj.get("messages"):
                records.append({"messages": obj["messages"]})
            else:
                bad += 1
    if bad:
        logger.warning(f"Skipped {bad} malformed lines in {path}")
    return records


def _ids(tokenizer, messages, add_generation_prompt: bool) -> List[int]:
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def tokenize_and_mask(example, tokenizer, max_seq_length: int) -> Dict[str, List[int]]:
    messages = example["messages"]
    input_ids = _ids(tokenizer, messages, False)
    labels = [-100] * len(input_ids)

    for i, msg in enumerate(messages):
        if msg.get("role") not in ("assistant", "model"):
            continue
        start = len(_ids(tokenizer, messages[:i], True))
        end = min(len(_ids(tokenizer, messages[: i + 1], False)), len(input_ids))
        if start < end:
            labels[start:end] = input_ids[start:end]

    input_ids, labels = input_ids[:max_seq_length], labels[:max_seq_length]
    if all(l == -100 for l in labels):
        return {"input_ids": [], "labels": []}
    return {"input_ids": input_ids, "labels": labels}


def build_sft_dataset(path: str, tokenizer, max_seq_length: int, num_proc: int) -> Dataset:
    ensure_chat_template(tokenizer)
    raw = Dataset.from_list(load_jsonl(path))
    ds = raw.map(
        tokenize_and_mask,
        fn_kwargs={"tokenizer": tokenizer, "max_seq_length": max_seq_length},
        num_proc=num_proc,
        remove_columns=raw.column_names,
        desc=f"Tokenizing {path}",
    )
    ds = ds.filter(lambda ex: len(ex["input_ids"]) > 0)
    dropped = len(raw) - len(ds)
    if dropped:
        logger.warning(f"Dropped {dropped}/{len(raw)} examples with no assistant tokens within {max_seq_length}")
    logger.info(f"{path}: {len(ds)} examples")
    return ds


def sample_prompts(path: str, n: int, seed: int) -> List[str]:
    records = load_jsonl(path)
    picked = random.Random(seed).sample(records, min(n, len(records)))
    return [
        next(m["content"] for m in r["messages"] if m.get("role") == "user")
        for r in picked
        if any(m.get("role") == "user" for m in r["messages"])
    ]


class SFTCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        width = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad = width - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad)
            attention_mask.append([1] * len(f["input_ids"]) + [0] * pad)
            labels.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
