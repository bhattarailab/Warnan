import glob
import logging
import os
import shutil
from itertools import chain
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import torch
from datasets import Dataset, DatasetDict, Features, Value, load_from_disk

logger = logging.getLogger(__name__)

SPLITS = ("train", "validation")


def find_txt_files(data_dir: str) -> List[str]:
    files = sorted(glob.glob(os.path.join(data_dir, "**", "*.txt"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No .txt files under {data_dir}")
    return files


def _text_chunks(files: List[str], chunk_chars: int = 500_000) -> Iterator[Dict[str, str]]:
    for path in files:
        buffer, size = [], 0
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                buffer.append(line)
                size += len(line)
                if size >= chunk_chars:
                    text = "".join(buffer).strip()
                    if text:
                        yield {"text": text}
                    buffer, size = [], 0
        text = "".join(buffer).strip()
        if text:
            yield {"text": text}


def _tokenize(batch, tokenizer):
    return tokenizer(batch["text"], truncation=False, padding=False, return_attention_mask=False)


def _group(batch, block_size: int):
    ids = list(chain.from_iterable(batch["input_ids"]))
    total = (len(ids) // block_size) * block_size
    return {"input_ids": [ids[i:i + block_size] for i in range(0, total, block_size)]}


def _cache_problem(cache_dir: str) -> Optional[str]:
    path = Path(cache_dir)
    if not (path / "dataset_dict.json").is_file():
        return f"{path}/dataset_dict.json is missing"
    for split in SPLITS:
        split_dir = path / split
        if not (split_dir / "state.json").is_file() or not any(split_dir.glob("*.arrow")):
            return f"{split_dir} is missing or incomplete"
    return None


def load_cpt_cache(cache_dir: str) -> DatasetDict:
    problem = _cache_problem(cache_dir)
    if problem:
        raise FileNotFoundError(f"Unusable dataset cache: {problem}. Run nepalilm.pretokenize first.")
    logger.info(f"Loading tokenized cache: {cache_dir}")
    return load_from_disk(cache_dir)


def build_cpt_cache(
    data_dir: str,
    cache_dir: str,
    tokenizer,
    block_size: int,
    train_split: float,
    num_proc: int,
    overwrite: bool = False,
) -> DatasetDict:
    if not overwrite and _cache_problem(cache_dir) is None:
        return load_from_disk(cache_dir)

    files = find_txt_files(data_dir)
    logger.info(f"{len(files)} files | {sum(map(os.path.getsize, files)) / 1e9:.1f} GB")

    raw = Dataset.from_generator(
        _text_chunks,
        gen_kwargs={"files": files},
        features=Features({"text": Value("large_string")}),
        writer_batch_size=500,
    )
    tokenized = raw.map(
        _tokenize, fn_kwargs={"tokenizer": tokenizer}, batched=True, batch_size=256,
        remove_columns=["text"], num_proc=num_proc, desc="Tokenizing",
    )
    blocks = tokenized.map(
        _group, fn_kwargs={"block_size": block_size}, batched=True, batch_size=16,
        num_proc=num_proc, desc="Packing",
    )

    n = len(blocks)
    if n < 2:
        raise ValueError(f"Only {n} blocks of {block_size} tokens; corpus too small.")
    n_val = min(max(1, int(n * round(1.0 - train_split, 4))), n - 1)
    splits = DatasetDict({
        "train": blocks.select(range(0, n - n_val)),
        "validation": blocks.select(range(n - n_val, n)),
    })

    tmp = cache_dir + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    splits.save_to_disk(tmp, num_proc=num_proc)
    shutil.rmtree(cache_dir, ignore_errors=True)
    os.rename(tmp, cache_dir)
    logger.info(f"Saved cache: {cache_dir} | train {len(splits['train'])} | val {n_val}")
    return splits


class CPTCollator:
    def __call__(self, features):
        input_ids = torch.tensor([f["input_ids"] for f in features], dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": input_ids.clone(),
        }
