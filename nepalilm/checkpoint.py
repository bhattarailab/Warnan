import json
import logging
import os
import shutil
from typing import Any, Dict, List, Optional

import torch

logger = logging.getLogger(__name__)

STATE_FILE = "trainer_state.json"


def _step_of(path: str) -> int:
    return int(path.rsplit("-", 1)[-1])


def list_checkpoints(output_dir: Optional[str]) -> List[str]:
    if not output_dir or not os.path.isdir(output_dir):
        return []
    dirs = [
        os.path.join(output_dir, d) for d in os.listdir(output_dir)
        if d.startswith("checkpoint-") and os.path.isdir(os.path.join(output_dir, d))
    ]
    return sorted(dirs, key=_step_of)


def find_latest_checkpoint(output_dir: Optional[str]) -> Optional[str]:
    ckpts = list_checkpoints(output_dir)
    return ckpts[-1] if ckpts else None


def adapter_path(checkpoint_dir: str) -> str:
    sub = os.path.join(checkpoint_dir, "adapter_model")
    return sub if os.path.isdir(sub) else checkpoint_dir


def read_state(checkpoint_dir: str) -> Dict[str, Any]:
    path = os.path.join(checkpoint_dir, STATE_FILE)
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    tokenizer,
    output_dir: str,
    step: int,
    state: Dict[str, Any],
    merged: bool = False,
    limit: int = 5,
    keep_after: Optional[int] = None,
) -> str:
    ckpt = os.path.join(output_dir, f"checkpoint-{step}")
    os.makedirs(ckpt, exist_ok=True)

    model.save_pretrained(os.path.join(ckpt, "adapter_model"))
    torch.save(optimizer.state_dict(), os.path.join(ckpt, "optimizer.pt"))
    torch.save(scheduler.state_dict(), os.path.join(ckpt, "scheduler.pt"))
    torch.save(
        {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()},
        os.path.join(ckpt, "rng_state.pt"),
    )
    with open(os.path.join(ckpt, STATE_FILE), "w") as f:
        json.dump({"global_step": step, **state}, f, indent=2)
    tokenizer.save_pretrained(ckpt)

    if merged:
        merged_dir = os.path.join(ckpt, "merged_model")
        model.merge_and_unload().save_pretrained(merged_dir, safe_serialization=True)
        tokenizer.save_pretrained(merged_dir)
        logger.info(f"Merged model saved: {merged_dir}")

    _rotate(output_dir, limit, keep_after)
    logger.info(f"Checkpoint saved: {ckpt}")
    return ckpt


def _rotate(output_dir: str, limit: int, keep_after: Optional[int]) -> None:
    if limit <= 0:
        return
    ckpts = list_checkpoints(output_dir)
    if keep_after and keep_after > 0:
        ckpts = [c for c in ckpts if _step_of(c) < keep_after]
    for path in ckpts[: max(0, len(ckpts) - limit)]:
        shutil.rmtree(path, ignore_errors=True)
        logger.info(f"Removed old checkpoint: {path}")


def load_training_state(checkpoint_dir: str, optimizer, scheduler, device) -> None:
    optimizer.load_state_dict(torch.load(os.path.join(checkpoint_dir, "optimizer.pt"), map_location=device))
    scheduler.load_state_dict(torch.load(os.path.join(checkpoint_dir, "scheduler.pt"), map_location=device))

    rng_path = os.path.join(checkpoint_dir, "rng_state.pt")
    if os.path.isfile(rng_path):
        rng = torch.load(rng_path, map_location="cpu", weights_only=False)
        torch.set_rng_state(rng["torch"].cpu())
        if isinstance(rng.get("cuda"), torch.Tensor):
            torch.cuda.set_rng_state(rng["cuda"].cpu())
    logger.info(f"Restored optimizer, scheduler and RNG from {checkpoint_dir}")
