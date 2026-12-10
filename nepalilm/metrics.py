import math
from typing import Dict, Optional

import torch
import torch.distributed as dist


@torch.no_grad()
def evaluate(model, loader, device, max_batches: Optional[int] = None) -> Dict[str, float]:
    was_training = model.training
    model.eval()

    nll = torch.zeros((), dtype=torch.float64, device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    tokens = torch.zeros((), dtype=torch.long, device=device)

    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(**batch)
        labels = batch["labels"][:, 1:]
        mask = labels != -100
        n = mask.sum()
        nll += out.loss.double() * n
        tokens += n
        correct += (out.logits[:, :-1].argmax(-1)[mask] == labels[mask]).sum()
        del out

    if dist.is_initialized():
        for t in (nll, correct, tokens):
            dist.all_reduce(t)

    denom = tokens.clamp(min=1)
    loss = (nll / denom).item()
    if was_training:
        model.train()
    return {
        "eval/loss": loss,
        "eval/perplexity": math.exp(min(loss, 100.0)),
        "eval/token_accuracy": (correct.double() / denom).item(),
        "eval/tokens": int(tokens.item()),
    }
