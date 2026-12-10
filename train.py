import datetime
import logging
import os
import sys

import torch
import torch.distributed as dist

from nepalilm.config import parse_config
from nepalilm.trainer import Trainer


def setup_distributed() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend="nccl",
        device_id=torch.device("cuda", local_rank),
        timeout=datetime.timedelta(minutes=30),
    )


def setup_logging(output_dir: str, rank: int) -> None:
    handlers = [logging.StreamHandler(sys.stdout)]
    if rank == 0:
        os.makedirs(output_dir, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        handlers.append(logging.FileHandler(os.path.join(output_dir, f"train_{stamp}.log")))
    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )
    for name in ("transformers", "datasets", "tokenizers", "huggingface_hub", "peft"):
        logging.getLogger(name).setLevel(logging.WARNING)


def main() -> None:
    cfg = parse_config()
    setup_distributed()
    setup_logging(cfg.output_dir, dist.get_rank())
    torch.manual_seed(cfg.seed + dist.get_rank())
    Trainer(cfg).train()


if __name__ == "__main__":
    main()
