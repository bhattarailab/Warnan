import logging
import sys

from nepalilm.config import build_parser, config_from_args
from nepalilm.cpt_data import build_cpt_cache, load_cpt_cache
from nepalilm.model import load_tokenizer


def report(splits, cfg, world_size: int) -> None:
    block = cfg.max_seq_length
    n_train, n_val = len(splits["train"]), len(splits["validation"])
    per_rank = -(-n_train // world_size) // cfg.per_device_train_batch_size
    steps_per_epoch = per_rank // cfg.gradient_accumulation_steps
    total = cfg.max_steps if cfg.max_steps > 0 else steps_per_epoch * cfg.num_train_epochs
    tokens_per_step = cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps * world_size * block

    print(f"train blocks     : {n_train:,} ({n_train * block / 1e9:.2f} B tokens)")
    print(f"val blocks       : {n_val:,} ({n_val * block / 1e6:.1f} M tokens)")
    print(f"world size       : {world_size}")
    print(f"tokens / step    : {tokens_per_step:,}")
    print(f"steps / epoch    : {steps_per_epoch:,}")
    print(f"total steps      : {total:,}")
    print(f"warmup steps     : {int(total * cfg.warmup_ratio):,}")


def main() -> None:
    parser = build_parser()
    parser.add_argument("--world_size", type=int, default=4)
    parser.add_argument("--stats_only", action="store_true")
    parser.add_argument("--overwrite_cache", action="store_true")
    args = parser.parse_args()
    cfg = config_from_args(args, stage="cpt")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", stream=sys.stdout)

    if args.stats_only:
        splits = load_cpt_cache(cfg.cache_dir)
    else:
        if not cfg.data_dir:
            raise ValueError("--data_dir is required to build the cache.")
        splits = build_cpt_cache(
            cfg.data_dir,
            cfg.cache_dir,
            load_tokenizer(cfg),
            cfg.max_seq_length,
            cfg.train_split,
            cfg.preprocessing_num_workers,
            overwrite=args.overwrite_cache,
        )
    report(splits, cfg, args.world_size)


if __name__ == "__main__":
    main()
