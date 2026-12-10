# NepaliLM · Gemma-4 LoRA

LoRA training for Gemma-4 **12B** or **31B** on Nepali. One entry point (`train.py`) handles both stages:

- **CPT** (continued pre-training) on a packed, pre-tokenized `.txt` corpus
- **SFT** (instruction tuning) on a messages-format JSONL, either on top of a merged CPT adapter or straight on the base model

## Layout

```
.
├── train.py                 entry point (torchrun), --stage cpt|sft --model 12b|31b
├── nepalilm/
│   ├── config.py            Config dataclass, model ids, per-stage defaults, CLI
│   ├── model.py             tokenizer, base model, CPT-adapter merge, LoRA
│   ├── trainer.py           DDP training loop shared by CPT and SFT
│   ├── checkpoint.py        save / rotate / resume
│   ├── metrics.py           eval loss, perplexity, token accuracy
│   ├── grad_monitor.py      LoRA gradient / update / drift metrics for W&B
│   ├── cpt_data.py          .txt -> packed token blocks cache, CPT collator
│   ├── sft_data.py          JSONL chat -> prompt-masked examples, SFT collator
│   ├── pretokenize.py       builds the CPT cache (python -m nepalilm.pretokenize)
│   └── dedup.py             sentence-level SHA-1 corpus dedup (python -m nepalilm.dedup)
├── scripts/
│   ├── env.sh               loads .env, activates env, NCCL settings
│   ├── train.sh             SLURM / local launcher, forwards all args to train.py
│   ├── pretokenize.sh       SLURM wrapper for pretokenize
│   └── dedup.sh             SLURM wrapper for dedup
├── requirements.txt
└── .env.example             copy to .env (gitignored) for tokens and paths
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env    # set HF_TOKEN, WANDB_API_KEY, HF_HOME, ACTIVATE
```

Set `CLUSTER=alps` in `.env` to enable the Slingshot/CXI NCCL settings. Cluster flags like `-A`, `-p`, `--uenv` go on the `sbatch` command line.

## Usage

Every `Config` field is also a CLI flag (`--lora_r 128`, `--no-grad_metrics`, ...). Defaults depend on the stage (see `STAGE_DEFAULTS` in `config.py`). Output dir defaults to `outputs/gemma4_<model>_<stage>_r<rank>`.

```bash
# 1. optional: dedup the raw corpus
sbatch scripts/dedup.sh --input /data/raw_a /data/raw_b --output /data/nepali_dedup

# 2. build the CPT token cache
sbatch scripts/pretokenize.sh --model 31b --data_dir /data/nepali_dedup --cache_dir /data/cache/g4_31b --world_size 64

# 3. CPT
sbatch --nodes=16 scripts/train.sh --stage cpt --model 31b --lora_r 64 --lora_alpha 64 \
    --cache_dir /data/cache/g4_31b --output_dir /ckpt/g4_31b_cpt --resume auto

# 4. SFT on top of the latest CPT checkpoint
sbatch --gpus-per-node=1 scripts/train.sh --stage sft --model 12b --lora_r 128 --lora_alpha 128 \
    --learning_rate 3e-5 --num_train_epochs 5 \
    --train_file /data/TRAIN.jsonl --val_file /data/TEST.jsonl \
    --cpt_adapter auto --cpt_dir /ckpt/g4_12b_cpt --output_dir /ckpt/g4_12b_sft_r128 --resume auto

# SFT ablation without CPT
sbatch --gpus-per-node=1 scripts/train.sh --stage sft --model 31b --lora_r 64 --lora_alpha 64 \
    --cpt_adapter none --modules_to_save --train_file /data/TRAIN.jsonl --resume auto
```

Without SLURM, `bash scripts/train.sh ...` runs `torchrun --standalone` on all local GPUs.

## Notes

- `--resume auto` picks the latest `checkpoint-N` in `--output_dir`, or starts fresh if there is none. A resumed run keeps its LR schedule, W&B run id and CPT adapter from `trainer_state.json`.
- SFT trains `embed_tokens`/`lm_head` fully by default. Pass `--modules_to_save` with no values to train LoRA only.
- At the end of SFT, a merged full model is saved in `checkpoint-N/merged_model`. Turn this off with `--no-save_merged`.
- `--keep_checkpoints_after N` keeps every checkpoint from step N onward, outside the `--save_total_limit` rotation.
