# Warnan: Large-Scale Nepali Language Adaptation through Continual Pretraining and Instruction Tuning

Warnan (वर्णन, Nepali for "description") is a family of Nepali-adapted LLMs built on Gemma 4:

| Model | Base | Stage |
|---|---|---|
| Warnan-Lite-Base | Gemma-4-12B | CPT |
| Warnan-Large-Base | Gemma-4-31B | CPT |
| Warnan-Lite | Warnan-Lite-Base | CPT + instruction tuning |
| Warnan-Large | Warnan-Large-Base | CPT + instruction tuning |

This repository holds the training code. It runs LoRA-based CPT and SFT for Gemma-4 **12B** or **31B** on Nepali. One entry point (`train.py`) handles both stages:

- **CPT** (continual pretraining) on the  12.14B-token Nepali corpus, packed and pre-tokenized from `.txt` files
- **SFT** (instruction tuning) on a messages-format JSONL (QA, summarization, English-to-Nepali translation), either on top of a merged CPT adapter or straight on the base model (the no-CPT ablation)

In both stages, LoRA is applied to all linear projections of every transformer block (`q/k/v/o_proj`, `gate/up/down_proj`), with `alpha = r`.

Website: [bhattarailabs.org/llm](https://bhattarailabs.org/llm)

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

The commands below use the configurations from the paper. Nodes have 4 GPUs (GH200).

```bash
# 1. dedup the raw corpus
sbatch scripts/dedup.sh --input /data/raw_a /data/raw_b --output /data/nepali_dedup

# 2. build the CPT token cache 
sbatch scripts/pretokenize.sh --model 31b --data_dir /data/nepali_dedup --cache_dir /data/cache/g4_31b --world_size 64

# 3a. CPT, Warnan-Lite-Base: 
sbatch --nodes=4 scripts/train.sh --stage cpt --model 12b --lora_r 32 --lora_alpha 32 \
    --learning_rate 7e-5 --warmup_ratio 0.01 \
    --per_device_train_batch_size 4 --gradient_accumulation_steps 8 \
    --cache_dir /data/cache/g4_12b --output_dir /ckpt/g4_12b_cpt --resume auto

# 3b. CPT, Warnan-Large-Base: 
sbatch --nodes=16 scripts/train.sh --stage cpt --model 31b --lora_r 64 --lora_alpha 64 \
    --learning_rate 5e-5 --warmup_ratio 0.01 \
    --per_device_train_batch_size 1 --gradient_accumulation_steps 16 \
    --cache_dir /data/cache/g4_31b --output_dir /ckpt/g4_31b_cpt --resume auto

# 4a. SFT, Warnan-Lite:
sbatch --gpus-per-node=1 scripts/train.sh --stage sft --model 12b --lora_r 32 --lora_alpha 32 \
    --learning_rate 3e-5 --warmup_ratio 0.07 --num_train_epochs 3 \
    --per_device_train_batch_size 2 --gradient_accumulation_steps 2 \
    --train_file /data/TRAIN.jsonl --val_file /data/VAL.jsonl \
    --cpt_adapter auto --cpt_dir /ckpt/g4_12b_cpt --output_dir /ckpt/g4_12b_sft_r32 --resume auto

# 4b. SFT, Warnan-Large:
sbatch --gpus-per-node=1 scripts/train.sh --stage sft --model 31b --lora_r 64 --lora_alpha 64 \
    --learning_rate 1e-5 --warmup_ratio 0.01 --num_train_epochs 2 \
    --per_device_train_batch_size 1 --gradient_accumulation_steps 4 \
    --train_file /data/TRAIN.jsonl --val_file /data/VAL.jsonl \
    --cpt_adapter auto --cpt_dir /ckpt/g4_31b_cpt --output_dir /ckpt/g4_31b_sft_r64 --resume auto

# SFT ablation without CPT: 
sbatch --gpus-per-node=1 scripts/train.sh --stage sft --model 31b --lora_r 64 --lora_alpha 64 \
    --learning_rate 1e-5 --warmup_ratio 0.01 --num_train_epochs 2 \
    --per_device_train_batch_size 1 --gradient_accumulation_steps 4 \
    --train_file /data/TRAIN.jsonl --val_file /data/VAL.jsonl \
    --cpt_adapter none --output_dir /ckpt/g4_31b_sft_nocpt --resume auto
```

For the LoRA rank sweep, rerun step 4 with `--lora_r 64` or `--lora_r 128` (and the same `--lora_alpha`). For each run, the paper uses the checkpoint with the lowest validation perplexity.

Without SLURM, `bash scripts/train.sh ...` runs `torchrun --standalone` on all local GPUs.

## Notes

- `--resume auto` picks the latest `checkpoint-N` in `--output_dir`, or starts fresh if there is none. A resumed run keeps its LR schedule, W&B run id and CPT adapter from `trainer_state.json`.
- In SFT, the CPT adapter is merged into the Gemma 4 weights first, and a new LoRA adapter is trained on top.
- SFT trains `embed_tokens`/`lm_head` fully by default, as in the paper. Pass `--modules_to_save` with no values to train LoRA only.
- At the end of SFT, a merged full model is saved in `checkpoint-N/merged_model`. Turn this off with `--no-save_merged`.
- `--keep_checkpoints_after N` keeps every checkpoint from step N onward, outside the `--save_total_limit` rotation.
