import argparse
import os
from dataclasses import dataclass, field, fields
from typing import List, Optional, Union, get_args, get_origin, get_type_hints

MODELS = {
    "12b": "google/gemma-4-12b",
    "31b": "google/gemma-4-31b",
}

STAGE_DEFAULTS = {
    "cpt": {
        "lora_r": 64,
        "learning_rate": 5e-5,
        "num_train_epochs": 1,
        "gradient_accumulation_steps": 16,
        "save_steps": 100,
        "eval_steps": 200,
        "modules_to_save": [],
        "save_merged": False,
        "log_generations_steps": 0,
    },
    "sft": {
        "lora_r": 32,
        "learning_rate": 1e-5,
        "num_train_epochs": 4,
        "gradient_accumulation_steps": 4,
        "save_steps": 500,
        "eval_steps": 500,
        "modules_to_save": ["embed_tokens", "lm_head"],
        "save_merged": True,
        "log_generations_steps": 500,
    },
}

CHOICES = {"stage": list(STAGE_DEFAULTS), "model": list(MODELS)}


@dataclass
class Config:
    stage: str = "sft"
    model: str = "12b"
    model_name_or_path: Optional[str] = None
    hf_token: Optional[str] = None
    hf_cache_dir: Optional[str] = None
    flash_attention: bool = True
    gradient_checkpointing: bool = True

    data_dir: Optional[str] = None
    cache_dir: Optional[str] = None
    train_split: float = 0.99
    train_file: Optional[str] = None
    val_file: Optional[str] = None
    max_seq_length: int = 2048
    preprocessing_num_workers: int = 32

    lora_r: Optional[int] = None
    lora_alpha: Optional[int] = None
    lora_dropout: float = 0.1
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    ])
    modules_to_save: Optional[List[str]] = None

    cpt_adapter: Optional[str] = None
    cpt_dir: Optional[str] = None

    output_dir: Optional[str] = None
    run_name: Optional[str] = None
    resume: Optional[str] = None
    save_steps: Optional[int] = None
    save_total_limit: int = 5
    keep_checkpoints_after: Optional[int] = None
    save_merged: Optional[bool] = None

    num_train_epochs: Optional[int] = None
    max_steps: int = -1
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: Optional[int] = None
    learning_rate: Optional[float] = None
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.07
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0

    logging_steps: int = 10
    eval_steps: Optional[int] = None
    max_eval_batches: Optional[int] = None
    log_generations_steps: Optional[int] = None
    num_generations: int = 4
    max_new_tokens: int = 200
    grad_metrics: bool = True
    update_ratio: bool = True
    grad_heatmap_steps: int = 100

    wandb_project: Optional[str] = None
    wandb_entity: Optional[str] = None
    seed: int = 42
    num_workers: int = 4


def _unwrap(tp):
    if get_origin(tp) is Union:
        return next(a for a in get_args(tp) if a is not type(None))
    return tp


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LoRA CPT / SFT for Gemma-4 on Nepali")
    hints = get_type_hints(Config)
    for f in fields(Config):
        tp = _unwrap(hints[f.name])
        name = f"--{f.name}"
        if tp is bool:
            p.add_argument(name, action=argparse.BooleanOptionalAction, default=None)
        elif get_origin(tp) is list:
            p.add_argument(name, nargs="*", default=None)
        else:
            p.add_argument(name, type=tp, default=None, choices=CHOICES.get(f.name))
    return p


def config_from_args(args: argparse.Namespace, **overrides) -> Config:
    names = {f.name for f in fields(Config)}
    values = {k: v for k, v in vars(args).items() if k in names and v is not None}
    values.update(overrides)
    cfg = Config(**values)

    for k, v in STAGE_DEFAULTS[cfg.stage].items():
        if getattr(cfg, k) is None:
            setattr(cfg, k, v)

    cfg.lora_alpha = cfg.lora_alpha or cfg.lora_r
    tag = f"gemma4_{cfg.model}_{cfg.stage}_r{cfg.lora_r}"
    cfg.model_name_or_path = cfg.model_name_or_path or MODELS[cfg.model]
    cfg.hf_token = cfg.hf_token or os.environ.get("HF_TOKEN")
    cfg.run_name = cfg.run_name or tag
    cfg.output_dir = cfg.output_dir or os.path.join("outputs", tag)
    cfg.wandb_project = cfg.wandb_project or f"nepali_gemma4_{cfg.model}_{cfg.stage}"

    _validate(cfg)
    return cfg


def _validate(cfg: Config) -> None:
    if cfg.stage == "cpt" and not cfg.cache_dir:
        raise ValueError("CPT needs --cache_dir (built by nepalilm.pretokenize).")
    if cfg.stage == "sft":
        if not cfg.train_file:
            raise ValueError("SFT needs --train_file (messages-format JSONL).")
        if cfg.cpt_adapter is None:
            raise ValueError("SFT needs --cpt_adapter PATH | auto | none.")
        if cfg.cpt_adapter == "auto" and not cfg.cpt_dir:
            raise ValueError("--cpt_adapter auto needs --cpt_dir.")


def parse_config(argv=None) -> Config:
    return config_from_args(build_parser().parse_args(argv))
