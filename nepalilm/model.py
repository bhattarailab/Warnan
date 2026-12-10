import logging
from typing import Optional

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from nepalilm.config import Config

logger = logging.getLogger(__name__)

NON_TEXT_MODULES = ("vision_tower", "multi_modal_projector", "audio_tower", "embed_vision", "embed_audio")


def load_tokenizer(cfg: Config):
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_name_or_path, token=cfg.hf_token, cache_dir=cfg.hf_cache_dir
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _attn_implementation(use_flash: bool) -> str:
    if use_flash:
        try:
            import flash_attn  # noqa: F401
            return "flash_attention_2"
        except ImportError:
            pass
    return "sdpa"


def load_base_model(cfg: Config):
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name_or_path,
        token=cfg.hf_token,
        cache_dir=cfg.hf_cache_dir,
        dtype=torch.bfloat16,
        attn_implementation=_attn_implementation(cfg.flash_attention),
    )
    logger.info(f"Loaded {type(model).__name__} | attention: {model.config._attn_implementation}")
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model


def _text_linears(model, suffixes) -> list:
    names = [
        name for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and name.rsplit(".", 1)[-1] in suffixes
        and not any(part in NON_TEXT_MODULES for part in name.split("."))
    ]
    if not names:
        raise ValueError(f"No LoRA targets matched {sorted(suffixes)} in {type(model).__name__}.")
    return names


def build_model(cfg: Config, resume_adapter: Optional[str] = None, cpt_adapter: Optional[str] = None):
    model = load_base_model(cfg)

    if cpt_adapter:
        logger.info(f"Merging CPT adapter: {cpt_adapter}")
        model = PeftModel.from_pretrained(model, cpt_adapter).merge_and_unload()

    if resume_adapter:
        logger.info(f"Resuming adapter: {resume_adapter}")
        return PeftModel.from_pretrained(model, resume_adapter, is_trainable=True)

    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=_text_linears(model, set(cfg.target_modules)),
        modules_to_save=cfg.modules_to_save or None,
        bias="none",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return model
