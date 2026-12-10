import itertools
import logging
import os
from dataclasses import asdict

import torch
import torch.distributed as dist
import wandb
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from transformers import get_scheduler

from nepalilm.checkpoint import (
    adapter_path,
    find_latest_checkpoint,
    load_training_state,
    read_state,
    save_checkpoint,
)
from nepalilm.config import Config
from nepalilm.cpt_data import CPTCollator, load_cpt_cache
from nepalilm.grad_monitor import LoRAGradientMonitor, render_grid
from nepalilm.metrics import evaluate
from nepalilm.model import build_model, load_tokenizer
from nepalilm.sft_data import SFTCollator, build_sft_dataset, end_of_turn_id, sample_prompts

logger = logging.getLogger(__name__)


class Trainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.local_rank = int(os.environ["LOCAL_RANK"])
        self.device = torch.device("cuda", self.local_rank)
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.is_main = self.rank == 0
        self.global_step = 0
        self.epoch_pos = 0.0
        self.last_metrics = {}
        self.gen_prompts = []
        self.wandb_id = None
        self.monitor = None

    def _loader(self, dataset, batch_size, collator, train: bool) -> DataLoader:
        sampler = DistributedSampler(
            dataset, num_replicas=self.world_size, rank=self.rank, shuffle=train, seed=self.cfg.seed
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            collate_fn=collator,
            pin_memory=True,
            num_workers=self.cfg.num_workers,
            drop_last=train,
        )

    def _build_data(self):
        cfg = self.cfg
        if cfg.stage == "cpt":
            splits = load_cpt_cache(cfg.cache_dir)
            train, val = splits["train"], splits["validation"]
            collator = CPTCollator()
        else:
            build = lambda path: build_sft_dataset(
                path, self.tokenizer, cfg.max_seq_length, cfg.preprocessing_num_workers
            )
            train = build(cfg.train_file)
            val = build(cfg.val_file) if cfg.val_file else None
            collator = SFTCollator(self.tokenizer.pad_token_id)
            if cfg.log_generations_steps > 0:
                self.gen_prompts = sample_prompts(cfg.train_file, cfg.num_generations, cfg.seed)

        self.train_loader = self._loader(train, cfg.per_device_train_batch_size, collator, True)
        self.eval_loader = (
            self._loader(val, cfg.per_device_eval_batch_size, collator, False) if val is not None else None
        )
        self.steps_per_epoch = len(self.train_loader) // cfg.gradient_accumulation_steps
        if self.steps_per_epoch == 0:
            raise ValueError("Dataset too small for one optimizer step per epoch.")

    def _resolve_checkpoints(self):
        cfg = self.cfg
        resume = find_latest_checkpoint(cfg.output_dir) if cfg.resume == "auto" else cfg.resume
        state = read_state(resume) if resume else {}

        cpt = None
        if cfg.stage == "sft":
            cpt = state["cpt_adapter"] if "cpt_adapter" in state else cfg.cpt_adapter
            if cpt == "auto":
                latest = find_latest_checkpoint(cfg.cpt_dir)
                if latest is None:
                    raise FileNotFoundError(f"No checkpoint-* found in {cfg.cpt_dir}")
                cpt = adapter_path(latest)
            elif cpt == "none":
                cpt = None
        return resume, state, cpt

    def setup(self):
        cfg = self.cfg
        self.tokenizer = load_tokenizer(cfg)
        self._build_data()

        resume, state, self.cpt_adapter = self._resolve_checkpoints()
        model = build_model(
            cfg,
            resume_adapter=adapter_path(resume) if resume else None,
            cpt_adapter=self.cpt_adapter,
        ).to(self.device)

        total = sum(p.numel() for p in model.parameters())
        trainable = [p for p in model.parameters() if p.requires_grad]
        n_trainable = sum(p.numel() for p in trainable)
        if self.is_main:
            logger.info(f"Trainable params: {n_trainable:,} / {total:,} ({100 * n_trainable / total:.3f}%)")
        unfrozen = [
            n for n, p in model.named_parameters()
            if p.requires_grad and "lora_" not in n and "modules_to_save" not in n
        ]
        if unfrozen:
            raise RuntimeError(f"Base parameters are trainable: {unfrozen[:5]}")

        self.model = DDP(model, device_ids=[self.local_rank], output_device=self.local_rank)

        if cfg.grad_metrics:
            self.monitor = LoRAGradientMonitor(self.model, self.device, cfg.max_grad_norm)
            if not self.monitor.enabled:
                self.monitor = None

        self.optimizer = torch.optim.AdamW(
            trainable,
            lr=cfg.learning_rate,
            betas=(cfg.adam_beta1, cfg.adam_beta2),
            eps=cfg.adam_epsilon,
            weight_decay=cfg.weight_decay,
        )
        default_total = cfg.max_steps if cfg.max_steps > 0 else self.steps_per_epoch * cfg.num_train_epochs
        self.total_steps = state.get("total_steps") or default_total
        self.warmup_steps = state.get("warmup_steps", int(self.total_steps * cfg.warmup_ratio))
        self.scheduler = get_scheduler(
            cfg.lr_scheduler_type,
            optimizer=self.optimizer,
            num_warmup_steps=self.warmup_steps,
            num_training_steps=self.total_steps,
        )

        if resume:
            load_training_state(resume, self.optimizer, self.scheduler, self.device)
            self.global_step = state["global_step"]
            self.epoch_pos = self.global_step / self.steps_per_epoch
            if self.is_main:
                logger.info(f"Resuming from {resume} at step {self.global_step}/{self.total_steps}")

        self.tokens_per_step = (
            cfg.gradient_accumulation_steps * cfg.per_device_train_batch_size * self.world_size * cfg.max_seq_length
        )
        self._init_wandb(state.get("wandb_run_id"))

    def _init_wandb(self, run_id):
        if not self.is_main:
            return
        cfg = self.cfg
        config = {k: v for k, v in asdict(cfg).items() if k != "hf_token"}
        config.update(
            world_size=self.world_size,
            global_batch_size=cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps * self.world_size,
            total_steps=self.total_steps,
            warmup_steps=self.warmup_steps,
            cpt_adapter_resolved=self.cpt_adapter,
        )
        wandb.init(
            project=cfg.wandb_project,
            entity=cfg.wandb_entity,
            name=cfg.run_name,
            id=run_id,
            resume="allow",
            tags=[cfg.stage, cfg.model, f"r{cfg.lora_r}"],
            config=config,
        )
        self.wandb_id = wandb.run.id

    def train(self):
        self.setup()
        cfg = self.cfg
        grad_acc = cfg.gradient_accumulation_steps
        micro_per_epoch = self.steps_per_epoch * grad_acc
        start_epoch, start_step = divmod(self.global_step, self.steps_per_epoch)
        window_loss, window_n = 0.0, 0
        done = self.global_step >= self.total_steps

        for epoch in range(start_epoch, cfg.num_train_epochs):
            if done:
                break
            self.train_loader.sampler.set_epoch(epoch)
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            offset = start_step * grad_acc if epoch == start_epoch else 0
            batches = itertools.islice(self.train_loader, offset, micro_per_epoch)

            for micro, batch in enumerate(batches, start=offset):
                batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = self.model(**batch).loss
                (loss / grad_acc).backward()
                window_loss += loss.item()
                window_n += 1

                if (micro + 1) % grad_acc:
                    continue

                grad_stats = self._optimizer_step()
                self.epoch_pos = epoch + (micro + 1) / micro_per_epoch

                if self.global_step % cfg.logging_steps == 0:
                    self._log(window_loss / window_n, grad_stats)
                    window_loss, window_n = 0.0, 0
                if self.eval_loader is not None and self.global_step % cfg.eval_steps == 0:
                    self._evaluate()
                if cfg.log_generations_steps > 0 and self.global_step % cfg.log_generations_steps == 0:
                    self._log_generations()
                if self.global_step % cfg.save_steps == 0 and self.global_step < self.total_steps:
                    self._save()
                if self.global_step >= self.total_steps:
                    done = True
                    break

        if self.eval_loader is not None and self.global_step % cfg.eval_steps:
            self._evaluate()
        self._save(final=True)
        if self.is_main:
            wandb.finish()
            logger.info("Training complete.")
        dist.destroy_process_group()

    def _optimizer_step(self) -> dict:
        cfg, mon = self.cfg, self.monitor
        will_log = mon is not None and (self.global_step + 1) % cfg.logging_steps == 0
        stats = {}
        if will_log:
            grid = cfg.grad_heatmap_steps > 0 and (self.global_step + 1) % cfg.grad_heatmap_steps == 0
            stats = mon.grad_stats(want_grid=grid)

        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
        if mon is not None:
            mon.observe_norm(norm)
        if will_log and cfg.update_ratio:
            mon.snapshot()

        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)

        if will_log:
            stats.update(mon.update_stats())
            stats.update(mon.drift_stats())
            stats.update(mon.window_stats())
        self.global_step += 1
        return stats

    def _log(self, loss: float, stats: dict):
        if not self.is_main:
            return
        lr = self.scheduler.get_last_lr()[0]
        line = f"step {self.global_step}/{self.total_steps} | epoch {self.epoch_pos:.3f} | loss {loss:.4f} | lr {lr:.2e}"
        if "grad/norm" in stats:
            line += f" | grad_norm {stats['grad/norm']:.3f} | clip {stats['grad/clip_frac']:.0%}"
        logger.info(line)

        payload = {
            "train/loss": loss,
            "train/lr": lr,
            "train/epoch": self.epoch_pos,
            "train/tokens": self.global_step * self.tokens_per_step,
            "sys/gpu_mem_allocated_gb": torch.cuda.memory_allocated(self.device) / 1e9,
            "sys/gpu_mem_peak_gb": torch.cuda.max_memory_allocated(self.device) / 1e9,
        }
        grid = stats.pop("_grid", None)
        payload.update(stats)
        if grid is not None:
            payload["grad/heatmap"] = wandb.Image(render_grid(grid))
        wandb.log(payload, step=self.global_step)

    def _evaluate(self):
        self.last_metrics = evaluate(self.model.module, self.eval_loader, self.device, self.cfg.max_eval_batches)
        if self.is_main:
            m = self.last_metrics
            logger.info(
                f"eval step {self.global_step} | loss {m['eval/loss']:.4f} | "
                f"ppl {m['eval/perplexity']:.3f} | acc {m['eval/token_accuracy']:.4f}"
            )
            wandb.log(m, step=self.global_step)

    @torch.no_grad()
    def _log_generations(self):
        if not self.is_main or not self.gen_prompts:
            return
        model = self.model.module
        model.eval()
        eos = [self.tokenizer.eos_token_id]
        eot = end_of_turn_id(self.tokenizer)
        if eot is not None:
            eos.append(eot)

        rows = []
        for prompt in self.gen_prompts:
            text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.device)
            out = model.generate(
                **inputs,
                max_new_tokens=self.cfg.max_new_tokens,
                do_sample=False,
                eos_token_id=eos,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            reply = self.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            rows.append([self.global_step, prompt, reply])

        wandb.log(
            {"sft/generations": wandb.Table(columns=["step", "prompt", "generation"], data=rows)},
            step=self.global_step,
        )
        model.train()

    def _save(self, final: bool = False):
        if not self.is_main:
            return
        cfg = self.cfg
        save_checkpoint(
            self.model.module,
            self.optimizer,
            self.scheduler,
            self.tokenizer,
            cfg.output_dir,
            self.global_step,
            state={
                "stage": cfg.stage,
                "model": cfg.model_name_or_path,
                "epoch": self.epoch_pos,
                "total_steps": self.total_steps,
                "warmup_steps": self.warmup_steps,
                "grad_acc": cfg.gradient_accumulation_steps,
                "cpt_adapter": self.cpt_adapter,
                "wandb_run_id": self.wandb_id,
                "metrics": self.last_metrics,
            },
            merged=final and cfg.save_merged,
            limit=cfg.save_total_limit,
            keep_after=cfg.keep_checkpoints_after,
        )
