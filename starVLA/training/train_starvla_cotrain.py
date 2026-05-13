# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License"); 
# Implemented by [Jinhui YE / HKUST University] in [2025].


"""
StarVLA’s trainer is built directly on native PyTorch + Accelerate + DeepSpeed, keeping the loop explicit and easy to hack.
Conventions:
1. Store runtime state in dicts where possible (simplifies data info, procesing info, config, etc).  
2. Use multiple dataloaders to adapt heterogeneous data types / task mixtures.  
3. Put each training strategy in its own `trainer_*.py` file (avoid large if‑else chains).  
"""

# Standard Library
import argparse
import json
import os
import faulthandler
import signal
from datetime import timedelta
from pathlib import Path
from typing import Tuple
from torch.utils.data import DataLoader
import numpy as np
import time

# Third-Party Libraries
import torch
import torch.distributed as dist
import wandb
import yaml
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate.logging import get_logger
from accelerate.utils import InitProcessGroupKwargs, set_seed
from omegaconf import OmegaConf
from tqdm import tqdm
from transformers import AutoProcessor, get_scheduler

# Local Modules
from starVLA.dataloader import build_dataloader
from starVLA.training.trainer_utils.trainer_tools import normalize_dotlist_args
from starVLA.model.framework import build_framework
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils
from starVLA.training.trainer_utils.trainer_tools import build_param_lr_groups
from starVLA.training.trainer_utils.config_tracker import wrap_config, AccessTrackedConfig

deepspeed_plugin = DeepSpeedPlugin()
ddp_timeout_minutes = int(os.getenv("STARVLA_DDP_TIMEOUT_MINUTES", "30"))
process_group_kwargs = InitProcessGroupKwargs(timeout=timedelta(minutes=ddp_timeout_minutes))
accelerator = Accelerator(deepspeed_plugin=deepspeed_plugin, kwargs_handlers=[process_group_kwargs])
accelerator.print(accelerator.state)

# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"


# Initialize Overwatch =>> Wraps `logging.Logger`
logger = get_logger(__name__)

try:
    faulthandler.register(signal.SIGUSR1, all_threads=True)
except Exception:
    pass


def _stage_print(message: str) -> None:
    enabled = os.environ.get("STARVLA_STAGE_DEBUG", "0").lower() in {"1", "true", "yes", "y"}
    if not enabled:
        return
    try:
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else int(os.environ.get("RANK", -1))
    except Exception:
        rank = int(os.environ.get("RANK", -1))
    print(f"[STARVLA_STAGE][rank={rank}][{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def load_fast_tokenizer():
    fast_tokenizer = AutoProcessor.from_pretrained("physical-intelligence/fast", trust_remote_code=True)
    return fast_tokenizer


def setup_directories(cfg) -> Path:
    """create output directory and save config"""
    cfg.output_dir = os.path.join(cfg.run_root_dir, cfg.run_id)
    output_dir = Path(cfg.output_dir)

    if not dist.is_initialized() or dist.get_rank() == 0:
        # create output directory and checkpoint directory
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir / "checkpoints", exist_ok=True)

        # # save config
        # OmegaConf.save(cfg, output_dir / "config.yaml")
        # with open(output_dir / "config.yaml", "r") as f_yaml, open(output_dir / "config.json", "w") as f_json:
        #     yaml_cfg = yaml.safe_load(f_yaml)
        #     json.dump(yaml_cfg, f_json, indent=2)

    return output_dir


def prepare_data(cfg, accelerator, output_dir) -> Tuple[DataLoader, DataLoader]:
    """prepare training data"""
    logger.info(f"Creating VLA Dataset with Mixture `{cfg.datasets.vla_data.data_mix}`")
    print(f"[STARVLA_STAGE][rank={accelerator.process_index}] prepare_data dataset_py={cfg.datasets.vla_data.dataset_py!r}", flush=True)
    _stage_print("prepare_data before build_vla_dataloader")
    vla_train_dataloader = build_dataloader(cfg=cfg, dataset_py=cfg.datasets.vla_data.dataset_py)
    print(f"[STARVLA_STAGE][rank={accelerator.process_index}] prepare_data dataloader_type={type(vla_train_dataloader).__name__ if vla_train_dataloader is not None else None}", flush=True)
    _stage_print("prepare_data after build_vla_dataloader")

    vlm_enabled = bool(cfg.datasets.vlm_data.get("enabled", True))
    if vlm_enabled:
        _stage_print("prepare_data before build_vlm_dataloader")
        vlm_train_dataloader = build_dataloader(cfg=cfg, dataset_py=cfg.datasets.vlm_data.dataset_py)
        _stage_print("prepare_data after build_vlm_dataloader")
    else:
        logger.info("Skipping VLM dataloader because datasets.vlm_data.enabled=false")
        vlm_train_dataloader = None

    accelerator.dataloader_config.dispatch_batches = False
    if os.getenv("STARVLA_PREPARE_DATA_BARRIER", "false").lower() in {"1", "true", "yes"}:
        if dist.is_initialized():
            if dist.get_backend() == "nccl" and torch.cuda.is_available():
                dist.barrier(device_ids=[accelerator.local_process_index])
            else:
                dist.barrier()

    return vla_train_dataloader, vlm_train_dataloader


def setup_optimizer_and_scheduler(model, cfg) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
    """set optimizer and learning rate scheduler"""
    # initialize optimizer
    param_groups = build_param_lr_groups(model=model, cfg=cfg)
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.trainer.learning_rate.base,
        betas=tuple(cfg.trainer.optimizer.betas),
        weight_decay=cfg.trainer.optimizer.weight_decay,
        eps=cfg.trainer.optimizer.eps,
    )

    # print optimizer group information
    if dist.is_initialized() and dist.get_rank() == 0:
        for i, group in enumerate(optimizer.param_groups):
            logger.info(f"LR Group {group['name']}: lr={group['lr']}, num_params={len(group['params'])}")

    # initialize learning rate scheduler
    lr_scheduler = get_scheduler(
        name=cfg.trainer.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=cfg.trainer.num_warmup_steps,
        num_training_steps=cfg.trainer.max_train_steps,
        scheduler_specific_kwargs=cfg.trainer.scheduler_specific_kwargs,  # minimum learning rate
    )

    return optimizer, lr_scheduler


class VLAMTrainer(TrainerUtils):
    def __init__(self, cfg, model, vla_train_dataloader, vlm_train_dataloader, optimizer, lr_scheduler, accelerator):
        self.config = cfg
        self.model = model
        self.vla_train_dataloader = vla_train_dataloader
        self.vlm_train_dataloader = vlm_train_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator

        # training status tracking
        self.completed_steps = 0
        self.total_batch_size = self._calculate_total_batch_size()

    def prepare_training(self):
        rank = dist.get_rank() if dist.is_initialized() else 0
        seed = self.config.seed + rank if hasattr(self.config, "seed") else rank + 3047
        set_seed(seed)

        # load pretrained weights
        if hasattr(self.config.trainer, "pretrained_checkpoint") and self.config.trainer.pretrained_checkpoint:
            pretrained_checkpoint = self.config.trainer.pretrained_checkpoint
            reload_modules = (
                self.config.trainer.reload_modules if hasattr(self.config.trainer, "reload_modules") else None
            )
            self.model = self.load_pretrained_backbones(self.model, pretrained_checkpoint, reload_modules=reload_modules)

        # freeze parameters
        freeze_modules = (
            self.config.trainer.freeze_modules
            if (self.config and hasattr(self.config.trainer, "freeze_modules"))
            else None
        )
        self.model = self.freeze_backbones(self.model, freeze_modules=freeze_modules)

        #  print trainable parameters of the model
        self.print_trainable_parameters(self.model)

        # initialize distributed training components
        _stage_print("prepare_training: before setup_distributed_training")
        original_vla_train_dataloader = self.vla_train_dataloader
        original_vlm_train_dataloader = self.vlm_train_dataloader
        keep_dataloader_for_smoke = os.getenv("STARVLA_SMOKE_KEEP_DATALOADER", "0").lower() in {"1", "true", "yes"}
        if keep_dataloader_for_smoke:
            print(f"[STARVLA_STAGE][rank={rank}] keeping dataloaders outside accelerator.prepare for smoke run", flush=True)
            self.model, self.optimizer = self.setup_distributed_training(
                self.accelerator, self.model, self.optimizer
            )
        elif self.vlm_train_dataloader is None:
            self.model, self.optimizer, self.vla_train_dataloader = self.setup_distributed_training(
                self.accelerator, self.model, self.optimizer, self.vla_train_dataloader
            )
        else:
            self.model, self.optimizer, self.vla_train_dataloader, self.vlm_train_dataloader = (
                self.setup_distributed_training(
                    self.accelerator, self.model, self.optimizer, self.vla_train_dataloader, self.vlm_train_dataloader
                )
            )

        if self.vla_train_dataloader is None and original_vla_train_dataloader is not None:
            print(
                f"[STARVLA_STAGE][rank={rank}] "
                "setup_distributed_training returned None for VLA dataloader; restoring original dataloader for smoke run",
                flush=True,
            )
            self.vla_train_dataloader = original_vla_train_dataloader
        if self.vlm_train_dataloader is None and original_vlm_train_dataloader is not None:
            print(
                f"[STARVLA_STAGE][rank={rank}] "
                "setup_distributed_training returned None for VLM dataloader; restoring original dataloader for smoke run",
                flush=True,
            )
            self.vlm_train_dataloader = original_vlm_train_dataloader

        _stage_print("prepare_training: after setup_distributed_training")
        self._init_wandb()
        self._init_checkpointing()

    def _calculate_total_batch_size(self):
        """calculate global batch size"""
        return (
            self.config.datasets.vla_data.per_device_batch_size
            * self.accelerator.num_processes
            * self.accelerator.gradient_accumulation_steps
        )

    def _init_wandb(self):
        """initialize Weights & Biases"""
        if self.accelerator.is_main_process:
            wandb.init(
                name=self.config.run_id,
                dir=os.path.join(self.config.output_dir, "wandb"),
                project=self.config.wandb_project,
                entity=self.config.wandb_entity,
                group="vla-train",
            )

    def _init_checkpointing(self):
        """initialize checkpoint directory"""
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        pretrained_checkpoint = getattr(self.config.trainer, "pretrained_checkpoint", None)
        is_resume = getattr(self.config.trainer, "is_resume", False)

        # resume training state
        if pretrained_checkpoint and is_resume:
            self._load_checkpoint(self.config.resume_from_checkpoint)

    def _load_checkpoint(self, checkpoint_path):
        """load checkpoint"""
        self.accelerator.load_state(checkpoint_path)
        self.accelerator.print(f"Resumed from checkpoint: {checkpoint_path}")

    def _save_checkpoint(self):
        """save current training state"""

        if self.accelerator.is_main_process:

            checkpoint_path = os.path.join(self.checkpoint_dir, f"steps_{self.completed_steps}")
            # save model state
            state_dict = self.accelerator.get_state_dict(self.model)
            torch.save(state_dict, checkpoint_path + "_pytorch_model.pt")

            # save training metadata
            summary_data = {
                "steps": self.completed_steps,
            }
            with open(os.path.join(self.config.output_dir, "summary.jsonl"), "a") as f:
                f.write(json.dumps(summary_data) + "\n")
            self.accelerator.print(f"✅ Checkpoint saved at {checkpoint_path}")

            # ✅ Save accessed configuration only
            if isinstance(self.config, AccessTrackedConfig):
                logger.info("📊 Saving accessed configuration...")
                output_dir = Path(self.config.output_dir)
                # self.config.save_accessed_config(
                #     output_dir / "config.json", 
                #     use_original_values=False
                # )
                self.config.save_accessed_config(
                    output_dir / "config.yaml", 
                    use_original_values=False 
                )
                logger.info("✅ Configuration files saved")

        self.accelerator.wait_for_everyone()


    def _probe_enabled(self):
        return os.environ.get("STARVLA_FORMAL_PROBE", "0").lower() in {"1", "true", "yes", "y"}

    def _probe_steps(self):
        max_steps = int(self.config.trainer.max_train_steps)
        percent_steps = {0, max(1, max_steps // 100), max(1, max_steps // 10), max(1, max_steps * 30 // 100), max(1, max_steps * 60 // 100), max_steps}
        every = int(os.environ.get("STARVLA_PROBE_EVERY_N_STEPS", "100"))
        every_steps = set(range(0, max_steps + 1, every)) if every > 0 else set()
        return percent_steps | every_steps

    def _should_probe(self):
        return self._probe_enabled() and int(self.completed_steps) in self._probe_steps()

    def _probe_group_name(self, name):
        if "visual" in name:
            parts = name.split(".")
            for key in ("blocks", "layers", "encoder"):
                if key in parts:
                    idx = parts.index(key)
                    if idx + 1 < len(parts) and parts[idx + 1].isdigit():
                        return f"visual.{key}.{parts[idx + 1]}"
            return "visual.other"
        if "action_model" in name:
            return "action_model"
        parts = name.split(".")
        if "language_model" in parts and "layers" in parts:
            idx = parts.index("layers")
            if idx + 1 < len(parts) and parts[idx + 1].isdigit():
                return f"language_model.layers.{parts[idx + 1]}"
        if "model" in parts and "layers" in parts and "visual" not in parts:
            idx = parts.index("layers")
            if idx + 1 < len(parts) and parts[idx + 1].isdigit():
                return f"language_model.layers.{parts[idx + 1]}"
        if any(k in name for k in ("lm_head", "embed_tokens", "language_model.model.norm")):
            return "language_model.other"
        return None

    def _collect_probe_stats(self, keep_grads=False):
        stats = {}
        grads = {} if keep_grads else None
        for name, param in self.model.named_parameters():
            group = self._probe_group_name(name)
            if group is None:
                continue
            if group not in stats:
                stats[group] = {"grad_sq": 0.0, "weight_sq": 0.0, "param_count": 0, "trainable_count": 0}
            st = stats[group]
            st["param_count"] += int(param.numel())
            if param.requires_grad:
                st["trainable_count"] += int(param.numel())
            st["weight_sq"] += float(torch.sum(param.detach().float() ** 2).item())
            if param.grad is not None:
                g = param.grad.detach().float()
                st["grad_sq"] += float(torch.sum(g ** 2).item())
                if keep_grads and "visual" in name:
                    grads[name] = g.cpu().clone()
        return stats, grads

    def _write_probe_jsonl(self, filename, rows):
        if not self.accelerator.is_main_process:
            return
        log_dir = Path(self.config.output_dir) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / filename
        with path.open("a") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")

    def _log_layer_signals_probe(self, tag="mixed"):
        if not self._should_probe():
            return
        stats, _ = self._collect_probe_stats(keep_grads=False)
        rows = []
        for group, st in sorted(stats.items()):
            grad_norm = float(st["grad_sq"] ** 0.5)
            weight_norm = float(st["weight_sq"] ** 0.5)
            rows.append({
                "step": int(self.completed_steps),
                "tag": tag,
                "group": group,
                "grad_norm_param": grad_norm,
                "weight_norm": weight_norm,
                "grad_to_weight_ratio": grad_norm / max(weight_norm, 1e-12),
                "param_count": st["param_count"],
                "trainable_count": st["trainable_count"],
                "probe_every_n_steps": int(os.environ.get("STARVLA_PROBE_EVERY_N_STEPS", "100")),
            })
        self._write_probe_jsonl("layer_signals.jsonl", rows)

    def _log_grad_conflict_probe(self, vla_grads):
        if not self._should_probe() or not vla_grads:
            return
        grouped = {}
        for name, param in self.model.named_parameters():
            if name not in vla_grads or param.grad is None:
                continue
            group = self._probe_group_name(name)
            if group is None:
                continue
            total = param.grad.detach().float().cpu()
            vla = vla_grads[name]
            vlm = total - vla
            g = grouped.setdefault(group, {"dot": 0.0, "vla_sq": 0.0, "vlm_sq": 0.0, "param_count": 0})
            g["dot"] += float(torch.sum(vla * vlm).item())
            g["vla_sq"] += float(torch.sum(vla ** 2).item())
            g["vlm_sq"] += float(torch.sum(vlm ** 2).item())
            g["param_count"] += int(param.numel())
        rows = []
        for group, g in sorted(grouped.items()):
            denom = max((g["vla_sq"] * g["vlm_sq"]) ** 0.5, 1e-12)
            cosine = g["dot"] / denom
            rows.append({
                "step": int(self.completed_steps),
                "group": group,
                "grad_cosine_vqa_vla": cosine,
                "conflict_rate": float(cosine < 0.0),
                "conflict_severity": max(0.0, -cosine),
                "grad_norm_vla": float(g["vla_sq"] ** 0.5),
                "grad_norm_vqa": float(g["vlm_sq"] ** 0.5),
                "param_count": g["param_count"],
                "probe_every_n_steps": int(os.environ.get("STARVLA_PROBE_EVERY_N_STEPS", "100")),
            })
        self._write_probe_jsonl("grad_conflict.jsonl", rows)


    def _ensure_probe_hooks(self):
        if getattr(self, "_probe_hooks_registered", False):
            return
        self._probe_hooks_registered = True
        self._probe_phase = None
        self._probe_capture = None

        def make_hook(param_name, group_name):
            def hook(grad):
                capture = getattr(self, "_probe_capture", None)
                phase = getattr(self, "_probe_phase", None)
                if capture is None or phase is None or grad is None:
                    return grad
                grouped = capture.setdefault("groups", {})
                st = grouped.setdefault(group_name, {"vla_sq": 0.0, "vlm_sq": 0.0, "dot": 0.0})
                g = grad.detach().float()
                g_sq = float(torch.sum(g ** 2).item())
                if phase == "vla":
                    st["vla_sq"] += g_sq
                    if "visual" in param_name:
                        capture.setdefault("vla_grads", {})[param_name] = g.cpu().clone()
                elif phase == "vlm":
                    st["vlm_sq"] += g_sq
                    vla = capture.setdefault("vla_grads", {}).get(param_name)
                    if vla is not None:
                        st["dot"] += float(torch.sum(vla * g.cpu()).item())
                return grad
            return hook

        for name, param in self.model.named_parameters():
            group = self._probe_group_name(name)
            if group is not None and param.requires_grad:
                param.register_hook(make_hook(name, group))

    def _begin_probe_capture(self):
        if not self._should_probe():
            self._probe_capture = None
            self._probe_phase = None
            return False
        self._ensure_probe_hooks()
        meta = {}
        for name, param in self.model.named_parameters():
            group = self._probe_group_name(name)
            if group is None:
                continue
            st = meta.setdefault(group, {"weight_sq": 0.0, "param_count": 0, "trainable_count": 0})
            st["param_count"] += int(param.numel())
            if param.requires_grad:
                st["trainable_count"] += int(param.numel())
            st["weight_sq"] += float(torch.sum(param.detach().float() ** 2).item())
        self._probe_capture = {"step": int(self.completed_steps), "groups": {}, "meta": meta, "vla_grads": {}}
        return True

    def _log_layer_signals_probe(self, tag="mixed"):
        capture = getattr(self, "_probe_capture", None)
        if capture is None:
            return
        rows = []
        for group, meta in sorted(capture.get("meta", {}).items()):
            grads = capture.get("groups", {}).get(group, {})
            vla_sq = float(grads.get("vla_sq", 0.0))
            vlm_sq = float(grads.get("vlm_sq", 0.0))
            dot = float(grads.get("dot", 0.0))
            mixed_sq = max(vla_sq + vlm_sq + 2.0 * dot, 0.0)
            grad_norm = float(mixed_sq ** 0.5)
            weight_norm = float(meta["weight_sq"] ** 0.5)
            rows.append({
                "step": int(capture.get("step", self.completed_steps)),
                "tag": tag,
                "group": group,
                "grad_norm_param": grad_norm,
                "grad_norm_vla": float(vla_sq ** 0.5),
                "grad_norm_vlm": float(vlm_sq ** 0.5),
                "weight_norm": weight_norm,
                "grad_to_weight_ratio": grad_norm / max(weight_norm, 1e-12),
                "vla_grad_to_weight_ratio": float(vla_sq ** 0.5) / max(weight_norm, 1e-12),
                "vlm_grad_to_weight_ratio": float(vlm_sq ** 0.5) / max(weight_norm, 1e-12),
                "param_count": meta["param_count"],
                "trainable_count": meta["trainable_count"],
                "probe_every_n_steps": int(os.environ.get("STARVLA_PROBE_EVERY_N_STEPS", "100")),
                "probe_source": "param_backward_hook",
            })
        self._write_probe_jsonl("layer_signals.jsonl", rows)

    def _log_grad_conflict_probe(self, vla_grads=None):
        capture = getattr(self, "_probe_capture", None)
        if capture is None:
            return
        rows = []
        for group, grads in sorted(capture.get("groups", {}).items()):
            vla_sq = float(grads.get("vla_sq", 0.0))
            vlm_sq = float(grads.get("vlm_sq", 0.0))
            if vla_sq <= 0.0 or vlm_sq <= 0.0:
                continue
            dot = float(grads.get("dot", 0.0))
            denom = max((vla_sq * vlm_sq) ** 0.5, 1e-12)
            cosine = dot / denom
            rows.append({
                "step": int(capture.get("step", self.completed_steps)),
                "group": group,
                "grad_cosine_vqa_vla": cosine,
                "relationship": "complement" if cosine >= 0.0 else "competition",
                "conflict_rate": float(cosine < 0.0),
                "conflict_severity": max(0.0, -cosine),
                "grad_norm_vla": float(vla_sq ** 0.5),
                "grad_norm_vqa": float(vlm_sq ** 0.5),
                "probe_every_n_steps": int(os.environ.get("STARVLA_PROBE_EVERY_N_STEPS", "100")),
                "probe_source": "param_backward_hook",
            })
        self._write_probe_jsonl("grad_conflict.jsonl", rows)

    def _log_metrics(self, metrics):
        """record training metrics"""
        if (
            self.completed_steps % self.config.trainer.logging_frequency == 0
        ):  # some parameters should be initialized for the class
            if dist.get_rank() == 0:

                # add learning rate
                metrics["learning_rate"] = self.lr_scheduler.get_last_lr()[0]

                # add epoch information
                metrics["epoch"] = round(self.completed_steps / len(self.vla_train_dataloader), 2)

                # record to W&B
                wandb.log(metrics, step=self.completed_steps)
                # debug output
                logger.info(f"Step {self.completed_steps}, Loss: {metrics})")

    def _create_data_iterators(self):
        """create data iterators"""
        self.vla_iter = iter(self.vla_train_dataloader)
        self.vlm_iter = iter(self.vlm_train_dataloader) if self.vlm_train_dataloader is not None else None

    def _get_next_batch(self):
        """get next batch (automatically handle data loop)"""
        try:
            _stage_print("get_next_batch: before next(vla_iter)")
            batch_vla = next(self.vla_iter)
            _stage_print("get_next_batch: after next(vla_iter)")
        except StopIteration:
            # check if there is self.vla_epoch_count
            if not hasattr(self, "vla_epoch_count"):
                self.vla_epoch_count = 0
            self.vla_iter, self.vla_epoch_count = TrainerUtils._reset_dataloader(
                self.vla_train_dataloader, self.vla_epoch_count
            )
            batch_vla = next(self.vla_iter)

        batch_vlm = None
        if self.vlm_iter is not None:
            try:
                batch_vlm = next(self.vlm_iter)
            except StopIteration:
                if not hasattr(self, "vlm_epoch_count"):
                    self.vlm_epoch_count = 0
                self.vlm_iter, self.vlm_epoch_count = self._reset_dataloader(self.vlm_train_dataloader, self.vlm_epoch_count)
                batch_vlm = next(self.vlm_iter)

        return batch_vla, batch_vlm

    def _average_metrics_across_ranks(self, metrics):
        """Average scalar metrics across all distributed ranks before logging."""
        if not (dist.is_available() and dist.is_initialized()):
            return metrics
        averaged = {}
        for key, value in metrics.items():
            metric = torch.tensor(float(value), device=self.accelerator.device, dtype=torch.float32)
            dist.all_reduce(metric, op=dist.ReduceOp.AVG)
            averaged[key] = metric.item()
        return averaged

    def train(self):
        """execute training loop"""
        # print training config
        self._log_training_config()

        # prepare data iterators
        _stage_print("train: before create_data_iterators")
        self._create_data_iterators()
        _stage_print("train: after create_data_iterators")

        # create progress bar
        progress_bar = tqdm(
            range(self.config.trainer.max_train_steps), disable=not self.accelerator.is_local_main_process
        )

        # Align all ranks before the first step so cold-start skew (wandb init,
        # optimizer init on rank 0, dataloader prefetch) does not push the first
        # NCCL allreduce past its watchdog timeout.
        if dist.is_initialized():
            if self.accelerator.is_main_process:
                logger.info(">> Pre-train barrier: waiting for all ranks to reach training loop ...")
            dist.barrier()
            if self.accelerator.is_main_process:
                logger.info(">> Pre-train barrier passed, entering main loop.")

        # main training loop
        while self.completed_steps < self.config.trainer.max_train_steps:
            _stage_print(f"train_loop: step={self.completed_steps} before get_next_batch")
            # get data batch
            t_start_data = time.perf_counter()
            batch_vla, batch_vlm = self._get_next_batch()
            t_end_data = time.perf_counter()
            _stage_print(f"train_loop: step={self.completed_steps} after get_next_batch data_time={t_end_data - t_start_data:.3f}")
            # execute training step
            _stage_print(f"train_loop: step={self.completed_steps} before train_step")
            t_start_model = time.perf_counter()
            step_metrics = self._train_step(batch_vla, batch_vlm)
            t_end_model = time.perf_counter()
            _stage_print(f"train_loop: step={self.completed_steps} after train_step model_time={t_end_model - t_start_model:.3f}")
            # update progress
            if self.accelerator.sync_gradients:
                progress_bar.update(1)
                self.completed_steps += 1
            
            if self.accelerator.is_local_main_process:
                progress_bar.set_postfix(
                        {
                            "data_times": f"{t_end_data - t_start_data:.3f}",
                            "model_times": f"{t_end_model - t_start_model:.3f}",
                        }
                    )

            # evaluate model
            if self.completed_steps % self.config.trainer.eval_interval == 0:
                step_metrics = self.eval_action_model(step_metrics)

            # record metrics
            step_metrics["data_time"] = t_end_data - t_start_data
            step_metrics["model_time"] = t_end_model - t_start_model
            self._log_metrics(step_metrics)

            # save checkpoint
            if self.completed_steps % self.config.trainer.save_interval == 0 and self.completed_steps > 0:
                self._save_checkpoint()

                dist.barrier()  # ensure all processes are synchronized, avoid timeout

            # check termination condition
            if self.completed_steps >= self.config.trainer.max_train_steps:
                break

        # training end processing
        self._finalize_training()

        # execute evaluation step

    def eval_action_model(self, step_metrics: dict = None) -> float:
        """
        Evaluate the model on the given dataset using the specified metric function.

        :param eval_dataset: List of evaluation samples, each containing 'image', 'instruction', and 'action'.
        :param metric_fn: Function to compute the distance between predicted and ground truth actions.
        :return: Average metric score across the evaluation dataset.
        """

        if self.accelerator.is_main_process:

            examples, vlm_data = self._get_next_batch()

            score = 0.0
            num_samples = len(examples)
            if isinstance(examples, list):
                actions = [example["action"] for example in examples]  # label
            else:
                actions = examples["actions"]  # label

            # Predict actions using the model
            output_dict = self.model.predict_action(
                examples=examples
            )

            normalized_actions = output_dict["normalized_actions"]  # B, T, D

            actions = np.array(actions)  # convert actions to numpy.ndarray
            # B, Chunk, dim = actions.shape
            num_pots = np.prod(actions.shape)
            # Compute the metric score
            score = TrainerUtils.euclidean_distance(normalized_actions, actions)
            average_score = score / num_pots
            step_metrics["mse_score"] = average_score

        dist.barrier()
        return step_metrics

    def _log_training_config(self):
        """record training config"""
        if self.accelerator.is_main_process:
            logger.info("***** Training Configuration *****")
            logger.info(f"  Total optimization steps = {self.config.trainer.max_train_steps}")
            logger.info(f"  Per device batch size = {self.config.datasets.vla_data.per_device_batch_size}")
            logger.info(f"  Gradient accumulation steps = {self.config.trainer.gradient_accumulation_steps}")
            logger.info(f"  Total batch size = {self.total_batch_size}")

    def _train_step(self, batch_vla, batch_vlm):
        """execute single training step"""
        log_dict = {}
        with self.accelerator.accumulate(self.model):
            self.optimizer.zero_grad()

            # VLA task forward propagation
            _stage_print("train_step: before vla forward")
            vla_forward_started_at = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output_dict = self.model.forward(batch_vla)
                action_loss = output_dict["action_loss"]
                total_loss = action_loss
            vla_forward_time = time.perf_counter() - vla_forward_started_at
            _stage_print(f"train_step: after vla forward loss={float(action_loss.detach().float().item()):.6f}")
            _stage_print("train_step: before backward")
            backward_step_started_at = time.perf_counter()
            vla_backward_started_at = time.perf_counter()
            probe_active = self._begin_probe_capture()
            self._probe_phase = "vla" if probe_active else None
            self.accelerator.backward(total_loss)
            self._probe_phase = None
            vla_probe_stats, vla_probe_grads = ({}, {})
            vla_backward_time = time.perf_counter() - vla_backward_started_at
            _stage_print("train_step: after backward")

            
            pass
            vlm_loss = None
            vlm_forward_time = 0.0
            vlm_backward_time = 0.0
            if batch_vlm is not None and float(self.config.trainer.loss_scale.get("vlm", 0.0)) > 0.0:
                # VLM task forward propagation
                batch_vlm = {
                    key: value.to(self.accelerator.device) if torch.is_tensor(value) else value
                    for key, value in batch_vlm.items()
                }
                _stage_print("train_step: before vlm forward")
                vlm_forward_started_at = time.perf_counter()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    vlm_output = self.model.qwen_vl_interface(**batch_vlm)
                    vlm_loss = vlm_output.loss * self.config.trainer.loss_scale.vlm
                vlm_forward_time = time.perf_counter() - vlm_forward_started_at
                _stage_print(f"train_step: after vlm forward loss={float(vlm_loss.detach().float().item()):.6f}")

                vlm_backward_started_at = time.perf_counter()
                self._probe_phase = "vlm" if getattr(self, "_probe_capture", None) is not None else None
                self.accelerator.backward(vlm_loss)
                self._probe_phase = None
                self._log_grad_conflict_probe(vla_probe_grads)
                vlm_backward_time = time.perf_counter() - vlm_backward_started_at
                _stage_print("train_step: after vlm backward")

            pass

            
            self._log_layer_signals_probe(tag="mixed")

            # gradient clipping
            _stage_print("train_step: before grad_clip")
            gradient_clip_started_at = time.perf_counter()
            if self.config.trainer.gradient_clipping is not None:
                self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.trainer.gradient_clipping)
            gradient_clip_time = time.perf_counter() - gradient_clip_started_at
            _stage_print("train_step: after grad_clip")

            # optimizer step
            _stage_print("train_step: before optimizer_step")
            optimizer_step_started_at = time.perf_counter()
            self.optimizer.step()
            self.lr_scheduler.step()
            optimizer_step_time = time.perf_counter() - optimizer_step_started_at
            backward_step_time = time.perf_counter() - backward_step_started_at
            _stage_print("train_step: after optimizer_step")

            log_dict.update(
                {
                    "action_dit_loss": action_loss.item(),
                    "vlm_loss": vlm_loss.item() if vlm_loss is not None else 0.0,
                    "vla_forward_time": vla_forward_time,
                    "vla_backward_time": vla_backward_time,
                    "vlm_forward_time": vlm_forward_time,
                    "vlm_backward_time": vlm_backward_time,
                    "gradient_clip_time": gradient_clip_time,
                    "optimizer_step_time": optimizer_step_time,
                    "backward_step_time": backward_step_time,
                }
            )
            for k, v in output_dict.items():
                if k == "action_loss":
                    continue
                if torch.is_tensor(v):
                    log_dict[k] = v.detach().float().item() if v.numel() == 1 else v.detach().float().mean().item()
                else:
                    log_dict[k] = float(v)
            # log_dict = self._average_metrics_across_ranks(log_dict)
        return log_dict

    def _finalize_training(self):
        """training end processing"""
        # save final model
        if self.accelerator.is_main_process:
            final_checkpoint = os.path.join(self.config.output_dir, "final_model")
            os.makedirs(final_checkpoint, exist_ok=True)
            state_dict = self.accelerator.get_state_dict(self.model)
            torch.save(state_dict, os.path.join(final_checkpoint, "pytorch_model.pt"))
            logger.info(f"Training complete. Final model saved at {final_checkpoint}")

        # close W&B
        if self.accelerator.is_main_process:
            wandb.finish()

        self.accelerator.wait_for_everyone()


def main(cfg) -> None:
    logger.info("VLA Training :: Warming Up")

    #  Wrap config to enable access tracking
    cfg = wrap_config(cfg)
    logger.info("✅ Configuration wrapped for access tracking")

    # create output directory and save config
    output_dir = setup_directories(cfg=cfg)

    # build model
    _stage_print("main: before build_framework")
    vla = build_framework(cfg)
    _stage_print("main: after build_framework")
    # prepare data
    _stage_print("main: before prepare_data")
    vla_train_dataloader, vlm_train_dataloader = prepare_data(cfg=cfg, accelerator=accelerator, output_dir=output_dir)
    _stage_print("main: after prepare_data")
    # set optimizer and scheduler
    _stage_print("main: before setup_optimizer_and_scheduler")
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model=vla, cfg=cfg)
    _stage_print("main: after setup_optimizer_and_scheduler")

    # create trainer
    # Run VLA Training
    trainer = VLAMTrainer(
        cfg=cfg,
        model=vla,
        vla_train_dataloader=vla_train_dataloader,
        vlm_train_dataloader=vlm_train_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
    )

    # execute training preparation
    _stage_print("main: before trainer.prepare_training")
    trainer.prepare_training()
    _stage_print("main: after trainer.prepare_training")
    # execute training
    _stage_print("main: before trainer.train")
    trainer.train()
    _stage_print("main: after trainer.train")

    # And... we're done!
    logger.info("... and that's all, folks!")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, default="starVLA/config/training/starvla_cotrain_oxe.yaml", help="Path to YAML config")
    args, clipargs = parser.parse_known_args()

    # Load YAML config & Convert CLI overrides to dotlist config
    cfg = OmegaConf.load(args.config_yaml)
    dotlist = normalize_dotlist_args(clipargs)  # Normalize CLI args to dotlist format
    cli_cfg = OmegaConf.from_dotlist(dotlist)
    cfg = OmegaConf.merge(cfg, cli_cfg)

    # if cfg.is_debug:
    if cfg.is_debug and dist.is_initialized() and dist.get_rank() == 0:
        import debugpy

        debugpy.listen(("0.0.0.0", 10092))
        print(
            "🔍 Rank 0 waiting for debugger attach on port 10092..."
        )  # you may ask chatGPT what is debugger attach in vscode
        debugpy.wait_for_client()

    main(cfg)
