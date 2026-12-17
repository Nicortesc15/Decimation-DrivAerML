"""
Main training / testing script for Transolver++ using Hydra + PyTorch Lightning.

Usage:
    python main.py                                    # Train (default)
    python main.py mode=test                          # Test on held-out set
    python main.py training.epochs=50                 # Override epochs
    python main.py model.n_hidden=512                 # Override model config
    python main.py data.params.reduction=0.95         # Override data config
"""

import os
import torch
from pathlib import Path
from datetime import datetime

import hydra
from omegaconf import DictConfig, OmegaConf
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.profilers import PyTorchProfiler
from lightning.pytorch.strategies import DDPStrategy
from lightning.pytorch.utilities import rank_zero_info

from src.data_module import DrivAerMLDataModule
from src.transolver_module import TransolverModule
from src.utils import count_parameters, get_checkpoint_path

from typing import Any
from collections import defaultdict
from omegaconf import ListConfig
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.nodes import AnyNode
torch.serialization.add_safe_globals(
    [DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode, Any, defaultdict, dict, list, int]
)


# ======================================================================
# Helpers
# ======================================================================

def _resolve_accelerator(cfg):
    """Return (accelerator, devices, strategy, use_distributed_sampler)."""
    seq_parallel = cfg.training.get("sequence_parallel", False)
    num_gpus = cfg.get("num_gpus", 1)

    if cfg.device == "cpu" or (cfg.device == "auto" and not torch.cuda.is_available()):
        return "cpu", "auto", "auto", True

    if num_gpus == 1:
        return "gpu", [cfg.gpu_index], "auto", True

    strategy = DDPStrategy(find_unused_parameters=True, static_graph=True)
    use_distributed_sampler = not seq_parallel
    return "gpu", num_gpus, strategy, use_distributed_sampler


def _build_profiler(cfg):
    """Build PyTorchProfiler if enabled, with rank-aware filename."""
    prof_cfg = cfg.get("profiler", {})
    if not prof_cfg.get("enabled", False):
        return None

    rank = int(os.environ.get("LOCAL_RANK", 0))
    output_dir = prof_cfg.get("output_dir", "outputs/profiler")

    profiler = PyTorchProfiler(
        dirpath=output_dir,
        filename=f"profile_rank{rank}",
        profile_memory=True,
        record_shapes=True,
        with_stack=True,
        schedule=torch.profiler.schedule(
            wait=prof_cfg.get("wait", 1),
            warmup=prof_cfg.get("warmup", 1),
            active=prof_cfg.get("active", 5),
            repeat=1,
        ),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(output_dir),
    )
    rank_zero_info(f"\n[Profiler] Enabled — output: {output_dir}")
    rank_zero_info(
        f"[Profiler] Schedule: wait={prof_cfg.get('wait', 1)}, "
        f"warmup={prof_cfg.get('warmup', 1)}, active={prof_cfg.get('active', 5)}"
    )
    return profiler


def _load_pretrained_weights(module, ckpt_path):
    """Initialize ``module`` from a pretrained checkpoint and log the result.

    Delegates the mechanical load to ``TransolverModule.load_pretrained`` and
    reports which params were left at their fresh init (expected: the drag head).
    """
    missing, unexpected = module.load_pretrained(ckpt_path)

    rank_zero_info(f"  [finetune] initialized from: {ckpt_path}")
    rank_zero_info(f"  [finetune] fresh (untrained) params: {sorted(missing)}")
    # Everything missing should belong to the drag head; flag anything else.
    non_head_missing = [k for k in missing if not k.startswith("drag_head.")]
    if non_head_missing:
        rank_zero_info(f"  [finetune] WARNING: unexpected missing weights: {non_head_missing}")
    if unexpected:
        rank_zero_info(f"  [finetune] WARNING: unexpected checkpoint keys: {sorted(unexpected)}")


def _make_run_dirs(cfg, prefix):
    """Return (checkpoint_dir, tb_dir) for a run folder '<prefix>_<date>_<epochs>epochs'.

    When resuming (checkpoint.resume_path set), reuse the *original* run folder
    (derived from the checkpoint's parent directory) so checkpoints and
    TensorBoard events continue in the same place instead of a new date-stamped
    folder.
    """
    model_name = cfg.checkpoint.get("model_name", None)
    resume_path = cfg.checkpoint.get("resume_path", None)
    if resume_path:
        run_folder = Path(resume_path).parent.name
    else:
        date = datetime.now().strftime("%Y-%m-%d")
        run_folder = f"{prefix}_{date}_{cfg.training.epochs}epochs"
    checkpoint_dir = Path(cfg.checkpoint.dir) / model_name / run_folder
    tb_dir = Path(cfg.logging.log_dir) / model_name / run_folder
    return checkpoint_dir, tb_dir


def _build_callbacks(cfg, checkpoint_dir, early_stopping=True):
    """Build ModelCheckpoint (+ optional EarlyStopping) shared by train/finetune.

    "best" and "last" are separate ModelCheckpoint instances rather than one
    instance with save_last=True: Lightning only refreshes last.ckpt on epochs
    where the monitored top-k checkpoint is ALSO (re)saved this validation
    (ModelCheckpoint.on_validation_end gates `_save_last_checkpoint` behind
    `_last_global_step_saved == trainer.global_step`, which is only bumped by a
    new-best save) — so with monitor="val/loss", last.ckpt silently collapses
    into a copy of best.ckpt on every epoch that isn't itself a new best, i.e.
    last.ckpt == best.ckpt always, never the true final-epoch weights. A
    monitor=None checkpoint saves unconditionally every epoch, giving a real
    "last" independent of best-tracking.
    """
    callbacks = []
    if cfg.checkpoint.save_best:
        callbacks.append(
            ModelCheckpoint(
                dirpath=checkpoint_dir,
                filename="best",
                monitor="val/loss",
                mode="min",
                save_top_k=1,
                enable_version_counter=False,
                verbose=True,
            )
        )
    if cfg.checkpoint.save_last:
        callbacks.append(
            ModelCheckpoint(
                dirpath=checkpoint_dir,
                filename="last",
                monitor=None,
                save_top_k=1,
                every_n_epochs=1,
                enable_version_counter=False,
                verbose=True,
            )
        )
    if early_stopping and cfg.training.early_stopping.enabled:
        callbacks.append(
            EarlyStopping(
                monitor="val/loss",
                patience=cfg.training.early_stopping.patience,
                min_delta=cfg.training.early_stopping.min_delta,
                mode="min",
            )
        )
    return callbacks


class _SetDatasetEpochCallback(L.Callback):
    """Calls ``dataset.set_epoch(current_epoch)`` before each epoch starts.

    Mirrors ``DistributedSampler.set_epoch``: every rank runs the same
    Lightning epoch loop, so ``trainer.current_epoch`` is identical on every
    rank and this keeps ``PointSubsampledDataset``'s per-epoch fold reseeding
    in lockstep across ranks (required for sequence-parallel sharding).
    """

    def __init__(self, dataset):
        self.dataset = dataset

    def on_train_epoch_start(self, trainer, pl_module):
        self.dataset.set_epoch(trainer.current_epoch)


def _build_logger(cfg, tb_dir):
    """Build the TensorBoard logger (or False when disabled).

    When resuming, pin version=0 so events append to the original run's log
    directory (TensorBoard merges event files in the same dir into one
    continuous series) instead of creating a new version_N.
    """
    if not cfg.logging.tensorboard:
        return False
    version = 0 if cfg.checkpoint.get("resume_path", None) else None
    return TensorBoardLogger(save_dir=tb_dir, version=version)


def _build_fit_trainer(cfg, callbacks, logger, profiler=None):
    """Build a Trainer for fitting (train or finetune)."""
    accelerator, devices, strategy, use_dist_sampler = _resolve_accelerator(cfg)
    return L.Trainer(
        max_epochs=cfg.training.epochs,
        accelerator=accelerator,
        devices=devices,
        strategy=strategy,
        use_distributed_sampler=use_dist_sampler,
        callbacks=callbacks,
        logger=logger,
        profiler=profiler,
        enable_progress_bar=True,
        log_every_n_steps=1,
        gradient_clip_val=cfg.training.get("gradient_clip_val", None),
        gradient_clip_algorithm="norm",
    )


# ======================================================================
# Train
# ======================================================================

def _run_train(cfg):
    """Full training pipeline: data → model → callbacks → trainer.fit()."""

    # ---- Data ----
    rank_zero_info("\n" + "=" * 60)
    rank_zero_info("Creating Dataset and DataLoaders")
    rank_zero_info("=" * 60)

    data_module = DrivAerMLDataModule(cfg)
    data_module.setup()  # called early so the train dataset exists for the epoch-reseed callback below

    # ---- Model ----
    rank_zero_info("\n" + "=" * 60)
    rank_zero_info("Creating Model")
    rank_zero_info("=" * 60)

    module = TransolverModule(cfg)
    num_params = count_parameters(module.model)
    rank_zero_info(f"  Model created: {module.model.__name__}")
    rank_zero_info(f"  Parameters: {num_params:,} ({num_params / 1e6:.2f}M)")

    # ---- Callbacks / logger / profiler ----
    checkpoint_dir, tb_dir = _make_run_dirs(cfg, "run")
    callbacks = _build_callbacks(cfg, checkpoint_dir, early_stopping=True)
    train_dataset = data_module.train_dataloader().dataset
    if hasattr(train_dataset, "set_epoch"):
        callbacks.append(_SetDatasetEpochCallback(train_dataset))
    tb_logger = _build_logger(cfg, tb_dir)
    profiler = _build_profiler(cfg)

    # ---- Trainer ----
    trainer = _build_fit_trainer(cfg, callbacks, tb_logger, profiler=profiler)

    # ---- Fit ----
    rank_zero_info("\n" + "=" * 60)
    rank_zero_info("Starting Training")
    rank_zero_info("=" * 60)
    rank_zero_info(f"  Epochs:               {cfg.training.epochs}")
    rank_zero_info(f"  Checkpoint directory: {checkpoint_dir}")

    resume_path = cfg.checkpoint.get("resume_path", None)
    if resume_path:
        rank_zero_info(f"  Resuming from:        {resume_path}")

    trainer.fit(module, datamodule=data_module, ckpt_path=resume_path)

    rank_zero_info("\n" + "=" * 60)
    rank_zero_info("Training Complete!")
    rank_zero_info("=" * 60)



# ======================================================================
# Fine-tune (drag head and/or fields)
# ======================================================================

def _run_finetune(cfg):
    """Fine-tune a pretrained field model on a held-out split, trunk loaded.

    Start from a pretrained field model and train on the `finetune.split`
    subset. Supports several recipes via the optimizer/loss config:
      * drag-only     : model.predict_drag=true, optimizer.freeze_field_model=true,
                        loss.field_weight=0, loss.drag_weight=1 — trains only the
                        (fresh) drag head; field labels are ignored.
      * backbone-only  : optimizer.freeze_backbone=true — freezes everything except
                        the last transformer block's decoding sub-network
                        (ln_2+mlp+ln_3+mlp2), trained on field labels. No drag head
                        required (model.predict_drag can be false).
      * unfrozen field : no freeze flag — the whole field model trains normally,
                        initialized from the pretrained checkpoint.
    """
    pretrained_path = cfg.finetune.get("pretrained_path", None)
    if not pretrained_path:
        raise ValueError(
            "mode=finetune requires finetune.pretrained_path to be set "
            "(checkpoint to initialize the trunk from)."
        )

    # ---- Data ----
    rank_zero_info("\n" + "=" * 60)
    rank_zero_info("Fine-tune — Creating Dataset and DataLoaders")
    rank_zero_info("=" * 60)

    data_module = DrivAerMLDataModule(cfg)
    data_module.setup()

    hidden_loader = data_module.train_hidden_dataloader()
    if hidden_loader is None:
        raise ValueError(
            f"Manifest has no '{cfg.finetune.get('split', 'train_hidden')}' split to fine-tune on."
        )

    # ---- Model (fresh module, trunk initialized from the pretrained checkpoint) ----
    rank_zero_info("\n" + "=" * 60)
    rank_zero_info("Fine-tune — Loading Pretrained Weights")
    rank_zero_info("=" * 60)

    module = TransolverModule(cfg)
    _load_pretrained_weights(module, pretrained_path)

    # The fit path normally auto-wires the transform from the datamodule; we pass
    # explicit dataloaders below, so set it manually (and keep the pretrained stats).
    module.transform = data_module.transform
    if module._stats is None:
        module._stats = data_module.transform.stats  # ensure stats are saved with the ckpt
    module._steps_per_epoch = len(hidden_loader)  # needed if scheduler=onecycle

    num_params = count_parameters(module.model)
    rank_zero_info(f"  Model: {module.model.__name__} ({num_params / 1e6:.2f}M params)")
    rank_zero_info(f"  Fine-tune samples: {len(hidden_loader)}")

    # ---- Callbacks / logger / trainer (no early stopping or profiler) ----
    checkpoint_dir, tb_dir = _make_run_dirs(cfg, "finetune")
    callbacks = _build_callbacks(cfg, checkpoint_dir, early_stopping=False)
    if hasattr(hidden_loader.dataset, "set_epoch"):
        callbacks.append(_SetDatasetEpochCallback(hidden_loader.dataset))
    tb_logger = _build_logger(cfg, tb_dir)
    trainer = _build_fit_trainer(cfg, callbacks, tb_logger, profiler=None)

    rank_zero_info("\n" + "=" * 60)
    rank_zero_info("Starting Fine-tuning")
    rank_zero_info("=" * 60)
    rank_zero_info(f"  Epochs:               {cfg.training.epochs}")
    rank_zero_info(f"  Checkpoint directory: {checkpoint_dir}")

    trainer.fit(
        module,
        train_dataloaders=hidden_loader,
        val_dataloaders=data_module.val_dataloader(),
    )

    rank_zero_info("\n" + "=" * 60)
    rank_zero_info("Fine-tuning Complete!")
    rank_zero_info("=" * 60)


# ======================================================================
# Test
# ======================================================================

def _run_test(cfg):
    """Batch evaluation: load checkpoint → trainer.test() on test split."""

    # ---- Data ----
    rank_zero_info("\n" + "=" * 60)
    rank_zero_info("Creating Dataset and DataLoaders")
    rank_zero_info("=" * 60)

    data_module = DrivAerMLDataModule(cfg)

    # ---- Load checkpoint ----
    rank_zero_info("\n" + "=" * 60)
    rank_zero_info("Loading Checkpoint for Evaluation")
    rank_zero_info("=" * 60)

    ckpt_dict = OmegaConf.to_container(cfg.checkpoint, resolve=True)
    ckpt_path = get_checkpoint_path(**ckpt_dict)

    # ---- Route plots/metrics into a per-model subfolder ----
    # Group drag plots by model and checkpoint run.
    base_output_dir = Path(cfg.evaluation.get("output_dir", "outputs/evaluation"))
    try:
        model_subdir = ckpt_path.parent.relative_to(cfg.checkpoint.dir)
    except ValueError:
        model_subdir = Path(ckpt_path.stem)
    cfg.evaluation.output_dir = str(base_output_dir / model_subdir)
    rank_zero_info(f"  Plots/metrics output dir: {cfg.evaluation.output_dir}")

    module = TransolverModule.load_from_checkpoint(ckpt_path, cfg=cfg, weights_only=False, map_location="cpu")

    num_params = count_parameters(module.model)
    rank_zero_info(f"  Model loaded: {module.model.__name__}")
    rank_zero_info(f"  Parameters: {num_params:,} ({num_params / 1e6:.2f}M)")

    # ---- Trainer (minimal — no callbacks, logger, or profiler) ----
    accelerator, devices, strategy, use_dist_sampler = _resolve_accelerator(cfg)

    trainer = L.Trainer(
        accelerator=accelerator,
        devices=devices,
        strategy=strategy,
        use_distributed_sampler=use_dist_sampler,
        enable_progress_bar=True,
        logger=False,
    )

    # ---- Test ----
    trainer.test(module, datamodule=data_module)

    rank_zero_info("\n" + "=" * 60)
    rank_zero_info("Evaluation Complete!")
    rank_zero_info("=" * 60)


# ======================================================================
# Entry point
# ======================================================================

@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    """Main entry point orchestrated by Hydra + Lightning."""
    if cfg.device != "cpu":
        torch.set_float32_matmul_precision("high")

    if cfg.mode == "train":
        _run_train(cfg)
    elif cfg.mode == "test":
        _run_test(cfg)
    elif cfg.mode == "finetune":
        _run_finetune(cfg)
    else:
        raise ValueError(f"Unknown mode: '{cfg.mode}'. Expected 'train', 'test', or 'finetune'.")


if __name__ == "__main__":
    main()
