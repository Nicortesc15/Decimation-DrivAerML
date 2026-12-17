"""
PyTorch Lightning DataModule for Transolver++.
Wraps the existing DataLoaderManager and PrecomputedStandardize.
"""

import lightning as L
from lightning.pytorch.utilities import rank_zero_info
from omegaconf import DictConfig, OmegaConf

from src.pyg_dataset import (
    ComposeTransforms,
    DataLoaderManager,
    PerSampleBBoxStandardize,
    PrecomputedStandardize,
    get_dataset,
)
from src.utils import get_global_stats


class DrivAerMLDataModule(L.LightningDataModule):
    """
    LightningDataModule that wraps DataLoaderManager.
    Handles dataset creation, splitting, and dataloader construction.
    """

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        self.transform = None
        self.dataset = None
        self._loader_manager = None

    def setup(self, stage: str | None = None):
        if self._loader_manager is not None:
            return  # already set up

        stats = get_global_stats(**self.cfg.stats)

        # Per-sample bbox pos normalization is opt-in (default: legacy global
        # per-axis pos standardization, still applied via PrecomputedStandardize).
        if self.cfg.get("per_sample_pos_norm", False):
            self.transform = ComposeTransforms([
                PerSampleBBoxStandardize(),
                PrecomputedStandardize(stats=stats),
            ])
        else:
            self.transform = PrecomputedStandardize(stats=stats)

        self.dataset = get_dataset(
            self.cfg.data.name,
            self.cfg.data.params,
            transform=self.transform,
        )

        # Optional second dataset object for val/test at a different decimation
        # density than train (e.g. full-mesh train + reduction=0.85 eval) — same
        # run set/ordering (`.indices`), only per-run point density differs.
        eval_reduction = self.cfg.data.get("eval_reduction", None)
        eval_dataset = None
        if eval_reduction is not None and float(eval_reduction) != float(self.cfg.data.params.reduction):
            eval_params = OmegaConf.merge(self.cfg.data.params, {"reduction": eval_reduction})
            eval_dataset = get_dataset(
                self.cfg.data.name,
                eval_params,
                transform=self.transform,
            )

        finetune_cfg = self.cfg.get("finetune", None)
        hidden_split_key = (
            finetune_cfg.get("split", "train_hidden") if finetune_cfg else "train_hidden"
        )
        subsample_folds = (
            finetune_cfg.get("subsample_folds", 1) if finetune_cfg else 1
        )

        self._loader_manager = DataLoaderManager(
            dataset=self.dataset,
            eval_dataset=eval_dataset,
            train_ratio=self.cfg.loader.train_ratio,
            val_ratio=self.cfg.loader.val_ratio,
            seed=self.cfg.loader.seed,
            batch_size=self.cfg.loader.batch_size,
            num_workers=self.cfg.loader.num_workers,
            manifest_path=self.cfg.loader.manifest_path,
            hidden_split_key=hidden_split_key,
            train_hidden_subsample_folds=subsample_folds,
            train_num_folds=self.cfg.loader.get("train_num_folds", 1),
        )

        rank_zero_info(f"  Dataset created with {len(self.dataset)} samples")
        rank_zero_info(f"  Train: {len(self.train_dataloader())} batches")
        rank_zero_info(f"  Val:   {len(self.val_dataloader())} batches")
        rank_zero_info(f"  Test:  {len(self.test_dataloader())} batches")

    def train_dataloader(self):
        return self._loader_manager.train_loader

    def val_dataloader(self):
        return self._loader_manager.val_loader

    def test_dataloader(self):
        return self._loader_manager.test_loader

    def train_hidden_dataloader(self):
        """Loader for the fine-tuning split (default manifest key 'train_hidden').

        Returns ``None`` when the manifest has no such split.
        """
        return self._loader_manager.train_hidden_loader
