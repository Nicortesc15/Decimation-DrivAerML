import os
from pathlib import Path
import json
from omegaconf import DictConfig

from typing import (
    Dict,
    List,
    Optional,
    Any,
    Sequence,
    Literal,
    Callable
)

import torch
import numpy as np
from torch_geometric.data import Data, Batch, Dataset as PyGDataset
from torch.utils.data import random_split, Subset
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import BaseTransform
from src.preprocess import DrivAerMLPreProcessor
from src.utils import load_manifest, map_run_ids_to_dataset_positions

class PrecomputedStandardize(BaseTransform):
    def __init__(self, stats: dict):
        super().__init__()
        self.stats = stats

    def __call__(self, data):
        for name, val in self.stats.items():
            if hasattr(data, name):
                value = getattr(data, name)
                
                # Check that the tensor actually exists (not None)
                if value is not None:
                    # Ensure mean/std are on the same device as the data (CPU/GPU)
                    mean = val["mean"]
                    std = val["std"]
                    
                    standardization = (value - mean) / (std + 1e-8)
                    setattr(data, name, standardization)
        
        return data
    
    def inverse(self, tensor: torch.Tensor, key: str) -> torch.Tensor:
        stats = self.stats[key]
        mean = stats["mean"].to(tensor.device)
        std = stats["std"].to(tensor.device)
        return tensor * (std + 1e-8) + mean


class PerSampleBBoxStandardize(BaseTransform):
    """Per-sample, isotropic bounding-box position normalization.

    Centers `data.pos` on that same sample's own `bbox_center` and scales by
    its own `bbox_scale` (one shared scalar across x/y/z), instead of the
    dataset-wide per-axis mean/std used by `PrecomputedStandardize`. This
    preserves each car's aspect ratio and keeps `pos` geometrically consistent
    with un-rescaled surface normals. Requires `data.bbox_center`/
    `data.bbox_scale` (see `build_pyg_data`); a no-op if absent.
    """

    def __call__(self, data):
        if hasattr(data, "pos") and data.pos is not None and hasattr(data, "bbox_center"):
            data.pos = (data.pos - data.bbox_center) / (data.bbox_scale + 1e-8)
        return data


class ComposeTransforms:
    """Applies transforms in sequence; forwards `.stats`/`.inverse()` to the
    wrapped transform that defines them (`PrecomputedStandardize`), so
    `TransolverModule` can keep calling `self.transform.inverse(...)`/`.stats`
    unchanged regardless of whether pos normalization is composed in front.
    """

    def __init__(self, transforms: Sequence[Callable]):
        self.transforms = list(transforms)

    def __call__(self, data):
        for t in self.transforms:
            data = t(data)
        return data

    @property
    def stats(self) -> dict:
        for t in self.transforms:
            if hasattr(t, "stats"):
                return t.stats
        raise AttributeError("No wrapped transform exposes `stats`")

    def inverse(self, tensor: torch.Tensor, key: str) -> torch.Tensor:
        for t in self.transforms:
            if hasattr(t, "inverse"):
                return t.inverse(tensor, key)
        raise AttributeError("No wrapped transform exposes `inverse`")


# ---------------------------------------------------------------------------
# Standalone dict → PyG Data conversion (used by inference + dataset)
# ---------------------------------------------------------------------------

def build_pyg_data(
    pre: dict[str, np.ndarray],
    features_keys: Sequence[str],
    pos_key: Sequence[str] | None = None,
    edges_key: str | None = None,
    area_key: str | None = None,
    field_keys: Sequence[str] | None = None,
    cd: float | None = None,
) -> Data:
    """Convert a preprocessed numpy dict into a PyG ``Data`` object.

    Mirrors the key-mapping logic of :meth:`DrivAerMLGraphDataset.__getitem__`
    but works on any dict — training data or inference-only meshes.

    Args:
        pre: Dict of numpy arrays from preprocessing (e.g. ``preprocess_mesh``
             or ``DrivAerMLPreProcessor.load_data``).
        features_keys: Dict keys to concatenate into ``Data.x``.
        pos_key: Dict keys to concatenate into ``Data.pos``.  None → no pos.
        edges_key: Dict key for edge index (``[2, E]`` int64). None → no edges.
        area_key: Dict key for cell areas.  None → no area.
        field_keys: Dict keys to concatenate into ``Data.y`` (targets).
                    None → no targets (inference on raw mesh).
        cd: Scalar drag coefficient.  None → no cd attribute.

    Returns:
        A ``torch_geometric.data.Data`` object.  Always carries boolean
        ``has_field`` / ``has_drag`` flags indicating which supervision targets
        are available for this sample, plus (when present in ``pre``) raw
        ``bbox_center``/``bbox_scale`` and a standardizable ``scale`` copy of
        ``bbox_scale`` for model conditioning.
    """
    x = torch.tensor(
        np.concatenate([pre[k] for k in features_keys], axis=-1)
        if len(features_keys) > 1 else pre[features_keys[0]],
        dtype=torch.float32,
    )

    pos = (
        torch.tensor(
            np.concatenate([pre[k] for k in pos_key], axis=-1),
            dtype=torch.float32,
        )
        if pos_key else None
    )

    area = torch.tensor(pre[area_key], dtype=torch.float32) if area_key else None

    # Field targets are only available when every requested field key is present
    # in the preprocessed dict (mixed-label data may provide only drag).
    has_field = bool(field_keys) and all(k in pre for k in field_keys)
    y = (
        torch.tensor(
            np.concatenate([pre[k] for k in field_keys], axis=-1),
            dtype=torch.float32,
        )
        if has_field else None
    )

    has_drag = cd is not None
    cd_tensor = torch.tensor([cd], dtype=torch.float32) if has_drag else None

    data = Data(x=x, y=y, pos=pos, area=area, cd=cd_tensor)

    # Per-sample label availability flags (batch size is always 1, so these
    # remain scalar per batch).  Used to gate the field / drag loss terms.
    data.has_field = torch.tensor([has_field], dtype=torch.bool)
    data.has_drag = torch.tensor([has_drag], dtype=torch.bool)

    # Per-sample bounding box (raw, physical units — kept for inverse-transforming
    # pos back to physical space) + a standardizable copy used as model conditioning.
    if "bbox_center" in pre and "bbox_scale" in pre:
        data.bbox_center = torch.tensor(pre["bbox_center"], dtype=torch.float32).reshape(-1)
        data.bbox_scale = torch.tensor(pre["bbox_scale"], dtype=torch.float32).reshape(-1)
        data.scale = data.bbox_scale.clone()

    if edges_key and edges_key in pre:
        data.edge_index = torch.tensor(pre[edges_key], dtype=torch.long)

    return data


class DrivAerMLGraphDataset(PyGDataset):

    PREPROCESSOR_CLS = DrivAerMLPreProcessor

    PosKeyType = Literal[
        "geometry_points",
        "geometry_centers"
    ]

    POS_KEYS = [
        "geometry_points",
        "geometry_centers"
    ]
    
    FeatureKeyType = Literal[
        "geometry_points",
        "geometry_point_normals",
        "geometry_centers",
        "geometry_center_normals",
        "geometry_center_edges",
        "geometry_areas"
    ]

    FEATURE_KEYS = [
        "geometry_points",
        "geometry_point_normals",
        "geometry_centers",
        "geometry_center_normals",
        "geometry_center_edges",
        "geometry_areas"
    ]

    FieldKeyType = Literal[
        "pressure",
        "shear_stress"
    ]

    FIELD_KEYS = [
        "pressure",
        "shear_stress"
    ]

    def __init__(
        self,
        data_dir: str | Path,
        cache_dir: str | Path | None = ".cache_edges",
        features_keys: Sequence[FeatureKeyType] = ["geometry_center_normals"],
        pos_key: Sequence[PosKeyType] | None = ["geometry_centers"],
        area_key: FeatureKeyType | None = "geometry_areas",
        field_keys: Sequence[FieldKeyType] = ["pressure", "shear_stress"],
        load_cd: bool = True,
        edges: FeatureKeyType | None = "geometry_center_edges",
        reduction: float = 0.85,
        transform: Optional[Callable] = None,
    ):
        super().__init__(transform=transform)

        self.data_dir = Path(data_dir).expanduser()
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else None
        self.reduction = reduction
        self.feature_keys = features_keys
        self.pos_key = pos_key
        self.area_key = area_key
        self.field_keys = field_keys
        self.load_cd = load_cd
        self.edges = edges
        self.cache = cache_dir is not None and cache_dir != ""


        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory {self.data_dir} does not exist.")
        
        if self.cache_dir and not self.cache_dir.exists():
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.preprocessor = self.PREPROCESSOR_CLS(self.data_dir)

        if not all(key in self.FEATURE_KEYS for key in self.feature_keys):
            raise ValueError(f"Invalid feature keys: {self.feature_keys}. Must be one of {self.FEATURE_KEYS}.")
        
        if not all(key in self.POS_KEYS for key in self.pos_key):
            raise ValueError(f"Invalid position key: {self.pos_key}. Must be one of {self.POS_KEYS}.")

        if self.edges is not None and self.edges not in self.FEATURE_KEYS:
            raise ValueError(f"Invalid edges key: {self.edges}. Must be one of {self.FEATURE_KEYS}")
        
        if not all(key in self.FIELD_KEYS for key in self.field_keys):
            raise ValueError(f"Invalid field keys: {self.field_keys}. Must be one of {self.FIELD_KEYS}.")
        
        # Get actual run indices from the data directory
        self.indices = self.preprocessor.indexes
        if len(self.indices) == 0:
            raise ValueError(f"No run_* directories found in {self.data_dir}")
    
    def __len__(self) -> int:
        return len(self.indices)
    
    def __getitem__(self, index):
        # Map dataset index (position) to actual run index
        run_index = self.indices[index]

        data_preprocess = self.preprocessor.load_data(
            index=run_index,
            reduction=self.reduction,
            enable=self.cache,
            cache_path = str(self.cache_dir) if self.cache_dir else None
        )

        drag_value = data_preprocess.get("cd")
        cd = float(drag_value) if (self.load_cd and drag_value is not None) else None

        data = build_pyg_data(
            pre=data_preprocess,
            features_keys=self.feature_keys,
            pos_key=self.pos_key,
            edges_key=self.edges,
            area_key=self.area_key,
            field_keys=self.field_keys,
            cd=cd,
        )

        if self.transform is not None:
            data = self.transform(data)

        return data
    

class PointSubsampledDataset(torch.utils.data.Dataset):
    """Wraps a per-car dataset, splitting each sample's points into
    ``num_folds`` disjoint, uniformly-random subsets, each exposed as its own
    training item. Multiplies the wrapped dataset's length by ``num_folds``.

    Use with point-wise attention on samples without graph connectivity. Each
    subset spans the same geometry at lower point density.

    The partition is reseeded per (car, epoch) — not per (car, fold) — so all
    ``num_folds`` folds of one car in one epoch still form a disjoint,
    full-coverage split of its points, but a *different* split is drawn every
    epoch (call :meth:`set_epoch` at the start of each epoch, mirroring
    ``DistributedSampler.set_epoch``). This maximizes point-subsample
    diversity across a long training run instead of capping it at
    ``num_folds`` fixed views per car.

    Rank-safety (sequence parallelism): the seed depends only on
    ``(seed, base_idx, epoch)`` — never on rank/worker id or global RNG state —
    so every rank computes byte-identical folds for the same index as long as
    ``set_epoch`` is called with the same epoch number on every rank (true by
    construction: Lightning's ``trainer.current_epoch`` advances identically
    on every rank). This is required because sequence-parallel training feeds
    every rank the *same* sample and shards its nodes across ranks internally;
    divergent per-rank fold content would corrupt that sharding/all-reduce.
    """

    def __init__(self, base, num_folds: int, seed: int = 42):
        if num_folds < 1:
            raise ValueError(f"num_folds must be >= 1, got {num_folds}")
        self.base = base
        self.num_folds = num_folds
        self.seed = seed
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Call once per epoch (same value on every rank) to redraw the folds."""
        self._epoch = epoch

    def __len__(self) -> int:
        return len(self.base) * self.num_folds

    def __getitem__(self, index):
        base_idx, fold_idx = divmod(index, self.num_folds)
        data = self.base[base_idx]

        n_points = data.pos.shape[0] if data.pos is not None else data.x.shape[0]
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, base_idx, self._epoch]))
        perm = rng.permutation(n_points)
        sel = torch.as_tensor(np.array_split(perm, self.num_folds)[fold_idx], dtype=torch.long)

        sub = Data(
            x=data.x[sel] if data.x is not None else None,
            y=data.y[sel] if data.y is not None else None,
            pos=data.pos[sel] if data.pos is not None else None,
            area=data.area[sel] if data.area is not None else None,
            cd=data.cd,
        )
        sub.has_field = data.has_field
        sub.has_drag = data.has_drag
        # Whole-car bboxnorm conditioning values — copied unsliced onto every fold.
        if hasattr(data, "bbox_center"):
            sub.bbox_center = data.bbox_center
            sub.bbox_scale = data.bbox_scale
            sub.scale = data.scale
        # Point subsets omit cell-adjacency edges.
        return sub


class DataLoaderManager:
    
    def __init__(
        self,
        dataset: PyGDataset,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        seed: int = 42,
        num_workers: int = 2,
        batch_size: int = 1,
        manifest_path: str | Path | None = None,
        manifest_id_key: str = "index",
        hidden_split_key: str = "train_hidden",
        train_hidden_subsample_folds: int = 1,
        train_num_folds: int = 1,
        eval_dataset: PyGDataset | None = None,
    ):
        self.dataset = dataset
        # Separate dataset object for val/test (e.g. a different `reduction` than
        # train) — defaults to `dataset`, fully backward compatible.
        self.eval_dataset = eval_dataset if eval_dataset is not None else dataset
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.seed = seed
        self.num_workers = num_workers
        self.batch_size = batch_size
        self.hidden_split_key = hidden_split_key
        self.train_hidden_subsample_folds = train_hidden_subsample_folds
        self.train_num_folds = train_num_folds
        self.train_hidden_loader = None
        # Optional split (present only in some manifests). Default to None so the
        # later `is not None` checks work when the manifest omits it or when no
        # manifest is used at all.
        self.train_hidden_dataset = None

        if manifest_path is not None:
            manifest = load_manifest(manifest_path)

            try:
                train_ids = manifest["train"][manifest_id_key]
                val_ids = manifest["val"][manifest_id_key]
                test_ids = manifest["test"][manifest_id_key]
            except Exception as e:
                raise KeyError(
                    f"Manifest must contain keys train/val/test each with '{manifest_id_key}'."
                ) from e

            train_pos = map_run_ids_to_dataset_positions(self.dataset, train_ids)
            val_pos = map_run_ids_to_dataset_positions(self.eval_dataset, val_ids)
            test_pos = map_run_ids_to_dataset_positions(self.eval_dataset, test_ids)

            self.train_dataset = Subset(self.dataset, train_pos)
            self.val_dataset = Subset(self.eval_dataset, val_pos)
            self.test_dataset = Subset(self.eval_dataset, test_pos)

            if self.hidden_split_key in manifest:
                train_ids_hidden = manifest[self.hidden_split_key][manifest_id_key]
                train_hidden_pos = map_run_ids_to_dataset_positions(self.dataset, train_ids_hidden)
                self.train_hidden_dataset = Subset(self.dataset, train_hidden_pos)
                if self.train_hidden_subsample_folds > 1:
                    self.train_hidden_dataset = PointSubsampledDataset(
                        self.train_hidden_dataset,
                        num_folds=self.train_hidden_subsample_folds,
                        seed=self.seed,
                    )

        else:
            total_size = len(self.dataset)
            train_size = int(train_ratio * total_size)
            val_size = int(val_ratio * total_size)
            test_size = total_size - train_size - val_size
            
            # Split the dataset
            generator = torch.Generator().manual_seed(seed)
            self.train_dataset, val_split, test_split = random_split(
                self.dataset, 
                [train_size, val_size, test_size],
                generator=generator
            )
            # Reapply the same split indices onto `eval_dataset` (identical `.indices`
            # ordering — reduction only changes per-run point density, not which runs
            # exist) so val/test can use a different decimation density than train.
            self.val_dataset = Subset(self.eval_dataset, val_split.indices)
            self.test_dataset = Subset(self.eval_dataset, test_split.indices)

        if self.train_num_folds > 1:
            self.train_dataset = PointSubsampledDataset(
                self.train_dataset, num_folds=self.train_num_folds, seed=self.seed,
            )

        self.train_loader = self._build_loader(self.train_dataset, shuffle=True)
        self.val_loader = self._build_loader(self.val_dataset, shuffle=False)
        self.test_loader = self._build_loader(self.test_dataset, shuffle=False)

        if self.train_hidden_dataset is not None:
            # Shuffled: this split is used to *train* the drag head.
            self.train_hidden_loader = self._build_loader(self.train_hidden_dataset, shuffle=True)

    def _build_loader(self, subset, shuffle: bool):
        # Sequence parallelism (use_distributed_sampler=False) shards a *single*
        # sample's nodes across ranks and all-reduces pooled statistics, so every
        # rank MUST iterate the exact same sample at each step.  A plain
        # shuffle=True sampler draws its per-epoch permutation seed from the global
        # RNG, which diverges across ranks (e.g. gumbel_softmax draws on
        # different-sized shards), causing ranks to load *different* samples and
        # the all-reduced drag prediction to be compared against mismatched
        # per-rank targets.  A dedicated generator seeded identically on every rank
        # keeps the shuffle order in lockstep across ranks while still varying per
        # epoch.  (In standard data-parallel mode Lightning injects a
        # DistributedSampler and ignores this generator, so behaviour is unchanged.)
        generator = None
        if shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed)
        return DataLoader(
            subset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
            generator=generator,
            # Without this, workers are torn down and re-forked from scratch at
            # the end of every loader iteration (i.e. at every train<->val
            # transition). Re-forking mid-run inherits an already CUDA-active
            # parent process, which is a well-known unsafe pattern (CUDA
            # contexts aren't fork-safe) and manifested here as sporadic
            # "CUDA error: initialization error" crashes (a CUDA tensor
            # destructor running in a forked child with an invalid/uninherited
            # CUDA context) right at the train->val boundary. Keeping the first
            # successfully-forked workers alive for the dataloader's lifetime
            # avoids the repeated re-fork entirely.
            persistent_workers=self.num_workers > 0,
        )
    
    def get_train_loader(self) -> DataLoader:
        """Get the training dataloader."""
        return self.train_loader
    def get_val_loader(self) -> DataLoader:
        """Get the validation dataloader."""
        return self.val_loader
    def get_test_loader(self) -> DataLoader:
        """Get the test dataloader."""
        return self.test_loader
    
    def get_train_hidden_loader(self) -> DataLoader | None:
        """Get the hidden training dataloader"""
        return self.train_hidden_loader
    
    def __repr__(self) -> str:
        lines = [f"DataloaderManager(total={len(self.dataset)}, "
                f"train_dataset={len(self.train_dataset)}, "
                f"val_dataset={len(self.val_dataset)}, "
                f"test_dataset={len(self.test_dataset)}, "
                f"train_hidden_dataset={len(self.train_hidden_dataset) if self.train_hidden_dataset is not None else 0})",
                f"="*60,
                f"Configuration:",
                f"Batch size: {self.batch_size}",
                f"Num workers: {self.num_workers}"
        ]
        return "\n".join(lines)




DATASETS = {"DrivAerMLGNN": DrivAerMLGraphDataset}


def get_dataset(
        dataset_name:str,
        cfg_dataset: DictConfig,
        transform: Optional[Callable] = None,
) -> PyGDataset:
    
    if dataset_name not in DATASETS:
        raise ValueError(f"Dataset {dataset_name} is not supported. Availables datasets {list(DATASETS.keys())}.")

    dataset_class = DATASETS[dataset_name]

    dataset = dataset_class( **cfg_dataset, transform=transform)

    return dataset


def _cache_one(args):
    """Module-level worker function (picklable) — caches a single run."""
    run_index, data_dir, cache_dir, reduction = args
    try:
        pre = DrivAerMLPreProcessor(data_dir)
        pre.load_data(
            index=run_index,
            reduction=reduction,
            enable=True,
            cache_path=cache_dir,
        )
        return run_index, None
    except Exception as e:
        return run_index, str(e)


if __name__ == "__main__":
    import argparse
    import multiprocessing as mp
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(iterable, **kwargs):
            total = kwargs.get("total", None)
            desc = kwargs.get("desc", "")
            for i, item in enumerate(iterable):
                print(f"\r{desc}: {i+1}/{total}", end="", flush=True)
                yield item
            print()

    parser = argparse.ArgumentParser(description="Warm the preprocessor cache for all runs.")
    parser.add_argument("--data_dir", type=str, default="data/drivaerml")
    parser.add_argument("--cache_dir", type=str, default=".cache_edges")
    parser.add_argument("--reduction", type=float, default=0.85)
    parser.add_argument("--num_workers", type=int, default=8)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    preprocessor = DrivAerMLPreProcessor(data_dir)
    all_indices = preprocessor.indexes
    print(f"Found {len(all_indices)} runs: {all_indices}")

    worker_args = [(idx, data_dir, args.cache_dir, args.reduction) for idx in all_indices]

    print(f"\nCaching {len(all_indices)} runs with {args.num_workers} workers ...")
    with mp.Pool(processes=args.num_workers) as pool:
        for run_idx, err in tqdm(
            pool.imap_unordered(_cache_one, worker_args),
            total=len(all_indices),
            desc="caching",
        ):
            if err:
                print(f"\n[ERROR] run_{run_idx}: {err}")
            else:
                print(f"\n[OK] run_{run_idx}")

    print("\nAll runs cached successfully.")
