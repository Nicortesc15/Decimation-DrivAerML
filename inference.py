"""
Inference script for Transolver++ using Hydra + PyTorch Lightning.

Two modes:
  1. Dataset — pick a sample by run index from the PyG dataset (has ground truth)
  2. Mesh    — load an external STL/VTP file (no ground truth)

Usage:
    # Dataset sample (has targets → metrics + drag comparison)
    python inference.py inference.source=dataset inference.sample_idx=2

    # Raw mesh (predictions + drag only)
    python inference.py inference.source=mesh inference.mesh_path=path/to/mesh.stl

    # Override decimation
    python inference.py inference.source=mesh inference.mesh_path=mesh.stl inference.reduction=0.95

    # With visualization
    python inference.py inference.source=dataset inference.sample_idx=2 inference.visualize=true
"""

import numpy as np
import torch
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf
import lightning as L
from lightning.pytorch.strategies import DDPStrategy
from lightning.pytorch.utilities import rank_zero_info
from torch_geometric.loader import DataLoader as PyGDataLoader

from src.data_module import DrivAerMLDataModule
from src.transolver_module import TransolverModule
from src.preprocess import preprocess_mesh
from src.pyg_dataset import build_pyg_data, PrecomputedStandardize
from src.evaluation import compute_metrics, print_metrics, visualize_sample
from src.utils import count_parameters, get_checkpoint_path, compute_drag

from omegaconf.base import ContainerMetadata
torch.serialization.add_safe_globals([DictConfig, ContainerMetadata])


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


def _load_module(cfg):
    """Load TransolverModule from checkpoint."""
    ckpt_dict = OmegaConf.to_container(cfg.checkpoint, resolve=True)
    ckpt_path = get_checkpoint_path(**ckpt_dict)
    module = TransolverModule.load_from_checkpoint(ckpt_path, cfg=cfg, map_location="cpu", weights_only=False)
    num_params = count_parameters(module.model)
    rank_zero_info(f"  Model: {module.model.__name__}")
    rank_zero_info(f"  Parameters: {num_params:,} ({num_params / 1e6:.2f}M)")
    rank_zero_info(f"  Checkpoint: {ckpt_path}")
    return module


def _build_trainer(cfg):
    """Build a minimal Trainer for prediction."""
    accelerator, devices, strategy, use_dist_sampler = _resolve_accelerator(cfg)
    return L.Trainer(
        accelerator=accelerator,
        devices=devices,
        strategy=strategy,
        use_distributed_sampler=use_dist_sampler,
        enable_progress_bar=True,
        logger=False,
    )


# ======================================================================
# Dataset mode
# ======================================================================

def _infer_from_dataset(cfg, module, trainer):
    """Run prediction on a single sample from the PyG dataset."""
    data_module = DrivAerMLDataModule(cfg)
    data_module.setup()

    dataset = data_module.dataset
    sample_idx = cfg.inference.sample_idx

    # Map run index to dataset position
    try:
        dataset_pos = dataset.indices.index(sample_idx)
    except ValueError:
        raise ValueError(
            f"Run index {sample_idx} not in dataset. Available: {dataset.indices}"
        )

    rank_zero_info(f"\n  Source: dataset")
    rank_zero_info(f"  Run index: {sample_idx} (dataset position: {dataset_pos})")

    sample = dataset[dataset_pos]
    loader = PyGDataLoader([sample], batch_size=1, shuffle=False)

    # Transform is applied at dataset level; give the module its inverse transform
    module.transform = data_module.transform
    results = trainer.predict(module, dataloaders=loader)
    return results, sample_idx


# ======================================================================
# Mesh mode
# ======================================================================

def _infer_from_mesh(cfg, module, trainer):
    """Run prediction on an external STL/VTP mesh."""
    mesh_path = Path(cfg.inference.mesh_path)
    if not mesh_path.exists():
        raise FileNotFoundError(f"Mesh not found: {mesh_path}")

    reduction = float(cfg.inference.reduction)
    ds_params = cfg.data.params

    rank_zero_info(f"\n  Source: mesh")
    rank_zero_info(f"  Mesh: {mesh_path}")
    rank_zero_info(f"  Decimation: {reduction}")

    # Preprocess mesh → numpy dict → PyG Data
    pre = preprocess_mesh(mesh_path, reduction=reduction)
    data = build_pyg_data(
        pre=pre,
        features_keys=list(ds_params.features_keys),
        pos_key=list(ds_params.pos_key) if ds_params.pos_key else None,
        edges_key=str(ds_params.edges) if ds_params.edges else None,
        area_key="geometry_areas",
    )

    # Standardize — stats are saved in the checkpoint, reconstruct transform
    if module._stats is not None:
        transform = PrecomputedStandardize(stats=module._stats)
        data = transform(data)
        module.transform = transform
    else:
        rank_zero_info("  WARNING: No stats in checkpoint — predictions will be in standardized space")

    loader = PyGDataLoader([data], batch_size=1, shuffle=False)

    # No datamodule — transform already set manually
    results = trainer.predict(module, dataloaders=loader)
    return results, mesh_path.stem


# ======================================================================
# Post-processing (rank 0 only)
# ======================================================================

def _postprocess(results, sample_id, cfg):
    """Rank-0 post-processing: metrics, drag, visualization, save."""
    # trainer.predict returns list[dict] — one per batch
    result = results[0]

    predictions = result["predictions"]
    positions = result["positions"]
    normals = result["normals"]
    areas = result["areas"]
    targets = result["targets"]
    drag_head = result.get("drag_head")
    cd_target = result.get("cd_target")

    field_names = list(cfg.evaluation.get(
        "field_keys_eval", ["pressure", "shear_x", "shear_y", "shear_z"]
    ))

    print("\n" + "=" * 60)
    print("Inference Results")
    print("=" * 60)
    print(f"  Sample:           {sample_id}")
    print(f"  Prediction shape: {tuple(predictions.shape)}")
    print(f"  Points:           {positions.shape[0]}")

    # Reference (ground-truth) drag coefficient, when available.
    cd_true = float(cd_target.reshape(-1)[0]) if cd_target is not None else None
    if cd_true is not None:
        print(f"  Cd (reference):   {cd_true:.6f}")

    # Drag — integrated from the predicted surface fields
    if areas is not None and normals is not None:
        drag = compute_drag(predictions, normals, areas)
        cd_int = float(drag["cd"])
        print(f"  Cd (integrated):  {cd_int:.6f}"
              + (f"  (err {abs(cd_int - cd_true):.6f})" if cd_true is not None else ""))
        print(f"  Drag force:       {drag['drag_force']:.6f}")
    else:
        drag = None

    # Drag — direct regression head prediction (when model.predict_drag=true)
    cd_head = None
    if drag_head is not None:
        cd_head = float(drag_head.reshape(-1)[0])
        print(f"  Cd (head):        {cd_head:.6f}"
              + (f"  (err {abs(cd_head - cd_true):.6f})" if cd_true is not None else ""))

    # Metrics (only when targets exist)
    if targets is not None:
        metrics = compute_metrics(predictions, targets, field_names)
        print_metrics(metrics)
    else:
        metrics = None

    # Visualization
    if cfg.inference.visualize and targets is not None:
        pred_np = predictions.numpy() if isinstance(predictions, torch.Tensor) else predictions
        targ_np = targets.numpy() if isinstance(targets, torch.Tensor) else targets
        pos_np = positions.numpy() if isinstance(positions, torch.Tensor) else positions
        visualize_sample(pred_np, targ_np, pos_np, field_names, sample_id, cfg)

    # Save .npz
    if cfg.inference.save_npz:
        output_dir = Path(cfg.inference.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"inference_{sample_id}.npz"

        save_dict = {
            "predictions": predictions.numpy() if isinstance(predictions, torch.Tensor) else predictions,
            "positions": positions.numpy() if isinstance(positions, torch.Tensor) else positions,
            "normals": normals.numpy() if isinstance(normals, torch.Tensor) else normals,
        }
        if areas is not None:
            save_dict["areas"] = areas.numpy() if isinstance(areas, torch.Tensor) else areas
        if targets is not None:
            save_dict["targets"] = targets.numpy() if isinstance(targets, torch.Tensor) else targets
        if drag is not None:
            save_dict["cd"] = np.float32(drag["cd"])
            save_dict["drag_force"] = np.float32(drag["drag_force"])
        if cd_head is not None:
            save_dict["cd_head"] = np.float32(cd_head)
        if cd_true is not None:
            save_dict["cd_reference"] = np.float32(cd_true)

        np.savez_compressed(out_path, **save_dict)
        print(f"\n  Saved: {out_path}")


# ======================================================================
# Entry point
# ======================================================================

@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    """Inference entry point."""
    if cfg.device != "cpu":
        torch.set_float32_matmul_precision("high")

    rank_zero_info("\n" + "=" * 60)
    rank_zero_info("Inference — Loading Checkpoint")
    rank_zero_info("=" * 60)

    module = _load_module(cfg)
    trainer = _build_trainer(cfg)

    source = cfg.inference.source
    if source == "dataset":
        results, sample_id = _infer_from_dataset(cfg, module, trainer)
    elif source == "mesh":
        if not cfg.inference.mesh_path:
            raise ValueError("inference.mesh_path required when source=mesh")
        results, sample_id = _infer_from_mesh(cfg, module, trainer)
    else:
        raise ValueError(f"Unknown inference.source: '{source}'. Expected 'dataset' or 'mesh'.")

    if trainer.is_global_zero:
        _postprocess(results, sample_id, cfg)

    rank_zero_info("\n" + "=" * 60)
    rank_zero_info("Inference Complete!")
    rank_zero_info("=" * 60)


if __name__ == "__main__":
    main()
