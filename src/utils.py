"""
Utility functions for training Transolver++
"""
import torch
import json

import numpy as np
import torch.nn as nn

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from omegaconf import ListConfig
from src.preprocess import DrivAerMLPreProcessor



def get_loss_function(loss_type='mse', reduction='none'):
    """Create loss function based on config."""
    loss_functions = {
        'mse': nn.MSELoss,
        'l1': nn.L1Loss,
        'huber': nn.HuberLoss,
        'smooth_l1': nn.SmoothL1Loss
    }
    
    if loss_type not in loss_functions:
        raise ValueError(f"Unknown loss type: {loss_type}. Choose from {list(loss_functions.keys())}")
    
    return loss_functions[loss_type](reduction=reduction)


def count_parameters(model):
    """Count the number of trainable parameters in the model."""
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total


# Convert inputs to NumPy
def to_numpy(arr):
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)

def compute_drag(field_data, normals, cell_areas,
                 u_velocity: float = 38.889, 
                 reference_area: float =2.17,
                 flow_direction = (-1.0, 0.0, 0.0),
                 density: float = 1.225):  # Air density at sea level [kg/m³]
                 
    

    field_np = to_numpy(field_data)
    normals_np = to_numpy(normals)
    areas_np = to_numpy(cell_areas).reshape(-1)

    # Get data
    cp_values = field_np[:, 0]
    shear_values = field_np[:, 1:]

    # Pressure contribution (Cp is already dimensionless)
    pressure_force_vecs = cp_values.reshape(-1, 1) * normals_np

    # Shear stress contribution (kinematic: τ* · 2/u²)
    u_sqr = u_velocity ** 2
    shear_force_vecs = shear_values * 2.0 / u_sqr

    # Total force vectors
    total_force_vecs = pressure_force_vecs + shear_force_vecs
    # Project to flow direction and integrate
    flow_direction_array = np.array(flow_direction, dtype=total_force_vecs.dtype)
    drag_forces = np.sum(total_force_vecs * flow_direction_array, axis=1)
    drag_force_coefficient = np.sum(drag_forces * areas_np)

    # Drag coefficient
    cd = drag_force_coefficient / reference_area

    # Convert to actual drag force in Newtons
    q_inf = 0.5 * density * u_sqr  # Dynamic pressure [Pa]
    drag_force_newtons = cd * q_inf * reference_area
    
    n_cells = len(cp_values)

    return {
        "cd": float(cd),
        "drag_force": float(drag_force_newtons),  # Actual force in [N]
        "drag_force_coefficient": float(drag_force_coefficient),  # Dimensionless
        "dynamic_pressure": float(q_inf),  # [Pa]
        "n_cells": int(n_cells)
    }


def compute_drag_partial(field_data, normals, cell_areas,
                         u_velocity: float = 38.889,
                         flow_direction=(-1.0, 0.0, 0.0)) -> float:
    """Compute the **unnormalized** drag force coefficient integral for a node shard.

    Returns the partial sum ``sum_i (force_vec_i · flow_dir) * area_i`` over the
    supplied nodes.  Sum these partial results across all shards/ranks and then
    divide by ``reference_area`` to obtain the final drag coefficient.
    """
    field_np = to_numpy(field_data)
    normals_np = to_numpy(normals)
    areas_np = to_numpy(cell_areas).reshape(-1)

    cp_values = field_np[:, 0]
    shear_values = field_np[:, 1:]

    pressure_force_vecs = cp_values.reshape(-1, 1) * normals_np
    u_sqr = u_velocity ** 2
    shear_force_vecs = shear_values * 2.0 / u_sqr

    total_force_vecs = pressure_force_vecs + shear_force_vecs
    flow_dir = np.array(flow_direction, dtype=total_force_vecs.dtype)
    drag_forces = np.sum(total_force_vecs * flow_dir, axis=1)
    return float(np.sum(drag_forces * areas_np))




def match_pred_target_shapes(pred: torch.Tensor, target: torch.Tensor):
    """Align prediction and target shapes safely for loss computation.

    Rules:
    - If shapes are equal: return as-is.
    - If prediction has leading singleton batch dim and target lacks it: squeeze pred.
    - If target has leading singleton batch dim and prediction lacks it: squeeze target.
    - If target lacks batch dim and prediction has it: add unsqueeze to target only if batch size == 1.
    - Otherwise, raise ValueError to avoid unintended broadcasting.
    """
    if not isinstance(pred, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise TypeError("match_pred_target_shapes requires torch.Tensor inputs")

    ps = tuple(pred.shape)
    ts = tuple(target.shape)

    if ps == ts:
        return pred, target

    # pred: [1, ...] vs target: [...]
    if len(ps) == len(ts) + 1 and ps[0] == 1 and ps[1:] == ts:
        return pred.squeeze(0), target

    # target: [1, ...] vs pred: [...]
    if len(ts) == len(ps) + 1 and ts[0] == 1 and ts[1:] == ps:
        return pred, target.squeeze(0)

    # Add batch dim to target if prediction has it and matches other dims
    if len(ps) == len(ts) + 1 and ps[1:] == ts:
        if ps[0] != 1:
            raise ValueError(
                f"Cannot align shapes: pred has batch size {ps[0]} while target has no batch dim"
            )
        return pred, target.unsqueeze(0)

    raise ValueError(f"Prediction shape {ps} and target shape {ts} mismatch; please adjust model/targets.")


def plot_drag_scatter(
    pred_cds: np.ndarray,
    targ_cds: np.ndarray,
    out_path: str | Path | None = None,
    title: str = "Drag coefficient: predicted vs target",
):
    """Plot predicted vs target drag coefficients with y=x reference line.

    The coefficient of determination (R^2) between predictions and targets is
    computed and annotated on the plot, then returned to the caller.
    """
    import matplotlib.pyplot as plt

    pred = np.asarray(pred_cds, dtype=np.float64).reshape(-1)
    targ = np.asarray(targ_cds, dtype=np.float64).reshape(-1)

    # Coefficient of determination (R^2) between predictions and targets.
    eps = 1e-12
    if pred.size > 0:
        ss_res = float(np.sum((pred - targ) ** 2))
        ss_tot = float(np.sum((targ - np.mean(targ)) ** 2))
        r2 = 1.0 - ss_res / (ss_tot + eps)
    else:
        r2 = float("nan")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(targ, pred, s=12, alpha=0.7, edgecolors="none")

    min_val = float(np.min([pred.min(), targ.min()])) if pred.size > 0 else 0.0
    max_val = float(np.max([pred.max(), targ.max()])) if pred.size > 0 else 1.0
    ax.plot([min_val, max_val], [min_val, max_val], linestyle="--", color="black", linewidth=1)

    # Annotate the R^2 score in the upper-left corner of the axes.
    ax.text(
        0.05, 0.95,
        f"$R^2 = {r2:.4f}$",
        transform=ax.transAxes,
        va="top", ha="left",
        fontsize=12,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="gray"),
    )

    ax.set_title(title)
    ax.set_xlabel("Target Cd")
    ax.set_ylabel("Predicted Cd")
    ax.set_aspect("equal", adjustable="box")

    fig.tight_layout()

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200)

    plt.close(fig)

    return r2


def save_metrics(metrics: dict, out_path: str | Path):
    """Save a dict of metrics to a JSON file (mirrors ``plot_drag_scatter`` I/O).

    Values that are torch tensors or NumPy scalars are converted to plain
    Python floats so the output is JSON-serialisable.
    """
    def _to_py(v):
        if isinstance(v, torch.Tensor):
            return float(v.detach().cpu().item())
        if isinstance(v, (np.floating, np.integer)):
            return float(v)
        return v

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serialisable = {str(k): _to_py(v) for k, v in metrics.items()}
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(serialisable, f, indent=2)

    return out_path

def load_manifest(path: str | Path) -> dict:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def map_run_ids_to_dataset_positions(dataset, run_ids: list) -> list[int]:
    """
    Manifest stores run IDs (e.g., 123, 456) that must match entries in dataset.indices.
    We convert them to dataset positions so Subset(dataset, positions) works with __getitem__ mapping.
    """
    if not hasattr(dataset, "indices"):
        raise AttributeError(
            "Dataset has no attribute 'indices'. "
            "Either add it to the dataset, or store dataset positions in the manifest."
        )

    # dataset.indices: list of run ids in the order the dataset exposes them
    pos_by_run_id = {rid: i for i, rid in enumerate(list(getattr(dataset, "indices")))}

    missing = [rid for rid in run_ids if rid not in pos_by_run_id]
    if missing:
        raise ValueError(
            f"{len(missing)} run IDs from manifest not found in dataset.indices. "
            f"Examples: {missing[:10]}"
        )

    return [int(pos_by_run_id[rid]) for rid in run_ids]

def parse_components(components: dict) -> dict:
    """Parse loss component specs into a plain-Python dict.

    Converts each component's ``indices`` field into a Python ``slice``.
    This intentionally does *not* mutate the input object (which may be a
    Hydra/OmegaConf DictConfig).

    Accepted formats:
    - indices: [start, stop]
    - indices: [start, stop, step]
    """
    parsed: dict = {}

    for name, spec in components.items():
        # Ensure we return plain dicts even if spec is a DictConfig
        spec_dict = dict(spec)

        if "indices" not in spec_dict:
            raise KeyError(f"Component '{name}' is missing required key: 'indices'")

        indices = spec_dict["indices"]

        # OmegaConf represents YAML lists as ListConfig; normalize to Python list
        if isinstance(indices, ListConfig):
            indices = list(indices)

        if isinstance(indices, slice):
            idx_slice = indices
        elif isinstance(indices, int):
            # Single channel index -> keep channel dim via a length-1 slice
            idx_slice = slice(indices, indices + 1)
        elif isinstance(indices, (list, tuple)):
            if len(indices) == 2:
                idx_slice = slice(indices[0], indices[1])
            elif len(indices) == 3:
                idx_slice = slice(indices[0], indices[1], indices[2])
            else:
                raise ValueError(
                    f"Component '{name}' has invalid indices length {len(indices)}; "
                    "expected [start, stop] or [start, stop, step]."
                )
        else:
            raise TypeError(
                f"Component '{name}' indices must be an int, list/tuple, or slice; got {type(indices).__name__}"
            )

        spec_dict["indices"] = idx_slice
        parsed[str(name)] = spec_dict

    return parsed


def get_global_stats(
    reduction: float, 
    cache_dir: str|Path, 
    stand_vars: list = None, 
    data_dir: str = None,          # Optional if cached
    manifest_path: str = None,     # Optional if cached
    enable_cache: bool = True,
    stats_subdir: str = "global_stats",
):
    # Separate from `cache_dir` (which is also the per-run mesh cache path
    # used below) so different stand_vars profiles can cache their aggregated
    # stats independently without colliding or forcing mesh re-decimation.
    cache_path_stats = Path(cache_dir) / stats_subdir
    cache_file = cache_path_stats / f"decimated_{reduction}_global_stats.pt" # .pt is standard for torch

    # --- 1. THE FAST PATH ---
    if enable_cache and cache_file.exists():
        cached = torch.load(cache_file)
        # Only trust the cache if it covers every requested variable.  A stale
        # cache computed before a new var (e.g. 'cd') was added to stand_vars
        # would otherwise be returned silently, dropping that var's stats and
        # leaving it un-standardized downstream.
        requested = set(stand_vars) if stand_vars is not None else set()
        missing = requested - set(cached.keys())
        if not missing:
            return cached
        print(
            f"[get_global_stats] Cached stats at {cache_file} are missing "
            f"{sorted(missing)}; recomputing from scratch."
        )

    # --- 2. THE GUARD RAIL ---
    if data_dir is None or manifest_path is None:
        raise ValueError(
            f"Cache not found at {cache_file}. "
            "You must provide 'data_dir' and 'manifest_path' to compute stats."
        )

    # --- 3. THE SLOW PATH ---
    cache_path_stats.mkdir(parents=True, exist_ok=True)
    
    preprocessor = DrivAerMLPreProcessor(data_dir=data_dir)
    train_indexes = load_manifest(manifest_path)["train"]["index"]
    scalers = {name: StandardScaler() for name in stand_vars}

    for idx in train_indexes:
        data = preprocessor.load_data(index=idx, reduction=reduction, enable = enable_cache, cache_path = cache_dir)
        for name, sub_vars in stand_vars.items():
            components = [data[k] for k in sub_vars if k in data]
            # Skip vars absent for this sample (e.g. mixed-label runs without cd)
            if not components:
                continue
            arr = np.concatenate(components, axis=-1) if len(components) > 1 else components[0]
            scalers[name].partial_fit(arr)

    stats = {name: {
        "mean": torch.tensor(scaler.mean_, dtype=torch.float32),
        "std": torch.tensor(scaler.scale_, dtype=torch.float32)
    } for name, scaler in scalers.items()}

    torch.save(stats, cache_file)
    return stats

def get_checkpoint_path(
    dir: str,
    model_name: str,
    run_folder: str,
    filename: str,
    **kwargs
) -> Path:
    """Construct checkpoint path based on directory, model name, folder, and file name."""

    model_dir = Path(dir) / model_name

    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    if run_folder is None:
        # Filter for directories that start with 'run_'
        all_runs = [d for d in model_dir.iterdir() if d.is_dir() and d.name.startswith("run_")]

        if not all_runs:
            raise FileNotFoundError(f"No run folders found in {model_dir}")

        # Sort folders alphabetically (ascending order: oldest to newest)
        all_runs.sort(key=lambda x: x.name)

        # Grab the very last item in the sorted list (the newest run)
        selected_folder = all_runs[-1]
        print(f"No run specified. Falling back to newest run: {selected_folder.name}")
    else:
        selected_folder = model_dir / run_folder

    # Build final path
    ckpt_path = selected_folder / filename
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
    return ckpt_path