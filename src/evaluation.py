import torch
import numpy as np
from src.plotting import DrivAerPlotter


def compute_metrics(predictions, targets, field_names=None):
    """
    Compute evaluation metrics.
    
    Args:
        predictions: Model predictions
        targets: Ground truth
        field_names: Optional list of field names for per-field metrics
        
    Returns:
        dict: Metrics dictionary
    """
    def _as_float(x):
        return float(x.detach().cpu().item() if isinstance(x, torch.Tensor) else x)

    metrics = {}
    
    # Overall metrics
    mse_t = torch.nn.functional.mse_loss(predictions, targets)
    mae_t = torch.nn.functional.l1_loss(predictions, targets)
    rmse_t = torch.sqrt(mse_t)
    
    # Relative error (avoid division by zero)
    eps = 1e-12
    diff = predictions - targets
    rel_error_L1_t = torch.norm(diff, p=1) / (torch.norm(targets, p=1) + eps)
    rel_error_L2_t = torch.norm(diff, p=2) / (torch.norm(targets, p=2) + eps)

    target_range_t = targets.max() - targets.min()
    nrmse_t = rmse_t / (target_range_t + eps)

    metrics['overall'] = {
        'mse': _as_float(mse_t),
        'rmse': _as_float(rmse_t),
        'mae': _as_float(mae_t),
        'nrmse': _as_float(nrmse_t),
        'relative_error_L1': _as_float(rel_error_L1_t),
        'relative_error_L2': _as_float(rel_error_L2_t)
    }
    
    # Per-field metrics
    if field_names is not None and predictions.dim() > 1:
        for i, field_name in enumerate(field_names):
            field_pred = predictions[:, i]
            field_target = targets[:, i]
            
            field_mse_t = torch.nn.functional.mse_loss(field_pred, field_target)
            field_mae_t = torch.nn.functional.l1_loss(field_pred, field_target)
            field_rmse_t = torch.sqrt(field_mse_t)

            field_diff = field_pred - field_target
            rel_error_L1_t = torch.norm(field_diff, p=1) / (torch.norm(field_target, p=1) + eps)
            rel_error_L2_t = torch.norm(field_diff, p=2) / (torch.norm(field_target, p=2) + eps)

            field_target_range_t = field_target.max() - field_target.min()
            field_nrmse_t = field_rmse_t / (field_target_range_t + eps)
            
            metrics[field_name] = {
                'mse': _as_float(field_mse_t),
                'rmse': _as_float(field_rmse_t),
                'mae': _as_float(field_mae_t),
                'nrmse': _as_float(field_nrmse_t),
                'relative_error_L1': _as_float(rel_error_L1_t),
                'relative_error_L2': _as_float(rel_error_L2_t)
            }
    
    return metrics


def flatten_metrics(metrics):
    flat = {}
    for key, value in metrics.items():
        if isinstance(value, dict):
            for metric_name, metric_value in value.items():
                flat[f"{key}_{metric_name}"] = metric_value
        else:
            flat[str(key)] = value
    return flat


def save_per_sample_metrics(per_sample_metrics, output_path):
    if not per_sample_metrics:
        return
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    flat_rows = [flatten_metrics(row) for row in per_sample_metrics]
    fieldnames = list(flat_rows[0].keys())
    for row in flat_rows[1:]:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    import csv
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flat_rows)
    print(f"📄 Per-sample metrics saved to: {output_path}")

def print_metrics(metrics):
    """Print evaluation metrics."""
    print("\n" + "="*60)
    print("Evaluation Metrics")
    print("="*60)
    
    # Overall metrics
    if 'overall' in metrics:
        print("\nOverall:")
        for metric_name, value in metrics['overall'].items():
            print(f"  {metric_name.upper():20s}: {value:.6f}")
    
    # Per-field metrics
    for key, value in metrics.items():
        if key != 'overall':
            print(f"\n{key.capitalize()}:")
            for metric_name, metric_value in value.items():
                print(f"  {metric_name.upper():20s}: {metric_value:.6f}")

def visualize_sample(predictions, targets, positions, field_names, sample_idx, cfg):
    """
    Visualize predictions vs ground truth using comparison plots (1x3 layout).
    
    Args:
        predictions: Model predictions (num_points, num_fields)
        targets: Ground truth (num_points, num_fields)
        positions: Point cloud positions (num_points, 3)
        field_names: List of field names (e.g., ['pressure', 'shear_stress'])
        sample_idx: Sample index for labeling
        cfg: Config with visualization settings
    """
    print("\n Generating Comparison Visualizations")
    
    plotter = DrivAerPlotter(points=positions)
    

    target_names = [f"target_{field}" for field in field_names]
    pred_names = [f"pred_{field}" for field in field_names]
    error_names = [f"error_{field}" for field in field_names]

    error_fields = np.abs(predictions - targets)

    plotter.add_fields(field_names=target_names, fields=targets)
    plotter.add_fields(field_names=pred_names, fields=predictions)
    plotter.add_fields(field_names=error_names, fields=error_fields)


    visualize_names = pred_names + target_names
   
    for name in visualize_names :

        clim = [-1, 0.5] if "pressure" in name.lower() else None
        
        plotter.plot_field(
        index=sample_idx,
            field_name=name,
            point_size= cfg.evaluation.point_size,
            cmap= cfg.evaluation.cmap,
            background= cfg.evaluation.background,
            percentile_clip=cfg.evaluation.percentile_clip,
            enable=True,
            clim = clim
        )
    
    for name in error_names:
        plotter.plot_field(
        index=sample_idx,
            field_name=name,
            point_size= cfg.evaluation.point_size,
            cmap= "reds",
            background= cfg.evaluation.background,
            percentile_clip=cfg.evaluation.percentile_clip,
            enable=True
        )


    # Create comparison plots for each field (1x3: target | pred | error)
    # for field_name in field_names:
    #     print(f"  Creating comparison plot for {field_name}...")
    #     plotter.plot_comparison(
    #         index=sample_idx,
    #         field_name=field_name,
    #         point_size= cfg.evaluation.point_size,
    #         cmap= cfg.evaluation.cmap,
    #         background= cfg.evaluation.background,
    #         percentile_clip=cfg.evaluation.percentile_clip,
    #         enable=True
    #     )

    plotter.save_for_paraview(
        filename="point_cloud",
        index=sample_idx
    )
