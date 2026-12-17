import torch
import matplotlib
matplotlib.use('Agg')  # Must be before pyplot import
import matplotlib.pyplot as plt
from pathlib import Path
from src.utils import (
    set_seed, setup_device, setup_tensorboard, get_loss_function,
    CheckpointManager, load_checkpoint, EarlyStopping, count_parameters, print_config
)
class SliceVisualizer:
    """Visualize which parts of the car are detected by each slice"""
    
    def __init__(self, model):
        self.model = model
        self.slice_weights = []
        self.hook_handles = []
        
    def register_hooks(self):
        """Register forward hooks to capture slice weights"""
        def hook_fn(module, input, output):
            # Capture slice_weights from the attention module
            if hasattr(module, 'slice_weights'):
                self.slice_weights.append(module.slice_weights.detach().cpu())
        
        for block in self.model.blocks:
            handle = block.Attn.register_forward_hook(hook_fn)
            self.hook_handles.append(handle)
    
    def remove_hooks(self):
        """Remove all registered hooks"""
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles = []
    
    def get_slice_weights(self, data):
        """Run forward pass and collect slice weights"""
        self.slice_weights = []
        self.register_hooks()
        
        with torch.no_grad():
            _ = self.model(data)
        
        self.remove_hooks()
        return self.slice_weights
    
    def plot_slice_single(self, pos, slice_weights, sample_idx, slice_idx=1, layer_idx=1, head_idx=1, save_path=None):

        if pos.dim()>2:
            pos = pos[0]
        pos_np = pos.cpu().numpy()  # (N, 3)
        weights = slice_weights[layer_idx-1][0, head_idx-1].cpu().numpy()[:,slice_idx-1]  # (N, G)

        fig, ax = plt.subplots(figsize=(10,8), subplot_kw={'projection': '3d'})

        vmin, vmax = weights.min(), weights.max()

        scatter = ax.scatter(pos_np[:, 0], pos_np[:, 1], pos_np[:, 2],
                    c=weights, cmap='hot', s=1, alpha=1.0,
                    vmin=vmin, vmax=vmax)
        
        # Set equal aspect ratio for all axes
        x_range = pos_np[:, 0].max() - pos_np[:, 0].min()
        y_range = pos_np[:, 1].max() - pos_np[:, 1].min()
        z_range = pos_np[:, 2].max() - pos_np[:, 2].min()
        ax.set_box_aspect([x_range, y_range, z_range])
        # Remove grid
        ax.grid(False)
        ax.set_axis_off()
        fig.patch.set_facecolor('#808080')
        ax.set_facecolor('#808080')

        ax.view_init(elev=15, azim=160)
        
        plt.colorbar(scatter, ax=ax, shrink=0.6, label='Activation')
        #plt.tight_layout()
        
        if save_path:
            base = Path(save_path)
            fpath = base / f"run_{sample_idx}" / f'head_{head_idx}' / f'slice_{slice_idx}.png'
            fpath.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(fpath, dpi=150, bbox_inches='tight')
            print(f"Saved slice {slice_idx} to {fpath}")
        
        plt.close(fig)


        


def visualize_slice_activations(
    model,
    batch,
    pos_unscaled,
    sample_idx,
    slice_num,
    layer_idx=1,
    head_idx=1,
    save_path=None,
    device='cuda',
):
    """
    Standalone function to visualize slice activations for a given model and data sample.
    
    Args:
        model: Trained model with slice-based attention
        data: Tuple of (x, pos, condition) where:
            - x: (B, N, feature_dim) input features
            - pos: (B, N, 3) 3D positions
            - condition: (B, condition_dim) conditioning vector (optional)
        layer_idx: Which transformer layer to visualize (default: 0)
        head_idx: Which attention head to visualize (default: 0)
        num_cols: Number of columns in the subplot grid (default: 4)
        save_path: Path to save the figure (default: None, just displays)
        device: Device to run model on (default: 'cuda')
    
    Returns:
        slice_weights: List of slice weight tensors from each layer
    
    Example:
        >>> from src.slices import visualize_slice_activations
        >>> model = load_my_model()
        >>> data = (x, pos, condition)
        >>> visualize_slice_activations(
        ...     model, data,
        ...     layer_idx=0, head_idx=0,
        ...     save_path='plots/slice_activations.png'
        ... )
    """

    model.eval()
    model = model.to(device)
    
    # Move data to device

    batch = batch.to(device, non_blocking=True)

    x = batch.x
    pos = batch.pos
    edge_index = batch.edge_index
    condition = None

    input = (x, pos, condition, edge_index)

    # Create visualizer and get slice weights
    viz = SliceVisualizer(model)
    slice_weights = viz.get_slice_weights(input)
    
    # Create visualization
    for slice_idx in range(1,slice_num + 1):
        viz.plot_slice_single(
            pos=pos_unscaled,
            slice_weights=slice_weights,
            sample_idx = sample_idx,
            slice_idx= slice_idx,
            layer_idx=layer_idx,
            head_idx=head_idx,
            save_path=save_path
        )
    
    return slice_weights


# Example usage:
if __name__ == "__main__":
    pass