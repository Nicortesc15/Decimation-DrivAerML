import numpy as np
import pyvista as pv
import functools
import torch

from pathlib import Path
from typing import Optional, Tuple
from datetime import datetime


# Decorator to save images with a format

def save_plot(filename:str, save_dir: str = "plots"):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, enable = False, **kwargs):

            if not enable:
                return func(*args, **kwargs)
            # call funciton and get object
            result = func(*args, **kwargs)

            plotter = result if isinstance(result, pv.Plotter) else None

            if plotter is None:
                print("No plotter object found, skipping save")
                return result
            
            plotter.camera_position = 'yz'
            plotter.camera.elevation = 20
            plotter.camera.azimuth = 150
            # get index
            index = kwargs.get("index", None)
            
            # resolve path and filename
            fname = filename
            timestamp = datetime.now().strftime("%Y_%m_%d")
            if "field_name" in kwargs:
                fname = f"{kwargs['field_name']}_{fname}.png"
            else:
                fname = f"{fname}.png"

            base = Path(save_dir)

            if index is not None:
                file_path = base / f"run_{index}" / timestamp / fname
            else:
                file_path = base / f"comparison" / timestamp / fname

            file_path.parent.mkdir(parents=True, exist_ok=True)

            plotter.screenshot(str(file_path))
            
            print(f" Saved screenshot to {file_path}")

            return result
        return wrapper
    return decorator



class DrivAerPlotter:

    def __init__(self, points: np.ndarray | torch.Tensor):
        if isinstance(points, torch.Tensor):
            points = points.detach().cpu().numpy()
        self.cloud:pv.PolyData = pv.PolyData(points)
    
    def add_field(self, field_name: str, field: np.ndarray | torch.Tensor):
        if isinstance(field, torch.Tensor):
            field = field.detach().cpu().numpy()
        
        if len(field) != len(self.cloud.points):
            raise ValueError(f"Field length {len(field)} doesn't match points {len(self.cloud.points)}")
        
        self.cloud[field_name] = field

    def add_fields(self, field_names: list[str], fields: np.ndarray | torch.Tensor):
        if isinstance(fields, torch.Tensor):
            fields = fields.detach().cpu().numpy()
        
        if fields.ndim == 1:
            if len(field_names) != 1:
                raise ValueError(f"Got 1 field but {len(field_names)} names")
            self.add_field(field_names[0], fields)
        else:
            if len(field_names) != fields.shape[1]:
                raise ValueError(f"Got {fields.shape[1]} fields but {len(field_names)} names")
            for i, name in enumerate(field_names):
                self.add_field(name, fields[:, i])
    
    def get_keys(self):
        return list(self.cloud.array_names)

    @save_plot("plot")
    def plot_field(self, 
                   index: int = None,
                   field_name:str = "pressure",
                   point_size:float = 5.0, 
                   cmap:str = "coolwarm",
                   show_edges: bool = False,
                   opacity: float = 1.0,
                   background: str = "white",
                   window_size: Tuple[int, int] = (1024, 768),
                   percentile_clip: Optional[Tuple[float, float]] = None,
                   clim = None

    ):
        """
        Plot a scalar field on the point cloud.
        
        Args:
            index: Run index for organized saving
            field_name: Name of field to visualize
            point_size: Size of point markers
            cmap: Colormap name
            title: Plot title
            show_edges: Show mesh edges
            opacity: Point opacity (0-1)
            background: Background color
            window_size: Window size (width, height)
            show_plot: Whether to show interactive plot (requires display)
        """
        available_keys = self.get_keys()
        if field_name not in available_keys:
            raise ValueError(
                f"Field '{field_name}' not found. Available fields: {available_keys}"
            )
        
        field_data = self.cloud[field_name]

        
        if percentile_clip is not None and clim is None:
            # Use percentiles to ignore outliers
            vmin = np.round(np.percentile(field_data, percentile_clip[0]),1)
            vmax = np.round(np.percentile(field_data, percentile_clip[1]),1)
            clim = [vmin, vmax]
        elif clim is None:
            vmin = field_data.min()
            vmax = field_data.max()
            clim = [vmin, vmax]

        field_name_title = field_name.replace('_', ' ').capitalize()

        sargs = dict(
            title = field_name_title, 
            label_font_size=20, # 50% bigger labels
            title_font_size=32, # 50% bigger title
            fmt='%.2f',         # Two decimal places
        )
        
        # Use offscreen rendering for containers without display
        plotter = pv.Plotter(window_size=window_size, off_screen = True)
        plotter.add_mesh(
            self.cloud,
            scalars=field_name,
            point_size=point_size,
            cmap=cmap,
            show_edges=show_edges,
            opacity=opacity,
            render_points_as_spheres = True,
            clim=clim,
            scalar_bar_args=sargs
        )
        plotter.add_title(field_name_title, font_size=20)
        plotter.add_axes()
        plotter.set_background(background)

        return plotter
    
    @save_plot("comparison")
    def plot_comparison(self, 
                       index: int = None,
                       field_name: str = "pressure",
                       point_size: float = 5.0,
                       cmap: str =  "RdBu_r",
                       show_edges: bool = False,
                       opacity: float = 1.0,
                       background: str = "white",
                       window_size: Tuple[int, int] = (2400, 800),
                       percentile_clip: Optional[Tuple[float, float]] = None
    ):
        """
        Create a 1x3 comparison plot: Ground Truth | Prediction | Error.
        
        Args:
            index: Run index for organized saving
            target_field: Name of ground truth field
            pred_field: Name of prediction field
            point_size: Size of point markers
            cmap: Colormap name for target and prediction
            show_edges: Show mesh edges
            opacity: Point opacity (0-1)
            background: Background color
            window_size: Window size (width, height) - adjusted for 3 panels
            field_name: Field name for filename (used by decorator)
        """
        available_keys = self.get_keys()
        target_field = f"target_{field_name}"
        pred_field=f"pred_{field_name}"
        
        # Validate fields exist
        if target_field not in available_keys:
            raise ValueError(f"Target field '{target_field}' not found. Available: {available_keys}")
        if pred_field not in available_keys:
            raise ValueError(f"Prediction field '{pred_field}' not found. Available: {available_keys}")
        
        # Compute error if not already present
        error_field = f"error_{field_name}"
        if error_field not in available_keys:
            target_data = self.cloud[target_field]
            pred_data = self.cloud[pred_field]
            self.cloud[error_field] = np.abs(target_data - pred_data)
        
        # Get data range for consistent colorbar across target and prediction
        target_data = self.cloud[target_field]
        pred_data = self.cloud[pred_field]


        if percentile_clip is not None:
            # Use percentiles to ignore outliers
            # combined_data = np.concatenate([target_data, pred_data])
            vmin = np.percentile(target_data, percentile_clip[0])
            vmax = np.percentile(target_data, percentile_clip[1])
        else:
            vmin = min(target_data.min(), pred_data.min())
            vmax = max(target_data.max(), pred_data.max())
       
        
        # Create 1 row x 3 columns plotter
        plotter = pv.Plotter(shape=(1, 3), window_size=window_size, off_screen=True)
        
        # --- Subplot 1: Ground Truth ---
        plotter.subplot(0, 0)
        plotter.add_mesh(
            self.cloud,
            scalars=target_field,
            point_size=point_size,
            cmap=cmap,
            show_edges=show_edges,
            opacity=opacity,
            render_points_as_spheres=True,
            clim=[vmin, vmax],
            scalar_bar_args={'title': 'Ground Truth', 'vertical': True}
        )
        plotter.add_title(f"Ground Truth - {field_name}", font_size=14)
        plotter.add_axes()
        plotter.set_background(background)
        
        # --- Subplot 2: Prediction ---
        plotter.subplot(0, 1)
        plotter.add_mesh(
            self.cloud,
            scalars=pred_field,
            point_size=point_size,
            cmap=cmap,
            show_edges=show_edges,
            opacity=opacity,
            render_points_as_spheres=True,
            clim=[vmin, vmax],
            scalar_bar_args={'title': 'Prediction', 'vertical': True}
        )
        plotter.add_title(f"Prediction - {field_name}", font_size=14)
        plotter.add_axes()
        plotter.set_background(background)
        
        # --- Subplot 3: Absolute Error ---
        plotter.subplot(0, 2)
        plotter.add_mesh(
            self.cloud,
            scalars=error_field,
            point_size=point_size,
            cmap="hot",  # Use hot colormap for errors
            show_edges=show_edges,
            opacity=opacity,
            render_points_as_spheres=True,
            scalar_bar_args={'title': 'Absolute Error', 'vertical': True}
        )
        plotter.add_title(f"Absolute Error - {field_name}", font_size=14)
        plotter.add_axes()
        plotter.set_background(background)
        
        # Link cameras for consistent viewing angle
        plotter.link_views()
        
        return plotter
    
    def save_for_paraview(self, 
                          filename: str,
                          save_dir: str = "paraview_exports",
                          index: Optional[int] = None,
                          file_format: str = "vtp") -> Path:
        """
        Save the point cloud data to a format readable by ParaView.
        
        Args:
            filename: Base filename (without extension)
            save_dir: Directory to save files
            index: Optional run index for organized saving
            file_format: File format ('vtp' for PolyData or 'vtu' for UnstructuredGrid)
        
        Returns:
            Path to the saved file
        """
        timestamp = datetime.now().strftime("%Y_%m_%d")
        fname = f"{filename}_{timestamp}.{file_format}"
        
        base = Path(save_dir)
        if index is not None:
            file_path = base / f"run_{index}" / fname
        else:
            file_path = base / fname
        
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save the polydata
        self.cloud.save(str(file_path))
        
        print(f"   Saved ParaView file to {file_path}")
        print(f"   Fields included: {self.get_keys()}")
        print(f"   Open with: paraview {file_path}")
        
        return file_path
if __name__ == "__main__":
    pass
    # data_dir = Path("data/drivaerml")
    
    # name = "DrivAerML"

    # match name:
    #     case "DummyDrivAerML":
    #         cfg = {
    #             "num_samples": 100,
    #             "min_nodes": 1000,
    #             "max_nodes": 5000,
    #             "feature_dim": 6,
    #             "output_dim":4,
    #             "seed": 42
    #         }
    #     case "DrivAerML":
    #         cfg = {
    #             "data_dir": data_dir,
    #             "cache_dir": ".cache",
    #             "features_keys": ["geometry_centers", "geometry_center_normals"],
    #             "pos_key":  "geometry_centers",
    #             "field_keys": ["pressure", "shear_stress"],
    #             "reduction": 0.99
    #         }

    # dataset = get_dataset(name, cfg)
    # print(f"Dataset length: {len(dataset)}")

    # if name == "DrivAerML":
    #     print(f"Available run indices: {dataset.indices}")

    # run_index = 11
    
    
    # input, target = dataset[run_index]  # Get first sample (run_1)

    # _, pos = input
    # pressure = target[:,0]

    # plotter = DrivAerPlotter(points=pos)
    # plotter.add_field("pressure", pressure)
    
    
    
    # print("\n" + "="*60)
    # print("Testing Offscreen Rendering (Container Mode)")
    # print("="*60)
    
    # # Test 1: Render and save without showing (works in container)
    # print(f"\n1. Rendering without display (off_screen=True)...")
    # plotter.plot_field(
    #     index=run_index, 
    #     field_name="pressure", 
    #     percentile_clip=[2, 98],
    #     enable=True  # Save screenshot
    # )
    

    










