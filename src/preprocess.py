from pathlib import Path
import functools
import inspect

import numpy as np
import pandas as pd
import pyvista as pv

# decorator to cache loaded data

def cache_result(filename:str, cache_dir: str = ".cache"):
    def decorator(func):
        # Forward `cache_path` into the wrapped function only when it declares
        # the parameter, so inner cached calls (e.g. the drag cache) can reuse
        # the same cache directory instead of falling back to the default.
        accepts_cache_path = "cache_path" in inspect.signature(func).parameters

        def _call(args, kwargs, cache_path):
            if accepts_cache_path:
                return func(*args, cache_path=cache_path, **kwargs)
            return func(*args, **kwargs)

        @functools.wraps(func)
        def wrapper(*args, cache_path = None, enable = False, **kwargs):
            if not enable:
                return _call(args, kwargs, cache_path)

            # determine index argument (works for bound methods and plain functions)
            index = kwargs.get("index", None)
            if index is None and len(args) > 1:
                index = args[1]

            # build a stable cache filename (do not mutate outer `filename`)
            fname = filename
            if "reduction" in kwargs:
                fname = f"decimated_{kwargs['reduction']}_" + fname

             # choose base cache directory: explicit cache_path wins, otherwise decorator cache_dir
            base = Path(cache_path) if cache_path is not None else Path(cache_dir)


            if index is not None:
                cache_file = base / f"run_{index}"/ fname
            else:
                cache_file = base / fname

            # ensure .npy suffix for clarity
            if not str(cache_file).lower().endswith(".npy"):
                cache_file = Path(str(cache_file) + ".npy")
            
            # load if exists
            if cache_file.exists():
                result = np.load(cache_file, allow_pickle=True)

                # object arrays store dicts etc.
                if getattr(result, "dtype", None) is not None and result.dtype.kind == "O":
                    return result.item()
                return result

            # compute, save and return
            result = _call(args, kwargs, cache_path)
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_file, result)
            return result
        return wrapper
    return decorator


#calculate area total

def print_area(mesh:pv.PolyData, message = "TOTAL AREA:", verbose: bool = True):
    if verbose:
        print(message, mesh.area)


# ---------------------------------------------------------------------------
# Reusable mesh-processing helpers
# ---------------------------------------------------------------------------

def decimate_mesh(
    mesh: pv.PolyData,
    reduction: float,
    verbose: bool = False,
    **kwargs,
) -> pv.PolyData:
    """Decimate a PolyData mesh while preserving cell/point data arrays.

    Performs a cell_data → point_data round-trip so that all data arrays
    survive the decimation, then converts back to cell data.

    Args:
        mesh: Input surface mesh.
        reduction: Target fraction of cells to remove (0, 1).
        verbose: Print area diagnostics.
        **kwargs: Forwarded to ``pv.PolyData.decimate_pro``.

    Returns:
        Decimated mesh with cell data restored.
    """
    if reduction <= 0 or reduction >= 1:
        raise ValueError("Reduction must be between 0 and 1.")

    mesh_cells = mesh.n_cells
    mesh = mesh.cell_data_to_point_data()
    triangulated = mesh.triangulate()
    print_area(triangulated, "TOTAL AREA TRIANGULATED:", verbose=verbose)

    # Adjust reduction factor for cell-count change after triangulation
    adjusted = 1 - ((1 - reduction) * (mesh_cells / triangulated.n_cells))
    adjusted = max(0.0, min(0.99, adjusted))

    decimated = triangulated.decimate_pro(
        adjusted, feature_angle=45, preserve_topology=True, **kwargs
    )
    decimated = decimated.point_data_to_cell_data()
    print_area(decimated, "TOTAL AREA DECIMATED:", verbose=verbose)
    return decimated


def compute_cell_edges(mesh: pv.PolyData) -> np.ndarray:
    """Build a cell-adjacency edge index from shared edges.

    Returns:
        np.ndarray of shape ``[2, E]`` (int64) — source/target cell IDs.
    """
    source_nodes: list[int] = []
    target_nodes: list[int] = []
    for cell_id in range(mesh.n_cells):
        for neighbor_id in mesh.cell_neighbors(ind=cell_id, connections="edges"):
            source_nodes.append(cell_id)
            target_nodes.append(neighbor_id)
    return np.asarray([source_nodes, target_nodes], dtype=np.int64).reshape(2, -1)


def extract_geometry_features(
    mesh: pv.PolyData, compute_edges: bool = False
) -> dict[str, np.ndarray]:
    """Extract standard geometric ML features from a surface mesh.

    Computes point coords, cell centers, point/cell normals, cell areas,
    and (optionally) cell-edge connectivity.

    Args:
        mesh: Input surface mesh.
        compute_edges: When False, skip the (slow) cell-adjacency edge
            computation and omit the ``geometry_center_edges`` key.

    Returns:
        Dict with keys: ``geometry_points``, ``geometry_centers``,
        ``geometry_point_normals``, ``geometry_center_normals``,
        ``geometry_areas``, ``bbox_center``, ``bbox_scale`` and, when
        ``compute_edges`` is True, ``geometry_center_edges``.
    """
    mesh = mesh.compute_normals(
        cell_normals=True, point_normals=True, inplace=True, auto_orient_normals=True
    )

    centers = np.asarray(mesh.cell_centers().points, dtype=np.float32).reshape(-1, 3)

    features = {
        "geometry_points": np.asarray(mesh.points, dtype=np.float32).reshape(-1, 3),
        "geometry_centers": centers,
        "geometry_point_normals": np.asarray(mesh.point_data["Normals"], dtype=np.float32).reshape(-1, 3),
        "geometry_center_normals": np.asarray(mesh.cell_data["Normals"], dtype=np.float32).reshape(-1, 3),
        "geometry_areas": np.asarray(mesh.compute_cell_sizes().cell_data["Area"], dtype=np.float32).reshape(-1, 1),
    }

    # Per-sample bounding box of the geometry (same points used as pos_key),
    # for isotropic per-sample position normalization + scale conditioning.
    bbox_min = centers.min(axis=0)
    bbox_max = centers.max(axis=0)
    features["bbox_center"] = ((bbox_min + bbox_max) / 2.0).astype(np.float32).reshape(1, 3)
    features["bbox_scale"] = np.array([[((bbox_max - bbox_min).max() / 2.0)]], dtype=np.float32)

    if compute_edges:
        features["geometry_center_edges"] = compute_cell_edges(mesh)
    return features


def preprocess_mesh(
    mesh_path: str | Path, reduction: float = 0.0, compute_edges: bool = False
) -> dict[str, np.ndarray]:
    """Load an external mesh file and extract geometry features for inference.

    Reads an STL or VTP file, triangulates if necessary, optionally decimates,
    and returns the standard geometry feature dict (no physics fields).

    Args:
        mesh_path: Path to a ``.stl`` or ``.vtp`` mesh file.
        reduction: Fraction of cells to remove via decimation (0, 1).
                   0 or negative means no decimation.
        compute_edges: When False, skip cell-adjacency edge computation.

    Returns:
        Dict with the same keys as :func:`extract_geometry_features`.
    """
    mesh_path = Path(mesh_path)
    if not mesh_path.exists():
        raise FileNotFoundError(f"Mesh not found: {mesh_path}")

    mesh = pv.read(str(mesh_path))
    if not isinstance(mesh, pv.PolyData):
        mesh = mesh.extract_surface()

    if reduction > 0.0:
        mesh = decimate_mesh(mesh, reduction=reduction)
    else:
        mesh = mesh.triangulate()

    return extract_geometry_features(mesh, compute_edges=compute_edges)


#----------------------------------------------------------------------------------------------------
class DrivAerMLPreProcessor:
    
    def __init__(self, data_dir: str | Path):
        data_dir = Path(data_dir).expanduser().resolve()
        if not data_dir.exists():
            raise FileNotFoundError(f"Data directory {data_dir} does not exist.")
        self.data_dir = data_dir
        self.indexes = self.find_indexes()

    def find_indexes(self):
        return sorted([int(car_dir.name.split("_")[-1]) for car_dir in self.data_dir.glob("run_*")])
    
    def __len__(self):
        return len(self.indexes)
    
    def _log(self, *args, verbose: bool = False):
        if verbose:
            print(*args)

    @cache_result("geometry_physicsFields.npy")
    def load_data(self, index: int, reduction: float = 0, data_dict:dict = {}, verbose: bool = True,
                  cache_path: str | Path | None = None, compute_edges: bool = False) -> dict:
        car_dir = self.data_dir / f"run_{index}"
        vtp_file = car_dir / f"boundary_{index}.vtp"

        if not vtp_file.exists():
            raise FileNotFoundError(f"VTP file {vtp_file} does not exist.")

        mesh = pv.read(vtp_file)

        self._log(f"[run_{index}] loaded {mesh.n_cells:,} cells, area={mesh.area:.3f}", verbose=verbose)

        if reduction > 0.0:
            mesh = decimate_mesh(mesh, reduction=reduction, verbose=False)
            self._log(
                f"[run_{index}] decimated (reduction={reduction}) -> "
                f"{mesh.n_cells:,} cells, area={mesh.area:.3f}",
                verbose=verbose,
            )

        # Geometry features (reusable helper)
        data = extract_geometry_features(mesh, compute_edges=compute_edges)

        # DrivAerML-specific physics fields
        data["pressure"] = np.asarray(mesh.cell_data["CpMeanTrim"], dtype=np.float32).reshape(-1, 1)
        data["shear_stress"] = np.asarray(mesh.cell_data["wallShearStressMeanTrim"], dtype=np.float32).reshape(-1, 3)

        # Drag coefficient — stored as [1, 1] so it flows through the
        # standardization stats machinery unchanged.  Runs without a drag
        # entry simply omit the key (mixed-label data).
        try:
            drag = self.load_drag(index=index, enable_cache=True, cache_path=cache_path)
            data["cd"] = np.asarray([[drag]], dtype=np.float32)
            self._log(f"[run_{index}] cd={drag:.6f}", verbose=verbose)
        except KeyError:
            self._log(f"[run_{index}] no drag entry (field-only sample)", verbose=verbose)

        data_dict.update(data)

        return data_dict
    

    @cache_result("combined_runs_drag_cache.npy")
    def _load_drag_cache(self) -> dict:
        """Load the combined drag CSV once and cache it as a binary dict.

        Returns:
            dict[int, float]: mapping run_id -> Cd
        """
        filepath = self.data_dir.parent / "driv_drag" / "combined_runs.csv"
        if not filepath.exists():
            raise FileNotFoundError(f"Drag summary not found: {filepath}")

        df = pd.read_csv(filepath)
        
        return df.set_index("run_id")["Cd"].to_dict()

    def load_drag(self, index: int, enable_cache: bool = True, cache_path: str | Path | None = None) -> float:
        """Return Cd for a given run index.

        Uses a cached binary dict to avoid repeatedly reading the CSV.
        """
        drag_cache = self._load_drag_cache(enable=enable_cache, cache_path=cache_path)
        if index not in drag_cache:
            raise KeyError(f"run_id {index} not found in drag cache")
        return float(drag_cache[index])
    
    @cache_result("keys.npy")
    def extract_keys(self, index: int, reduction:float, data:dict, keys:list = None) -> dict:
        if any(key not in data for key in keys):
            data = self.load_data(index=index, data_dict=data, reduction = reduction, enable=True )
        return {key: data[key] for key in keys if key in data}


def _cache_one(args: tuple) -> tuple:
    """Module-level worker (picklable) that builds the cache for a single run."""
    run_index, data_dir, cache_dir, reduction, compute_edges = args
    try:
        pre = DrivAerMLPreProcessor(data_dir)
        pre.load_data(
            index=run_index,
            reduction=reduction,
            enable=True,
            cache_path=cache_dir,
            verbose=True,
            compute_edges=compute_edges,
        )
        return run_index, None
    except Exception as exc:  # noqa: BLE001 - report per-run failures, keep going
        return run_index, str(exc)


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
                print(f"\r{desc}: {i + 1}/{total}", end="", flush=True)
                yield item
            print()

    parser = argparse.ArgumentParser(
        description="Build the preprocessed dataset cache for all runs in parallel."
    )
    parser.add_argument("--data_dir", type=str, default="data/drivaerml")
    parser.add_argument("--cache_dir", type=str, default=".cache")
    parser.add_argument("--reduction", type=float, default=0.85)
    parser.add_argument(
        "--num_workers",
        type=int,
        default=mp.cpu_count(),
        help="Number of parallel worker processes (default: all CPUs).",
    )
    parser.add_argument(
        "--edges",
        action="store_true",
        help="Compute cell-adjacency edges (geometry_center_edges). Off by default "
             "because it is slow and only needed for the GNN dataset.",
    )
    args = parser.parse_args()

    preprocessor = DrivAerMLPreProcessor(args.data_dir)
    all_indices = preprocessor.indexes
    print(f"Found {len(all_indices)} runs in {args.data_dir}")
    print(
        f"Caching to '{args.cache_dir}' at reduction={args.reduction} "
        f"with {args.num_workers} workers "
        f"(edges {'ON' if args.edges else 'OFF'}) ...\n"
    )

    worker_args = [
        (idx, args.data_dir, args.cache_dir, args.reduction, args.edges)
        for idx in all_indices
    ]

    failures = []
    with mp.Pool(processes=args.num_workers) as pool:
        for run_idx, err in tqdm(
            pool.imap_unordered(_cache_one, worker_args),
            total=len(all_indices),
            desc="caching",
        ):
            if err:
                failures.append((run_idx, err))
                print(f"\n[ERROR] run {run_idx}: {err}")

    print(f"\nDone. {len(all_indices) - len(failures)}/{len(all_indices)} runs cached.")
    if failures:
        print(f"{len(failures)} run(s) failed: {[i for i, _ in failures]}")
