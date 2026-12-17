"""Check that PyTorch and the mesh dependencies can run together."""

import pyvista as pv
import torch
import torch_geometric


def main():
    cuda_available = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_available else "cpu")
    print(f"PyTorch {torch.__version__}, PyG {torch_geometric.__version__}, PyVista {pv.__version__}")
    print(f"Device: {device}")
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            print(f"GPU {index}: {torch.cuda.get_device_name(index)}")

    mesh = pv.Sphere().triangulate()
    points = torch.as_tensor(mesh.points, device=device)
    print(f"Mesh tensor: {tuple(points.shape)} on {points.device}")


if __name__ == "__main__":
    main()
