import torch
import torch.nn as nn
from torch_geometric import Data

class BaseScaler(nn.Module):

    def __init__(self):
        super().__init__()
        self.register_buffer("loc", torch.tensor(0.0))
        self.register_buffer("scale", torch.tensor(1.0))
        self.register_buffer("is_fitted", torch.tensor(False, dtype=torch.bool))

    def update(self, x: torch.Tensor):
        """
        Update the scaler parameters based on the provided data.
        This method should be called with training data to compute the mean and std.
        """
        raise NotImplementedError("Subclasses must implement the update method.")
    
    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalize the input data using the computed loc and scale.
        """

        return (x - self.loc) / self.scale

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Denormalize the input data using the computed loc and scale.
        """
        return x * self.scale + self.loc
    
class NonScaler(BaseScaler):
    """
    A no-op scaler that leaves data unchanged.
    Useful for ablation studies or when scaling is not desired.
    """

    def __init__(self):
        super().__init__()
        self.is_fitted.fill_(True)  # Mark as fitted since it does nothing
    
    def update(self, x: torch.Tensor):
        return self
    
    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return x
    
    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x


class MinMaxScaler(BaseScaler):
    """
    Scales each feature to the range [-1, 1] using min/max statistics.
    """
    def __init__(self):
        super().__init__()
        self.register_buffer("min_vals", torch.tensor(torch.inf))
        self.register_buffer("max_vals", torch.tensor(-torch.inf))

    def update(self, x: torch.Tensor) -> None:
        """
        Update min and max statistics for each feature.
        """
        x = x.reshape(-1, x.shape[-1])
        if self.min_vals.numel() == 1:  
            device = x.device
            D = x.shape[1]
            self.min_vals = torch.full((D,), torch.inf, device=device)
            self.max_vals = torch.full((D,), -torch.inf, device=device)
        batch_min = torch.min(x, dim=0)[0]
        batch_max = torch.max(x, dim=0)[0]
        self.min_vals = torch.minimum(self.min_vals, batch_min)
        self.max_vals = torch.maximum(self.max_vals, batch_max)

        if (self.max_vals >= self.min_vals).all():
            self.loc = (self.min_vals + self.max_vals) / 2
            self.scale = (self.max_vals - self.min_vals) / 2


class StandardScaler(BaseScaler):
    """
    Standardizes each feature to zero mean and unit variance.
    """
    def __init__(self):
        super().__init__()
        self.register_buffer("count", torch.tensor(0, dtype=torch.int32))
        self.register_buffer("sum", torch.tensor(0.0))
        self.register_buffer("sum_sq", torch.tensor(0.0))
        
    def update(self, x: torch.Tensor) -> None:
        """
        Update mean and variance statistics for each feature.
        """
        x = x.reshape(-1, x.shape[-1])
        batch_size = x.size(0)
        batch_sum = torch.sum(x, dim=0)
        batch_sum_sq = torch.sum(x ** 2, dim=0)
        self.count += batch_size
        self.sum += batch_sum
        self.sum_sq += batch_sum_sq

        if self.count > 0:
            self.loc = self.sum / self.count
            self.scale = torch.sqrt((self.sum_sq / self.count) - (self.loc ** 2))


# ============================================================================

SCALERS = {
    "none"      : NonScaler,
    "minmax"    : MinMaxScaler,
    "standard"  : StandardScaler
}

class PyGScaler(nn.Module):
    """
    A wrapper that applies a specified scaler to the node features of a PyG Data object.
    """

    def __init__(self, scaler_type: str, keys: list[str]):
        super().__init__()
        if scaler_type not in SCALERS:
            raise ValueError(f"Unsupported scaler type: {scaler_type}")
        self.scalers = nn.ModuleDict({
            key: SCALERS[scaler_type]() for key in keys
        })
        self.input_keys = keys
        self.register_buffer("is_fitted", torch.tensor(False, dtype=torch.bool))

    @torch.autocast(device_type="cuda", enabled=False)
    @torch.no_grad()
    def update(self, data: Data) -> None:
        for key in self.input_keys:
            if hasattr(data, key):
                x = getattr(data, key)
                if isinstance(x, torch.Tensor):
                    self.scalers[key].update(x)


    def fit(self,
            dataloader: torch.utils.data.Dataloader,
            max_batches: int = -1,
            device: torch.device | str = None ) -> None:
        
        if self.is_fitted:
            return  # Already fitted, no need to update
        
        self.eval()  # Set to eval mode to disable any training-specific behavior
        self.to(device)  # Move scalers to the appropriate device

        max_batches = max_batches is max_batches if max_batches > 0 else len(dataloader)
        for i, batch in enumerate(dataloader):
            if i >= max_batches:
                break
            batch.to(device)
            self.update(batch)
            
        self.is_fitted.fill_(True)


        

    
    