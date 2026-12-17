import torch
import torch.nn as nn


import torch
import torch.nn as nn

class CompoundLoss(nn.Module):
    def __init__(self, base_loss: nn.Module, components: dict, *, normalize_weights: bool = False):
        super().__init__()
        # Ensure base_loss does not reduce automatically so we can apply masks
        self.base_loss = base_loss
        self.base_loss.reduction = 'none'
        
        # 1. Determine total channels from components to build the mask
        max_idx = max([max(spec['indices']) + 1 if isinstance(spec['indices'], list) else spec['indices'].stop 
                       for spec in components.values()])  # the slice must be explicit without None
        
        # 2. Create the weight mask
        mask = torch.zeros(max_idx)
        
        weights = {name: float(spec["weight"]) for name, spec in components.items()}
        if normalize_weights:
            total = sum(weights.values())
            if total > 0.0:
                weights = {k: v / total for k, v in weights.items()}

        for name, spec in components.items():
            idx = spec['indices']
            mask[idx] = weights[name]
        
        # Register as buffer to handle device/dtype moves automatically
        self.register_buffer("weight_mask", mask)

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor):
        # Calculate raw element-wise loss for all channels at once
        raw_loss = self.base_loss(predictions, targets)
        
        # Apply the pre-computed weight mask
        # weight_mask shape: (C,) broadcasts across (Batch, ..., C)
        weighted_loss = raw_loss * self.weight_mask
        
        # Only count elements whose channel weight is non-zero
        active = (self.weight_mask != 0).to(dtype=raw_loss.dtype)
        denom = active.sum() * (raw_loss.numel() / raw_loss.shape[-1])

        if denom.item() == 0:
            return weighted_loss.sum() * 0

        return weighted_loss.sum() / denom




















# class CompoundLoss(nn.Module):
#     def __init__(
#         self, 
#         base_loss: nn.Module, 
#         components: dict, 
#         *, 
#         normalize_weights: bool = False,
#     ):
#         super().__init__()
#         self.base_loss = base_loss
        
#         self.indices = {}
#         weights = {name: float(spec["weight"]) for name, spec in components.items()}
        
#         if normalize_weights:
#             total = sum(weights.values())
#             if total > 0.0:
#                 weights = {k: v / total for k, v in weights.items()}

#         for name, spec in components.items():
#             weight = torch.tensor(float(weights[name]), dtype=torch.float32)
#             # Store weight as a non-trainable buffer
#             self.register_buffer(f"{name}_weight", weight)
#             self.indices[name] = spec['indices']
    

#     def forward(self, predictions: torch.Tensor, targets: torch.Tensor):
#         total = torch.zeros((), device=predictions.device, dtype=predictions.dtype)
        

#         for name, idx in self.indices.items():
#                 # `idx` is expected to be a `slice` (keeps channel dims)
#             pred_c = predictions[..., idx]
#             targ_c = targets[..., idx]
            
#             # Match device + dtype (important under AMP/autocast)
#             weight = getattr(self, f"{name}_weight").to(device=predictions.device, dtype=predictions.dtype)
            
#             # Calculate loss and ensure it is reduced to a scalar
#             loss_c = self.base_loss(pred_c, targ_c)
            
#             # Safety check: if base_loss has reduction='none'
#             if loss_c.dim() > 0:
#                 loss_c = loss_c.mean()
                
#             weighted_loss = loss_c * weight
#             total = total + weighted_loss
            

#         return total