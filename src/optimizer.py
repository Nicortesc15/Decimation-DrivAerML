import torch
import torch.nn as nn

from typing import (
    Literal, 
    Optional, 
)


OPTIMIZERS = {
    'adam'      : torch.optim.Adam,
    'sgd'       : torch.optim.SGD,
    'adamw'     : torch.optim.AdamW,
    'rmsprop'   : torch.optim.RMSprop,
    'adamax'    : torch.optim.Adamax,
    'adadelta'  : torch.optim.Adadelta,
}

OptimizerType = Literal[
    'adam', 
    'sgd',
    'adamw',
    'rmsprop',
    'adamax',
    'adadelta'
]

def get_optimizer(
        params: nn.Module,
        optimizer_name: OptimizerType,
        **kwargs: Optional[dict]
) -> torch.optim.Optimizer:

    if optimizer_name not in OPTIMIZERS:
        raise ValueError(
            f"Optimizer {optimizer_name} not supported." 
            f"Supported optimizers: {list(OPTIMIZERS.keys())}"
        )
    
    optimizer_class = OPTIMIZERS[optimizer_name]
    optimizer = optimizer_class(params, **kwargs)


    return optimizer
