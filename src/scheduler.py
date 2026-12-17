import torch.optim as optim

from typing import (
    Literal, 
    Optional,
)


SCHEDULERS = {
    'none'       : optim.lr_scheduler.LambdaLR,
    'constant'   : optim.lr_scheduler.ConstantLR,
    'plateau'    : optim.lr_scheduler.ReduceLROnPlateau,
    'step'       : optim.lr_scheduler.StepLR,
    'multistep'  : optim.lr_scheduler.MultiStepLR,
    'exponential': optim.lr_scheduler.ExponentialLR,
    'cosine'     : optim.lr_scheduler.CosineAnnealingLR,
    'linear'     : optim.lr_scheduler.LinearLR,
    'onecycle'   : optim.lr_scheduler.OneCycleLR,
}

SchedulerType = Literal[
    'none',
    'constant',
    'plateau',
    'step',
    'multistep',
    'exponential',
    'cosine',
    'linear',
    'onecycle'
]

def get_scheduler(
        optimizer: optim.Optimizer,
        scheduler_name: SchedulerType,
        **kwargs: Optional[dict]
) -> optim.lr_scheduler._LRScheduler:
    
    if scheduler_name not in SCHEDULERS:
        raise ValueError(
            f"Scheduler {scheduler_name} not supported." 
            f"Supported schedulers: {list(SCHEDULERS.keys())}"
        )
    
    if scheduler_name == "none":
        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0)

    scheduler_class = SCHEDULERS[scheduler_name]
    scheduler = scheduler_class(optimizer, **kwargs)

    return scheduler