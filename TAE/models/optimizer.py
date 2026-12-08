import typing

#import torch_optimizer as torch_optim
from torch import optim
from TAE.models.scheduler import SquareRootWarmupScheduler
from TAE.util import register_module

@register_module
class NAdam:
    def __init__(
        self,
        LR,
        weight_decay=0,
        scheduler=None,
        betas=(0.9, 0.999),
        **kwargs,
    ):
        self.lr = LR
        self.weight_decay = weight_decay
        self.scheduler = scheduler
        self.kwargs = kwargs
        self.betas = tuple(betas)

    def __call__(self, model):

        optims = optim.NAdam(
            model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
            betas=self.betas,
            **self.kwargs
        )

        if self.scheduler is not None:
            scheduler = self.scheduler(optims)
            return [optims], [{"scheduler": scheduler, "interval": "step"}]
        
        return optims

@register_module
class Adam:
    def __init__(
        self,
        LR,
        weight_decay=0,
        scheduler=None,
        betas=(0.9, 0.999),
        **kwargs,
    ):
        self.lr = LR
        self.weight_decay = weight_decay
        self.scheduler = scheduler
        self.kwargs = kwargs
        self.betas = tuple(betas)

    def __call__(self, model):

        optims = optim.Adam(
            model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
            betas=self.betas,
            **self.kwargs
        )

        if self.scheduler is not None:
            scheduler = self.scheduler(optims)
            return [optims], [{"scheduler": scheduler, "interval": "step"}]
        
        return optims

        #scheduler = optim.lr_scheduler.ReduceLROnPlateau(optims, cooldown=5, factor=0.5)
        #return [optims], [{"scheduler": scheduler, "interval": "epoch", "monitor": "train_loss"}]
        # if self.scheduler_gamma is not None:
        #     scheduler = optim.lr_scheduler.ExponentialLR(
        #         optims[0], gamma=self.scheduler_gamma
        #     )
        #     scheds.append(scheduler)
        #     return optims, scheds
        # else:
        #     return optims


@register_module
class LinearWarmupOptimizer:

    def __init__(self, optimizer, optimizer_kwargs, num_warmup_steps, scheduler=None):

        self.optimizer_class = getattr(optim, optimizer)
        self.optimizer_kwargs = optimizer_kwargs
        self.num_warmup_steps = num_warmup_steps
        self.scheduler = scheduler

    def __call__(self, model):

        optimizer = self.optimizer_class(model.parameters(), **self.optimizer_kwargs)
        warmup_scheduler = optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(step / self.num_warmup_steps, 1))
        if self.scheduler is not None:
            scheduler = optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, self.scheduler(optimizer)],
                milestones=[self.num_warmup_steps],
            )
        else:
            scheduler = warmup_scheduler
        


        return [optimizer], [{"scheduler": scheduler, "interval": "step"}]