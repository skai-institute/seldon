import torch
import numpy as np
import math
import random
import torch.nn.functional as F
from torch import nn
from TAE.util import register_module
import sys
from torch.distributions.normal import Normal

@register_module
class NormalPrior(nn.Module):

    def __init__(self, mu, sigma):

        super().__init__()
        if not isinstance(mu, torch.Tensor):
            mu = torch.tensor(mu, requires_grad=False)
        if not isinstance(sigma, torch.Tensor):
            sigma = torch.tensor(sigma, requires_grad=False)
        self.register_buffer("mu", mu)
        self.register_buffer("sigma", sigma)
        self.dist = Normal(loc=self.mu, scale=self.sigma)

    def forward(self, x):

        return self.dist.log_prob(x)