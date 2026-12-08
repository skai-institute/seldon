import torch
from torch import nn
import torch.functional as F
import numpy as np
import math

from TAE.util import register_module
from TAE.energy import sampler



@register_module
class EnergyBasedModel(nn.Module):

    def __init__(self, model, sampler, class_embedding=None):

        super().__init__()

        self.model = model
        self.sampler = sampler
        self.sampler.model = model
        self.class_embedding = class_embedding


    def forward(self, x):

        return self.model(x)

    def sample_new_exmps(self, *args, **kwargs):

        return self.sampler.sample_new_exmps(*args, **kwargs)

    def generate_samples(*args, **kwargs):

        return self.sampler.generate_samples(*args, **kwargs)

    def sample_partition_function(self, x_continuum, x_categorical, num_steps=60, step_size=0.005, temperature=1.0):

        small_noise = torch.randn_like(x_continuum) * math.sqrt(step_size) # Makes it so we don't collapse to a single value
        real_input = torch.cat([x_continuum + small_noise, x_categorical], dim=-1)
        if self.sampler.MARGINALIZED:
            fake_continuum = self.sample_new_exmps(steps=num_steps, step_size=step_size, device=x_continuum.device, temperature=temperature)
            batch_size, latent_dim = x_continuum.shape
            class_idx = torch.arange(self.sampler.num_classes, device=fake_continuum.device).reshape(1, -1) # 1 x Trial
            class_trials = self.model.class_embedding(class_idx).expand(batch_size, -1, -1) # B x Trial x Emb
            continuum_trials = fake_continuum[:batch_size].reshape(batch_size, 1, latent_dim).expand(-1, self.sampler.num_classes, -1) # B x Trial x Latent
            fake_input = torch.cat([continuum_trials, class_trials], dim=-1)[:batch_size]
            real_out = self(real_input)
            fake_out = self(fake_input).sum(1) # Partition Function over all classes

        else:
            fake_continuum, fake_classes = self.sample_new_exmps(steps=num_steps, step_size=step_size, device=x_continuum.device, temperature=temperature)
            fake_input = torch.cat([fake_continuum, self.class_embedding(fake_classes)], dim=-1)[:real_input.shape[0]] # make sure we align on the batch size
            inp = torch.cat([real_input, fake_input], dim=0)
            real_out, fake_out = self(inp).chunk(2, dim=0)

        return real_out, fake_out