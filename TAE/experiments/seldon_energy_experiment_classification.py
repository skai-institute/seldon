import torch
from torch import nn
import lightning.pytorch as pl
from TAE.experiments.experiment import Experiment
from TAE.experiments.seldon_energy_experiment import SELDONEnergyExperiment, EnergyModel
from TAE.models.loss import *
import typing
import torch.nn.functional as F
from TAE.models.factory import get_module

from TAE.models.metrics_results import MetricsEvaluator, Metrics
from TAE.visualizations.reconstruction import plot_reconstruction_from_batch
from TAE.visualizations.latent_space import plot_latents
import numpy as np
import matplotlib.pyplot as plt
from TAE.datasets.lightcurve_dataset import enhanced_collate_fn
from TAE.visualizations.percentile_forecasting import percentile_forecast
from TAE.energy import sampler
from TAE.models.ModelNN import *
from TAE.models.metrics_results import MetricsEvaluator, Metrics
from TAE.visualizations.reconstruction import plot_reconstruction_from_batch
from TAE.visualizations.latent_space import plot_latents
import numpy as np
import matplotlib.pyplot as plt
from TAE.datasets.lightcurve_dataset import enhanced_collate_fn
from TAE.visualizations.percentile_forecasting import percentile_forecast
from TAE.energy import sampler
from TAE.datasets.utils import BAND_IDX_MAP

try:
    from TAE.i2sb.bridge import DYNAMIC_VARIANCE_DECAY_RATE
    from TAE.i2sb.dataset import GroupedI2SBCache
    from TAE.i2sb.model import ARCHITECTURES, NaiveI2SBMLP
    from TAE.i2sb.train_utils import (
        FLOOR_DIAGNOSTIC_KEYS,
        load_checkpoint,
        save_checkpoint,
        train_step,
        validate,
        compute_training_loss
    )
except ImportError: # Currently, this bit of code is not public so we can't import it in the public repo
    pass
from TAE.models.loss import sigreg_loss

import sys


        
@register_module
class SELDONEnergyClassifierExperiment(SELDONEnergyExperiment):
    """
    LightningModule wrapper for training VAE-based SN models.
    Computes reconstruction loss, KL, smoothness. Logs visuals and metrics.
    """

    def __init__(self, 
                 model: pl.LightningModule = None,
                 params: typing.Dict[str, typing.Any] = None,
                 data=None,
                 metrics=None,
                 kl_weight: float = 0.001,
                 loss = "FlexibleGaussianLoss",
                 group_latent_by_class: bool = False,
                 weight_bands=True,
                 weight_classes=True,
                 inverse_transform=True,
                 scale_delta_by=None,
                 tune_parameters=True,
                 energy_weight=1.0,
                 inverse_scale_reconstruction=True,
                 direct_partition=False,
                 blocked_gibbs_plus_langevin=False,
                 energy_on=True,
                 energy_resnet=False,
                 true_redshift_rate=0.0,
                 fit_redshift=False,
                 temperature=1.0,
                 energy_norm=0.1,
                 successive_z_loss = False,
                 step_size=1,
                 *args, **kwargs):

        super().__init__(
            model, 
            params, 
            data, 
            metrics, 
            kl_weight, 
            loss, 
            group_latent_by_class, 
            weight_bands, 
            weight_classes,
            inverse_transform,
            scale_delta_by,
            tune_parameters,
            energy_weight,
            inverse_scale_reconstruction,
            true_redshift_rate=true_redshift_rate,
            fit_redshift=fit_redshift,
            successive_z_loss = successive_z_loss
        )
        self.step_size = step_size
        self.num_classes = len(self.data.class_map)
        self.class_map = self.data.class_map
        energy_dim = self.num_classes
        self.direct_partition = direct_partition
        self.blocked_gibbs_plus_langevin = blocked_gibbs_plus_langevin
        if not energy_resnet:
            self.energy_model = EnergyModel(self.model.latent_dim+energy_dim, 4*(self.model.latent_dim+energy_dim))
        else:
            self.energy_model = ResidualNetwork(
                self.model.latent_dim+energy_dim,
                n_output=1,
                n_layers=2,
                n_hidden=4*(self.model.latent_dim+energy_dim),
                activation="GELU",
                dropout=0.0,
                norm=True,
                bias=True,
                n_heads=1,
                norm_first=True,
        )
        self.energy_on = energy_on
        if self.blocked_gibbs_plus_langevin:
            self.sampler = sampler.BlockedGibbsSampler(self.energy_model, latent_dim=self.model.latent_dim, num_classes=self.num_classes, sample_size=self.data.batch_size)
        else:
            self.sampler = sampler.Sampler(self.energy_model, latent_dim=self.model.latent_dim, condition_dim=energy_dim, sample_size=self.data.batch_size)
        self.model.energy_model = self.energy_model
        
    
    def energy_loss(self, out, batch):

        if not self.energy_on:
            return torch.zeros((out['z_mean'].shape[0],1), device=out['z_mean'].device)

        real_z = out['z_mean'].clone() # (B, latent_dim)
        b = real_z.shape[0]
        class_names = batch['class_name']
        class_idx = torch.tensor([self.class_map[name] for name in class_names], dtype=torch.long)
        class_onehots = F.one_hot(class_idx, num_classes=self.num_classes).to(real_z.device) # (B, N_classes)
        #real_z = torch.cat([real_z, basis_parameters], dim=1)

        if self.blocked_gibbs_plus_langevin: # Compute the joint partition function by using Langevin sampling on z for each class.
            small_noise = torch.randn_like(real_z) * 0.005
            real_classes = class_onehots
            real_z.add_(small_noise).clamp_(min=-10.0, max=10.0)
            fake_z, fake_classes = self.sampler.sample_new_exmps(steps=60, step_size=self.step_size, device=real_z.device)

            real_input = torch.cat([real_z, real_classes], dim=-1)
            fake_input = torch.cat([fake_z, fake_classes], dim=-1)[:real_input.shape[0]] # make sure we align on the batch size
            inp = torch.cat([real_input, fake_input], dim=0)
            real_out, fake_out = self.energy_model(inp).chunk(2, dim=0)


        elif self.direct_partition:
            class_matrix = torch.eye(self.num_classes, device=self.device)[None, :, :] # batch_size x all_class_dim x true_class_dim
            fake_out = self.energy_model(torch.cat([real_z[:, None, :].expand(-1, self.num_classes, -1), class_matrix.expand(real_z.shape[0], -1, -1)], dim=-1)).sum(dim=-2)/self.num_classes
            real_out = self.energy_model(torch.cat([real_z, class_onehots], dim=-1))/self.num_classes
        else:
            small_noise = torch.randn_like(real_z) * 0.005
            real_z.add_(small_noise).clamp_(min=-10.0, max=10.0)
            fake_z = self.sampler.sample_new_exmps(steps=60, step_size=10, device=real_z.device, condition=class_onehots)

            real_z = torch.cat([real_z, class_onehots], dim=-1)
            fake_z = torch.cat([fake_z, class_onehots], dim=-1)
            inp_latent = torch.cat([real_z, fake_z], dim=0)
            real_out, fake_out = self.energy_model(inp_latent).chunk(2, dim=0)

        # Calculate losses
        reg_loss = 0.1 * (real_out ** 2 + fake_out ** 2)#.mean()
        cdiv_loss = fake_out - real_out#.mean()
        energy_loss = reg_loss + cdiv_loss

        return energy_loss

@register_module
class SELDONEnergyClassifierExperiment2(SELDONEnergyExperiment): # Uses the larger memory state rather than smaller latent
    """
    LightningModule wrapper for training VAE-based SN models.
    Computes reconstruction loss, KL, smoothness. Logs visuals and metrics.
    """

    def __init__(self, 
                 model: pl.LightningModule = None,
                 params: typing.Dict[str, typing.Any] = None,
                 data=None,
                 metrics=None,
                 kl_weight: float = 0.001,
                 loss = "FlexibleGaussianLoss",
                 group_latent_by_class: bool = False,
                 weight_bands=True,
                 weight_classes=True,
                 inverse_transform=True,
                 scale_delta_by=None,
                 tune_parameters=True,
                 energy_weight=1.0,
                 inverse_scale_reconstruction=True,
                 direct_partition=False,
                 blocked_gibbs_plus_langevin=False,
                 energy_on=True,
                 energy_resnet=False,
                 true_redshift_rate=0.0,
                 fit_redshift=False,
                 energy_norm=0.1,
                 temperature=1.0,
                 successive_z_loss=False,
                 step_size=1,
                 *args, **kwargs):

        super().__init__(
            model, 
            params, 
            data, 
            metrics, 
            kl_weight, 
            loss, 
            group_latent_by_class, 
            weight_bands, 
            weight_classes,
            inverse_transform,
            scale_delta_by,
            tune_parameters,
            energy_weight,
            inverse_scale_reconstruction,
            true_redshift_rate=true_redshift_rate,
            fit_redshift=fit_redshift,
            successive_z_loss = successive_z_loss
        )
        self.num_classes = len(self.data.class_map) - (1 if "Unknown" in self.data.class_map else 0)
        self.class_map = self.data.class_map
        self.energy_norm = energy_norm
        self.temperature = temperature
        self.step_size = step_size


        energy_dim = self.num_classes
        self.model.num_classes = self.num_classes
        import sys
        print("Initialized SELDON with", self.num_classes, "classes and hidden dim of", self.model.encoder.hidden_dim, file=sys.stderr)
        self.direct_partition = direct_partition
        self.blocked_gibbs_plus_langevin = blocked_gibbs_plus_langevin
        self.num_steps = 2*int(self.model.encoder.hidden_dim+energy_dim)
        if not energy_resnet:
            self.energy_model = EnergyModel(self.model.encoder.hidden_dim+energy_dim, 4*(self.model.encoder.hidden_dim+energy_dim))
        else:
            self.energy_model = ResidualNetwork(
                self.model.encoder.hidden_dim+energy_dim,
                n_output=1,
                n_layers=2,
                n_hidden=4*(self.model.encoder.hidden_dim+energy_dim),
                activation="GELU",
                dropout=0.0,
                norm=True,
                bias=True,
                n_heads=1,
                norm_first=True,
        )
        self.energy_on = energy_on
        if self.blocked_gibbs_plus_langevin:
            self.sampler = sampler.BlockedGibbsSampler(self.energy_model, latent_dim=self.model.encoder.hidden_dim, num_classes=self.num_classes, sample_size=self.data.batch_size)
        else:
            self.sampler = sampler.Sampler(self.energy_model, latent_dim=self.model.encoder.hidden_dim, condition_dim=energy_dim, sample_size=self.data.batch_size)
        self.model.energy_model = self.energy_model
        
    
    def forward(self, batch):
        """
        Forward pass: reconstruct flux values over full time grid.
        """

        class_names = batch['class_name']
        class_idx = torch.tensor([self.class_map[name] for name in class_names], dtype=torch.long)
        unknown_class_mask = self.get_unknown_class_mask(class_names)
        class_idx[unknown_class_mask] = 0 # Default value! Make sure to swap this during inference and training!
        #assert self.class_map['Unknown'] == self.num_classes, f"{class_idx}, {self.class_map}" 

        class_onehots = F.one_hot(class_idx, num_classes=self.num_classes).to(batch["x_input"].device)
       
        return self.model(
            x=batch["x_input"],
            t=batch["time_full"],
            band_idx_part=batch["band_idx"],
            band_idx_full=batch["band_idx_full"],
            mask=batch["pad_mask_part"],
            class_onehot=class_onehots,
            class_mask=unknown_class_mask, # Make this configurable, breaks non-classifier seldon
            return_sequence=self.successive_z_loss
        )

    def energy_loss(self, out, batch):

        if not self.energy_on:
            return torch.zeros((out['memory'].shape[0],1), device=out['memory'].device)

        real_z = out['memory'].clone() # (B, latent_dim)
        b = real_z.shape[0]
        class_names = batch['class_name']
        class_idx = torch.tensor([self.class_map[name] for name in class_names], dtype=torch.long)
        unknown_class_mask = self.get_unknown_class_mask(class_names)
        class_idx[unknown_class_mask] = 0 # Default value! Make sure to swap this during inference and training!
        class_onehots = F.one_hot(class_idx, num_classes=self.num_classes).to(real_z.device) # (B, N_classes)
        #real_z = torch.cat([real_z, basis_parameters], dim=1)
        step_size = 1

        if self.blocked_gibbs_plus_langevin: # Compute the joint partition function by using Langevin sampling on z for each class.
            small_noise = torch.randn_like(real_z) * np.sqrt(step_size)
            real_classes = class_onehots
            real_z.add_(small_noise)
            fake_z, fake_classes = self.sampler.sample_new_exmps(steps=self.num_steps, step_size=self.step_size, device=real_z.device, temperature=self.temperature)

            real_input = torch.cat([real_z, real_classes], dim=-1)
            fake_input = torch.cat([fake_z, fake_classes], dim=-1)[:real_input.shape[0]] # make sure we align on the batch size
            inp = torch.cat([real_input, fake_input], dim=0)
            real_out, fake_out = self.energy_model(inp).chunk(2, dim=0)


        elif self.direct_partition:
            class_matrix = torch.eye(self.num_classes, device=self.device)[None, :, :] # batch_size x all_class_dim x true_class_dim
            fake_out = self.energy_model(torch.cat([real_z[:, None, :].expand(-1, self.num_classes, -1), class_matrix.expand(real_z.shape[0], -1, -1)], dim=-1)).sum(dim=-2)/self.num_classes
            real_out = self.energy_model(torch.cat([real_z, class_onehots], dim=-1))/self.num_classes
        else:
            small_noise = torch.randn_like(real_z) * 0.005
            real_z.add_(small_noise).clamp_(min=-10.0, max=10.0)
            fake_z = self.sampler.sample_new_exmps(steps=60, step_size=self.step_size, device=real_z.device, condition=class_onehots)

            real_z = torch.cat([real_z, class_onehots], dim=-1)
            fake_z = torch.cat([fake_z, class_onehots], dim=-1)
            inp_latent = torch.cat([real_z, fake_z], dim=0)
            real_out, fake_out = self.energy_model(inp_latent).chunk(2, dim=0)

        # Calculate losses
        reg_loss = self.energy_norm * (real_out ** 2 + fake_out ** 2)#.mean()
        cdiv_loss = fake_out - real_out#.mean()
        energy_loss = reg_loss + cdiv_loss
        energy_loss = energy_loss * (~unknown_class_mask)

        return energy_loss


@register_module
class SELDONEnergyClassifierExperiment3(Experiment):
    """
    LightningModule wrapper for training VAE-based SN models.
    Computes reconstruction loss, KL, smoothness. Logs visuals and metrics.
    This one is more self-contained to fix the issues with energy models
    """

    def __init__(self, 
                 model: pl.LightningModule = None,
                 params: typing.Dict[str, typing.Any] = None,
                 data=None,
                 metrics=None,
                 kl_weight: float = 0.001,
                 loss = "FlexibleGaussianLoss",
                 group_latent_by_class: bool = False,
                 weight_bands=True,
                 weight_classes=True,
                 inverse_transform=True,
                 scale_delta_by=None,
                 tune_parameters=True,
                 energy_weight=1.0,
                 inverse_scale_reconstruction=True,
                 direct_partition=False,
                 blocked_gibbs_plus_langevin=False,
                 energy_on=True,
                 energy_resnet=False,
                 true_redshift_rate=0.0,
                 fit_redshift=False,
                 energy_norm=0.1,
                 temperature=1.0,
                 successive_z_loss=False,
                 step_size=1,
                 norm_loss=False,
                 LeJEPA=False,
                 weight_by_batch=False,
                 num_steps=None,
                 *args, **kwargs):

        super().__init__(model, params, data, metrics)
        self.configure_loss(loss)
        self.kl_weight = kl_weight
        self.fit_redshift = fit_redshift
        self.weight_bands = weight_bands
        self.weight_classes = weight_classes
        self.inverse_transform = inverse_transform
        self.scale_delta_by = scale_delta_by
        self.energy_weight = energy_weight
        self.inverse_scale_reconstruction = inverse_scale_reconstruction
        self.true_redshift_rate = true_redshift_rate
        self.LeJEPA = LeJEPA
        self.use_i2sb = model.use_i2sb
        self.weight_by_batch = weight_by_batch
        self.best_val = 1e32

        assert scale_delta_by is None or isinstance(scale_delta_by, str), f"scale_delta_by must be str or None but got {scale_delta_by}"
        self.num_classes = self.model.num_classes
        self.class_map = self.data.class_map
        self.energy_norm = energy_norm
        self.temperature = temperature
        self.step_size = step_size
        self.norm_loss = norm_loss

        import sys
        print("Initialized SELDON with", self.num_classes, "classes and hidden dim of", self.model.encoder.hidden_dim, file=sys.stderr)

        if num_steps is None:
            self.num_steps = 2*int(self.model.encoder.hidden_dim+self.model.num_classes)
        else:
            self.num_steps = num_steps


    def configure_loss(self, loss_):

        self.bce_loss = nn.BCELoss(reduction='none')

        if isinstance(loss_, str):
            if loss_ == "Huber":
                self.recon_loss = FlexibleHuberLoss()
            elif loss_ == "FlexibleGaussianLoss":
                self.recon_loss = FlexibleGaussianLoss()
            else:
                raise ValueError(f"argument `loss` must be one of ('Huber') but got '{loss_}'")
        else:
            self.recon_loss = loss_

    def configure_optimizers(self):
        """optimizers. By default it is Adam. The options include RAdam, Ranger, and Adam_WU."""
        # self.params["optimizer"]["config"]["model"] = self.model
        optimizer_class = get_module(
            self.params["optimizer"]["name"],
            self.params["optimizer"]["config"],
        )
        optimizer = optimizer_class(self.model)
        return optimizer

    def forward(self, batch):
        """
        Forward pass: reconstruct flux values over full time grid.
        """

        class_names = batch['class_name']
        class_idx = torch.tensor([self.class_map[name] for name in class_names], dtype=torch.long).to(batch['x_input'].device)
        #assert self.class_map['Unknown'] == self.num_classes, f"{class_idx}, {self.class_map}" 
        '''
        assert torch.all(torch.isfinite(batch["x_input"])), f"Pred x_input Failed: {batch['x_input'].max()}"
        assert torch.all(torch.isfinite(batch["time_full"])), f"Pred time_full Failed: {batch['time_full'].max()}"
        '''
       
        return self.model(
            x=batch["x_input"],
            t=batch["time_full"],
            band_idx_part=batch["band_idx"],
            band_idx_full=batch["band_idx_full"],
            mask=batch["pad_mask_part"],
            class_idx=class_idx,
        )

    # Should think about losses returning a dict with loss, chi2, masks, components

    def sigreg_term(self, x, weights=None, num_slices=256):

        with torch.no_grad():
            A = torch.randn((x.shape[1], num_slices), device=x.device, dtype=x.dtype)
            A /= A.norm(p=2, dim=0)
            t = torch.linspace(-5, 5, 17, device=x.device)
            exp_f = torch.exp(-0.5*t*t)
        x_t = (x @ A).unsqueeze(2) * t # B x M x T
        if weights is not None:
            sin_x_t = torch.sin(x_t) * weights[:, None, None]
            cos_x_t = torch.cos(x_t) * weights[:, None, None]
        else:
            sin_x_t = torch.sin(x_t)
            cos_x_t = torch.cos(x_t)
        err = err = (sin_x_t.mean(0).square() + (cos_x_t.mean(0) - exp_f).square()).mul(exp_f)
        N = x.size(0)
        T = torch.trapz(err, t, dim=1)*N
        return T

    @torch.compile
    def lejepa_loss(self, out, batch):

        #import sys
        #print(batch.keys(), file=sys.stderr)
        num_views = len([key for key in batch if 'x_input_v' in key])
        x_input = torch.cat([batch[f"x_input_v{i}"] for i in range(num_views)])
        band_idx_part = torch.cat([batch[f"band_idx_v{i}"] for i in range(num_views)])
        mask = torch.cat([batch[f"pad_mask_part_v{i}"] for i in range(num_views)])
        memory, encoded_sequence = self.model.encoder(x_input, band_idx_part, mask=mask)
        #z_mean, z_sigma = self.model.distribution_model(memory)
        #z_sample = self.model.approximate_posterior.sample(z_mean, z_sigma)
        z_sample = memory #z_sample[:, 1:] # Different global offsets might get confused
        z = z_sample# if self.model.training and self.model.variational else z_mean[:, 1:]
        z_views = torch.stack(z.chunk(num_views, dim=0))

        z_centroid = z_views.mean(0, keepdim=True)
        loss_jepa = (z_views - z_centroid)**2 # batch is dim=1, (N_views x batch x z_dim-1)
        loss_sigreg = torch.stack([self.sigreg_term(z_, weights=self.get_class_weights(batch)) for z_ in z_views]) # Batch is dim=1

        loss_jepa = loss_jepa * self.get_class_weights(batch)[None, :, None]

        return loss_sigreg.mean()*0.05 + loss_jepa.mean()*(1-0.05)


    def i2sb_loss(self, out, batch):

        if not self.use_i2sb:
            return 0.0

        batch_size = batch['x_input'].shape[0]
        

        num_views = len([key for key in batch if 'x_input_v' in key])
        x_input = torch.cat([batch[f"x_input_v{i}"] for i in range(num_views)])
        band_idx_part = torch.cat([batch[f"band_idx_v{i}"] for i in range(num_views)])
        mask = torch.cat([batch[f"pad_mask_part_v{i}"] for i in range(num_views)])
        memory_local, encoded_sequence = self.model.encoder(x_input, band_idx_part, mask=mask)
        memory_views = torch.stack(memory_local.chunk(num_views, dim=0))
        last_times = torch.stack(x_input[:, :, 0].max(dim=1).values.chunk(num_views, dim=0))

        num_global_views = len([key for key in batch if 'x_input_g' in key])
        x_input_global = torch.cat([batch[f"x_input_g{i}"] for i in range(num_global_views)])
        band_idx_part = torch.cat([batch[f"band_idx_g{i}"] for i in range(num_global_views)])
        mask = torch.cat([batch[f"pad_mask_part_g{i}"] for i in range(num_global_views)])
        memory_global, encoded_sequence = self.model.encoder(x_input_global, band_idx_part, mask=mask)
        global_views = torch.stack(memory_global.chunk(num_global_views, dim=0)).expand(*memory_views.shape)
        #global_views = memory_global
        global_last_times = torch.stack(x_input_global[:, :, 0].max(dim=1).values.chunk(num_global_views, dim=0)).expand(*last_times.shape)
        group_index = torch.arange(batch_size, device=global_views.device)[None, :].expand(num_views, -1)
        

        i2sb_batch = {
            "x0": global_views.flatten(0, 1),
            "x1": memory_views.flatten(0, 1),
            "group_ids": group_index.flatten(0, 1),
            "time_ratio": (last_times / global_last_times.clamp_min(1e-12)).clamp(0.0, 1.0).flatten(0, 1),
            }
        #print("time_ratio.shape:", i2sb_batch['time_ratio'].shape, file=sys.stderr)

        i2sb_loss_terms = compute_training_loss(self.model.i2sb_model, i2sb_batch, self.model.i2sb_model.args, device=global_views.device)

        return i2sb_loss_terms['loss']

    def energy_loss(self, out, batch):

        real_z = out['memory'].clone() if self.model.from_memory else out['z_sample'].clone()# (B, latent_dim)
        b = real_z.shape[0]
        class_names = batch['class_name']
        if 'class_idx' in out:
            class_idx = out['class_idx']
            class_emb = out['class_emb']
        else:
            class_idx = torch.tensor([self.class_map[name] for name in class_names], dtype=torch.long).to(real_z.device)
            class_emb = self.model.class_embedding(class_idx).to(real_z.device) # (B, N_classes)

        small_noise = torch.randn_like(real_z) * np.sqrt(self.step_size) # Makes it so we don't collapse to a single value
        real_classes = class_emb
        real_z.add_(small_noise)
        if self.model.energy_model.sampler.MARGINALIZED:
            fake_z = self.model.energy_model.sample_new_exmps(steps=self.num_steps, step_size=self.step_size, device=real_z.device, temperature=self.temperature)
        else:
            fake_z, fake_classes = self.model.energy_model.sample_new_exmps(steps=self.num_steps, step_size=self.step_size, device=real_z.device, temperature=self.temperature)

        real_input = torch.cat([real_z, real_classes], dim=-1)
        if self.model.energy_model.sampler.MARGINALIZED:
            batch_size, latent_dim = fake_z.shape
            class_idx = torch.arange(self.model.energy_model.sampler.num_classes, device=fake_z.device).reshape(1, -1) # 1 x Trial
            class_trials = self.model.class_embedding(class_idx).expand(batch_size, -1, -1).to(fake_z.device) # B x Trial x Emb
            continuum_trials = fake_z.reshape(batch_size, 1, latent_dim).expand(-1, self.model.energy_model.sampler.num_classes, -1) # B x Trial x Latent
            fake_input = torch.cat([continuum_trials, class_trials], dim=-1)[:real_input.shape[0]]
            real_out = self.model.energy_model(real_input)
            fake_out = self.model.energy_model(fake_input).sum(1) # Partition Function over all classes

        else:
            fake_input = torch.cat([fake_z, self.model.class_embedding(fake_classes)], dim=-1)[:real_input.shape[0]] # make sure we align on the batch size
            inp = torch.cat([real_input, fake_input], dim=0)
            real_out, fake_out = self.model.energy_model(inp).chunk(2, dim=0)

        # Calculate losses
        reg_loss = self.energy_norm * (real_out ** 2 + fake_out ** 2)#.mean()
        cdiv_loss = fake_out - real_out#.mean()
        energy_loss = reg_loss + cdiv_loss
        
        class_idx = torch.tensor([self.class_map[name] for name in class_names], dtype=torch.long).to(real_z.device)
        target = F.one_hot(class_idx, num_classes=self.num_classes).to(torch.float32)
        bce_loss = self.bce_loss(self.model.predict_class(real_z, probs=True), target).reshape(-1, self.num_classes).mean(-1).reshape(*energy_loss.shape)
        energy_loss = energy_loss + bce_loss

        if 'class_mask' in out:
            return energy_loss * self.get_class_weights(batch) * out['class_mask'][:, None]

        return energy_loss * self.get_class_weights(batch)[:, None]


    def redshift_loss(self, out, batch):
        # TODO: Optional Redshift Error
        if self.fit_redshift:
            valid_mask = (batch['redshift'] > 0.0) & (batch['redshift'] < 10)
            redshift_true = batch['redshift'][valid_mask]
            redshift_pred = out['parameters']['redshift'][valid_mask]
            class_weight = self.get_class_weights(batch)[valid_mask]
            if 'redshift_error' in batch:
                redshift_var = torch.square(batch['redshift_error'][valid_mask]) + 1e-2
            else:
                redshift_var = 1.0

            redshift_loss = ((redshift_true - redshift_pred)**2 * class_weight / redshift_var)# / (valid_mask.to(torch.float32).mean()+1)
        else:
            redshift_loss = torch.zeros_like(batch['class_weight'])

        return redshift_loss

    def reconstruction_loss(self, out, batch):

        delta_scaler = None
        if self.scale_delta_by is not None:
            delta_scaler = batch[self.scale_delta_by]

        flux_nn, target, sigma = out["reconstructed"], batch["flux_full"], batch["flux_err_full"]
        flux_err_nn = out['error'] if 'error' in out else None
        flux_pred, flux_err_pred = self.post_process_prediction(flux_nn, flux_err_nn, inverse_transform=self.inverse_transform)
        flux_target, flux_err_target = self.post_process(target, sigma, inverse_transform=self.inverse_transform)
        '''
        assert torch.all(torch.isfinite(flux_nn)), f"Pred Flux NN Failed: {batch['x_input'][~torch.all(torch.isfinite(flux_nn), dim=(1, 2))]}"

        assert torch.all(torch.isfinite(flux_err_target)), f"True Flux Err Failed: {flux_err_target.max()}"
        assert torch.all(torch.isfinite(flux_err_pred)), f"Pred Flux Err Failed: {flux_err_nn.max()}"
        '''
        if flux_err_pred is not None:
            sigma_eff = torch.sqrt(flux_err_target.clamp_max(1e18)**2 + flux_err_pred.clamp_max(1e18)**2)
        else:
            sigma_eff = flux_err_target
        '''
        assert torch.all(torch.isfinite(sigma_eff)), f"Effective Flux Err Failed: Target:{flux_err_target.max()}, Pred:{flux_err_pred.max()}"
        '''
        reconstruction_loss = self.recon_loss(flux_pred, flux_target, sigma_eff, delta_scaler) # (B, S, E)
        
        if self.weight_bands:
            reconstruction_loss *= self.get_band_weights(batch)[:, :, None]

        if self.weight_classes:
            reconstruction_loss *= self.get_class_weights(batch)[:, None, None]

        padding_mask = batch["pad_mask_full"].unsqueeze(-1)
        '''
        assert torch.all(padding_mask.sum(1) > 0), "Padding Mask Has Fully Masked Entries!"
        '''
        reconstruction_loss = (padding_mask * reconstruction_loss).sum(1) / (padding_mask.sum(1))

        return reconstruction_loss

    def kl_divergence_loss(self, out, batch):

        return out['elbo'][:, None] * self.get_class_weights(batch)[:, None]

    @torch.compiler.disable
    @torch.no_grad
    def get_band_weights(self, batch):

        if self.weight_bands:
            if self.weight_by_batch:
                band_idx = batch['band_idx_full']+1 # Offset by 1 lets us mask out the bands by setting the index to 0
                band_one_hots = F.one_hot(band_idx.squeeze(-1)) # B, T, num_bands
                freqs = torch.mean((band_one_hots * batch['pad_mask_full'].reshape(*band_one_hots.shape[:-1], 1)).to(torch.float32), dim=(0, 1)) + 1e-6
                rates = 1/freqs
                #print(rates.shape, band_idx.shape, file=sys.stderr)
                weights = torch.gather(rates, 0, band_idx.flatten()).reshape(band_idx.shape[:2])
                return weights/weights.sum()*weights.numel()

            return batch['band_weight']
        else:
            return torch.ones_like(batch['band_weight'])

    @torch.compiler.disable
    @torch.no_grad
    def get_class_weights(self, batch):

        if self.weight_classes:
            if self.weight_by_batch:
                class_names = batch['class_name']
                # Use a +1 offset in case there are unknown classes
                class_idx = torch.tensor([self.class_map[name]+1 for name in class_names], dtype=torch.long).to(batch['x_input'].device)
                class_onehots = F.one_hot(class_idx, num_classes=self.num_classes+1).to(torch.float32) # B x num_classes+1
                freqs = class_onehots.mean(0) + 1e-6 # num_classes
                rates = 1.0/freqs
                weights = torch.gather((rates), 0, class_idx)
                return weights/weights.sum()*weights.numel()

            return batch['class_weight']
        else:
            return torch.ones_like(batch['class_weight'])


    def rescale_prediction(self, flux_nn, flux_err_nn=None):

        if not self.inverse_scale_reconstruction:
            scale = self.data.dataset.flux_normalizer.max_value
            flux_pre = (flux_nn + 0.5) / scale - 0.5 # we want predicted scaled flux f is flux_norm(semilog(F))
            if flux_err_nn is not None:
                flux_err_pre = flux_err_nn / scale
            else:
                flux_err_pre = None
        else:
            flux_pre = flux_nn
            flux_err_pre = flux_err_nn

        return flux_pre, flux_err_pre


    def post_process(self, flux_pre, flux_err_pre=None, inverse_transform=True):

        if inverse_transform:
            inverted = self.data.dataset.inverse_transform(flux_pre, flux_err_pre)
            if flux_err_pre is None:
                flux = inverted
                flux_err = None
            else:
                flux, flux_err = inverted
        else:
            flux, flux_err = flux_pre, flux_err_pre
        
        return flux, flux_err


    def post_process_prediction(self, flux_nn, flux_err_nn=None, inverse_transform=True):

        flux_pre, flux_err_pre = self.rescale_prediction(flux_nn, flux_err_nn)
        flux, flux_err = self.post_process(flux_pre, flux_err_pre, inverse_transform=inverse_transform)
        
        return flux, flux_err

    
    def loss_function(self, out, batch):
        """
        Compute total loss = in-sample MSE + (out-of-sample MSE) + KL divergence + smoothness penalty.
        """
        
        
        # Energy Based Loss Component
        reconstruction_loss = self.reconstruction_loss(out, batch)
        #loss_gate = F.relu(1-reconstruction_loss.mean().detach())
        energy_loss = self.energy_loss(out, batch)# * loss_gate
        
        kl_loss = self.kl_divergence_loss(out, batch) #* loss_gate
        redshift_loss = self.redshift_loss(out, batch) 
        if self.LeJEPA:
            lejepa_loss = self.lejepa_loss(out, batch)# * loss_gate
        else:
            lejepa_loss = 0.0
        i2sb_loss = self.i2sb_loss(out, batch)
        '''
        if torch.any(~torch.isfinite(energy_loss)):
            print("Energy Loss:", energy_loss.max(), file=sys.stderr)
            print("x_input:", batch['x_input'].max(dim=0).values.max(dim=0), file=sys.stderr)
        if torch.any(~torch.isfinite(reconstruction_loss)):
            print("Recon Loss:", reconstruction_loss.max(), file=sys.stderr)
            print("x_input:", batch['x_input'].max(dim=0).values.max(dim=0), file=sys.stderr)
        if torch.any(~torch.isfinite(kl_loss)):
            print("kl_loss:", kl_loss.max(), file=sys.stderr)
            print("x_input:", batch['x_input'].max(dim=0).values.max(dim=0), file=sys.stderr)
        if torch.any(~torch.isfinite(redshift_loss)):
            print("redshift_loss:", redshift_loss.max(), file=sys.stderr)
            print("x_input:", batch['x_input'].max(dim=0).values.max(dim=0), file=sys.stderr)
        '''
        if self.norm_loss and self.training:
            total_loss = (
            reconstruction_loss.mean()/reconstruction_loss.detach().mean() + kl_loss.mean()/(kl_loss.detach().mean()) + energy_loss.mean() / (energy_loss.detach().mean()) + redshift_loss.mean()/redshift_loss.detach().mean() + lejepa_loss/lejepa_loss.detach()
        )
        else:
            total_loss = (
                reconstruction_loss.mean() + self.kl_weight * kl_loss.mean() + energy_loss.mean() * self.energy_weight + redshift_loss.mean() + lejepa_loss + i2sb_loss
            )
        '''
        if torch.any(~torch.isfinite(total_loss)):
            print("total_loss:", total_loss.max(), file=sys.stderr)
            print("x_input:", batch['x_input'][~torch.isfinite(total_loss)])
        '''

        return {"loss": total_loss, 'squared_error': reconstruction_loss.detach(),
                'kl_divergence': kl_loss.mean().detach(), "reconstruction_loss":reconstruction_loss.mean().detach(), 
                'energy_loss':energy_loss.mean().detach(), 'redshift_loss':redshift_loss.mean().detach(), 
                'lejepa_loss':lejepa_loss.detach() if self.LeJEPA else lejepa_loss, 'i2sb_loss':i2sb_loss.detach() if self.use_i2sb else i2sb_loss}

    def plot_band_embeddings(self):

        if not hasattr(self.model.decoder, 'lambda_grid'):
            return None

        #IDX2NAME = {0: "g", 1: "r", 2: "i", 3: "z", 4: "y", 5: "u"}
        BAND_COL = self.data.band_index_to_colors
        IDX2NAME = self.data.index_band_map
        #BAND_COL = ["#2da328ff", "#e41a1c", "#ff7f00", "#333333", "#984ea3", "#377eb8"] + [None]*len(self.data.band_index_map)
        #IDX2NAME = dict(zip(self.data.band_index_map.values(), self.data.band_index_map.keys()))

        band_idx = torch.arange(len(self.data.band_index_map), device=self.device)[:, None, None]
        band_emb = self.model.decoder.get_band_embedding(band_idx).cpu().detach().numpy()
        wave = self.model.decoder.lambda_grid[0, 0, :].cpu().detach().numpy()

        fig = plt.figure()
        for i in range(len(self.data.band_index_map)):
            plt.step(wave, band_emb[i, 0, :, 0]/band_emb[i, 0, :, 0].max(), label=IDX2NAME[i], color=BAND_COL[i])

        plt.legend(ncols=3)
        plt.xlabel('Wavelength Grid')
        plt.xscale('log')
        plt.ylabel('Normalized Band Embedding')

        return fig

    def training_step(self, batch, batch_idx):
        #torch.compiler.cudagraph_mark_step_begin()
        out = self(batch)

        results= self.loss_function(out, batch)
        self.log("train_loss", results["loss"].detach(), sync_dist=True)
        self.log("train_accuracy", out['accuracy'].detach(), sync_dist=True)
        self.log("train_lejepa", results['lejepa_loss'], sync_dist=True)
        self.log("train_i2sb", results['i2sb_loss'], sync_dist=True)
        self.log("train_recon", results['reconstruction_loss'], sync_dist=True)
        self.log("train_kl", results['kl_divergence'], sync_dist=True)
        self.log("train_energy", results['energy_loss'], sync_dist=True)
        self.log("train_redshift", results['redshift_loss'], sync_dist=True)
        return results

    def validation_step(self, batch, batch_idx):
        
        out = self(batch)

        loss = self.loss_function(out, batch)
        self.log("val_loss", loss['loss'], sync_dist=True)
        self.log("val_accuracy", out['accuracy'].detach(), sync_dist=True)
        self.log("val_lejepa", loss['lejepa_loss'], sync_dist=True)
        self.log("val_i2sb", loss['i2sb_loss'], sync_dist=True)
        self.log("val_recon", loss['reconstruction_loss'], sync_dist=True)
        self.log("val_kl", loss['kl_divergence'], sync_dist=True)
        self.log("val_energy", loss['energy_loss'], sync_dist=True)
        self.log("val_redshift", loss['redshift_loss'], sync_dist=True)


        result = {"loss": loss["loss"], "out": out, "batch": batch,
                'chi2': loss['squared_error'], "reconstruction_loss":loss["reconstruction_loss"],
                "kl_divergence":loss['kl_divergence']}
        self.validation_step_outputs.append(result)
        return result

    def on_train_epoch_start(self):
        torch.compiler.cudagraph_mark_step_begin()
        self.model.train()
        

    def on_validation_epoch_start(self):
        torch.compiler.cudagraph_mark_step_begin()
        
        self.validation_step_outputs.clear()

    def on_validation_epoch_end(self):
        try:
            self.log("val_epoch_sentinel", torch.tensor(1.0, device=self.device), on_epoch=True, sync_dist=True)

            outputs = self.validation_step_outputs
            if len(outputs) == 0:
                return

            result = outputs[0]  # just visualize one batch
            loss_val = result["loss"]
            out = result["out"]
            batch = result["batch"]

            val_loss = torch.stack([o['loss'] for o in outputs]).mean()
            val_recon = torch.stack([o['reconstruction_loss'] for o in outputs]).mean()
            val_kl = torch.stack([o['kl_divergence'] for o in outputs]).mean()
            self.log("val_loss", val_loss, sync_dist=True)
            self.log("val_recon", val_recon, sync_dist=True)
            self.log("val_kl", val_kl, sync_dist=True)

            for i in range(self.model.latent_dim):
                self.logger.experiment.add_histogram(f"z_{i}", out['z_mean'][:, i], self.current_epoch)

            for parameter in out['parameters']:
                self.logger.experiment.add_histogram(parameter, out['parameters'][parameter].view(-1), self.current_epoch)

            #return
            if self.metrics is not None:
                metrics = self.metrics(outputs[0])
                for metric in metrics:
                    #self.log(metric, metrics[metric])
                    values = metrics[metric]
                    if 'Max' in metric or "FE" in metric:
                        values = torch.log10(values)
                    if torch.any(torch.isfinite(values)):
                        values = values[torch.isfinite(values)]
                        self.logger.experiment.add_histogram(metric, values, self.current_epoch)

            if self.current_epoch == 30:
                    self.best_val = 1e32

            if val_loss.item() < self.best_val:
                if self.current_epoch < 0:
                    return
                else:
                    print("Plotting Validation Batch")
                    self.best_val = val_loss.item()

            else:
                return

            self.logger.experiment.add_figure('z_proj', plot_latents(outputs[0], color_by="class_weight")['fig'], self.current_epoch)
            fig = self.plot_band_embeddings()
            if fig is not None:
                self.logger.experiment.add_figure("Normalized Band Embedding", fig, self.current_epoch)


            sqrt_num_axes = min(int(np.sqrt(len(outputs))), 2) # Only plot 4 samples because plots get huge
            for name in ("Best", "Worst", "Median", "Static"):
                fig, axes = plt.subplots(sqrt_num_axes, sqrt_num_axes, figsize=(6.4*sqrt_num_axes, 4.8*sqrt_num_axes))
                for i, ax in enumerate(axes.flat if hasattr(axes, '__iter__') else [axes]):
                    result = outputs[i]
                    loss_val = result["loss"]
                    out = result["out"]
                    batch = result["batch"]

                    squared_error = result['chi2'].detach().cpu().numpy()[:, 0]
                    if name == "Best":
                        idx = squared_error.argmin()
                    elif name == "Worst":
                        idx = squared_error.argmax()
                    elif name == "Median":
                        idx = np.argsort(squared_error)[len(squared_error)//2]
                    elif name == "Static":
                        idx = 0
                    else:
                        raise ValueError(f"{name} is an invalid lookup metric")

                    plot_reconstruction_from_batch(self, batch, idx_in_batch=idx, ax=ax, device=self.device, inverse_scale_reconstruction=self.inverse_scale_reconstruction)
                fig.tight_layout()
                self.logger.experiment.add_figure(name, fig, self.current_epoch)
        finally:
            self.validation_step_outputs.clear()


@register_module
class SELDONEnergyClassifierExperiment4(Experiment):
    """
    LightningModule wrapper for training VAE-based SN models.
    Computes reconstruction loss, KL, smoothness. Logs visuals and metrics.
    This one is more self-contained to fix the issues with energy models
    """

    def __init__(self, 
                 model: pl.LightningModule = None,
                 params: typing.Dict[str, typing.Any] = None,
                 data=None,
                 metrics=None,
                 kl_weight: float = 0.001,
                 loss = "FlexibleGaussianLoss",
                 group_latent_by_class: bool = False,
                 weight_bands=True,
                 weight_classes=True,
                 inverse_transform=True,
                 scale_delta_by=None,
                 tune_parameters=True,
                 energy_weight=1.0,
                 inverse_scale_reconstruction=True,
                 direct_partition=False,
                 blocked_gibbs_plus_langevin=False,
                 energy_on=True,
                 energy_resnet=False,
                 true_redshift_rate=0.0,
                 fit_redshift=False,
                 energy_norm=0.1,
                 temperature=1.0,
                 successive_z_loss=False,
                 step_size=1,
                 norm_loss=False,
                 LeJEPA=False,
                 weight_by_batch=False,
                 num_steps=None,
                 *args, **kwargs):

        super().__init__(model, params, data, metrics)
        self.configure_loss(loss)
        self.kl_weight = kl_weight
        self.fit_redshift = fit_redshift
        self.weight_bands = weight_bands
        self.weight_classes = weight_classes
        self.inverse_transform = inverse_transform
        self.scale_delta_by = scale_delta_by
        self.energy_weight = energy_weight
        self.inverse_scale_reconstruction = inverse_scale_reconstruction
        self.true_redshift_rate = true_redshift_rate
        self.LeJEPA = LeJEPA
        self.use_i2sb = model.use_i2sb
        self.weight_by_batch = weight_by_batch
        self.best_val = 1e32

        assert scale_delta_by is None or isinstance(scale_delta_by, str), f"scale_delta_by must be str or None but got {scale_delta_by}"
        self.num_classes = self.model.num_classes
        self.class_map = self.data.class_map
        self.energy_norm = energy_norm
        self.temperature = temperature
        self.step_size = step_size
        self.norm_loss = norm_loss

        import sys
        print("Initialized SELDON with", self.num_classes, "classes and hidden dim of", self.model.encoder.hidden_dim, file=sys.stderr)

        if num_steps is None:
            self.num_steps = 2*int(self.model.encoder.hidden_dim+self.model.num_classes)
        else:
            self.num_steps = num_steps


    def configure_loss(self, loss_):

        self.bce_loss = nn.BCELoss(reduction='none')

        if isinstance(loss_, str):
            if loss_ == "Huber":
                self.recon_loss = FlexibleHuberLoss()
            elif loss_ == "FlexibleGaussianLoss":
                self.recon_loss = FlexibleGaussianLoss()
            else:
                raise ValueError(f"argument `loss` must be one of ('Huber') but got '{loss_}'")
        else:
            self.recon_loss = loss_

    def configure_optimizers(self):
        """optimizers. By default it is Adam. The options include RAdam, Ranger, and Adam_WU."""
        # self.params["optimizer"]["config"]["model"] = self.model
        optimizer_class = get_module(
            self.params["optimizer"]["name"],
            self.params["optimizer"]["config"],
        )
        optimizer = optimizer_class(self.model)
        return optimizer

    def forward(self, batch):
        """
        Forward pass: reconstruct flux values over full time grid.
        """

        class_names = batch['class_name']
        class_idx = torch.tensor([self.class_map[name] for name in class_names], dtype=torch.long).to(batch['x_input'].device)
        #assert self.class_map['Unknown'] == self.num_classes, f"{class_idx}, {self.class_map}" 
        '''
        assert torch.all(torch.isfinite(batch["x_input"])), f"Pred x_input Failed: {batch['x_input'].max()}"
        assert torch.all(torch.isfinite(batch["time_full"])), f"Pred time_full Failed: {batch['time_full'].max()}"
        '''
       
        return self.model(
            x=batch["x_input"],
            t=batch["time_full"],
            band_idx_part=batch["band_idx"],
            band_idx_full=batch["band_idx_full"],
            mask=batch["pad_mask_part"],
            class_idx=class_idx,
        )

    # Should think about losses returning a dict with loss, chi2, masks, components

    def sigreg_term(self, x, weights=None, num_slices=256):

        with torch.no_grad():
            A = torch.randn((x.shape[1], num_slices), device=x.device, dtype=x.dtype)
            A /= A.norm(p=2, dim=0)
            t = torch.linspace(-5, 5, 17, device=x.device)
            exp_f = torch.exp(-0.5*t*t)
        x_t = (x @ A).unsqueeze(2) * t # B x M x T
        if weights is not None:
            sin_x_t = torch.sin(x_t) * weights[:, None, None]
            cos_x_t = torch.cos(x_t) * weights[:, None, None]
        else:
            sin_x_t = torch.sin(x_t)
            cos_x_t = torch.cos(x_t)
        err = err = (sin_x_t.mean(0).square() + (cos_x_t.mean(0) - exp_f).square()).mul(exp_f)
        N = x.size(0)
        T = torch.trapz(err, t, dim=1)*N
        return T

    @torch.compile
    def lejepa_loss(self, out, batch):

        #import sys
        #print(batch.keys(), file=sys.stderr)
        num_views = len([key for key in batch if 'x_input_v' in key])
        x_input = torch.cat([batch[f"x_input_v{i}"] for i in range(num_views)])
        band_idx_part = torch.cat([batch[f"band_idx_v{i}"] for i in range(num_views)])
        mask = torch.cat([batch[f"pad_mask_part_v{i}"] for i in range(num_views)])
        memory, encoded_sequence = self.model.encoder(x_input, band_idx_part, mask=mask)
        #z_mean, z_sigma = self.model.distribution_model(memory)
        #z_sample = self.model.approximate_posterior.sample(z_mean, z_sigma)
        z_sample = memory #z_sample[:, 1:] # Different global offsets might get confused
        z = z_sample# if self.model.training and self.model.variational else z_mean[:, 1:]
        z_views = torch.stack(z.chunk(num_views, dim=0))

        z_centroid = z_views.mean(0, keepdim=True)
        loss_jepa = (z_views - z_centroid)**2 # batch is dim=1, (N_views x batch x z_dim-1)
        loss_sigreg = torch.stack([self.sigreg_term(z_, weights=self.get_class_weights(batch)) for z_ in z_views]) # Batch is dim=1

        loss_jepa = loss_jepa * self.get_class_weights(batch)[None, :, None]

        return loss_sigreg.mean()*0.05 + loss_jepa.mean()*(1-0.05)


    def i2sb_loss(self, out, batch):

        if not self.use_i2sb:
            return 0.0

        

        batch_size = batch['x_input'].shape[0]
        

        num_views = len([key for key in batch if 'x_input_v' in key])
        x_input = torch.cat([batch[f"x_input_v{i}"] for i in range(num_views)])
        band_idx_part = torch.cat([batch[f"band_idx_v{i}"] for i in range(num_views)])
        mask = torch.cat([batch[f"pad_mask_part_v{i}"] for i in range(num_views)])
        memory_local, encoded_sequence = self.model.encoder(x_input, band_idx_part, mask=mask)
        memory_views = torch.stack(memory_local.chunk(num_views, dim=0))
        last_times = torch.stack(x_input[:, :, 0].max(dim=1).values.chunk(num_views, dim=0))

        num_global_views = len([key for key in batch if 'x_input_g' in key])
        x_input_global = torch.cat([batch[f"x_input_g{i}"] for i in range(num_global_views)])
        band_idx_part = torch.cat([batch[f"band_idx_g{i}"] for i in range(num_global_views)])
        mask = torch.cat([batch[f"pad_mask_part_g{i}"] for i in range(num_global_views)])
        memory_global, encoded_sequence = self.model.encoder(x_input_global, band_idx_part, mask=mask)
        global_views = torch.stack(memory_global.chunk(num_global_views, dim=0)).expand(*memory_views.shape)
        #global_views = memory_global
        global_last_times = torch.stack(x_input_global[:, :, 0].max(dim=1).values.chunk(num_global_views, dim=0)).expand(*last_times.shape)
        group_index = torch.arange(batch_size, device=global_views.device)[None, :].expand(num_views, -1)
        

        i2sb_batch = {
            "x0": global_views.flatten(0, 1),
            "x1": memory_views.flatten(0, 1),
            "group_ids": group_index.flatten(0, 1),
            "time_ratio": (last_times / global_last_times.clamp_min(1e-12)).clamp(0.0, 1.0).flatten(0, 1),
            }
        #print("time_ratio.shape:", i2sb_batch['time_ratio'].shape, file=sys.stderr)

        i2sb_loss_terms = compute_training_loss(self.model.i2sb_model, i2sb_batch, self.model.i2sb_model.args, device=global_views.device)

        return i2sb_loss_terms['loss']

    def energy_loss(self, out, batch):

        real_z = out['memory'].clone() if self.model.from_memory else out['z_sample'].clone()# (B, latent_dim)
        b = real_z.shape[0]
        class_names = batch['class_name']
        if 'class_idx' in out:
            class_idx = out['class_idx']
            class_emb = out['class_emb']
        else:
            class_idx = torch.tensor([self.class_map[name] for name in class_names], dtype=torch.long).to(real_z.device)
            class_emb = self.model.class_embedding(class_idx).to(real_z.device) # (B, N_classes)

        small_noise = torch.randn_like(real_z) * np.sqrt(self.step_size) # Makes it so we don't collapse to a single value
        real_classes = class_emb
        real_z.add_(small_noise)
        if self.model.energy_model.sampler.MARGINALIZED:
            fake_z = self.model.energy_model.sample_new_exmps(steps=self.num_steps, step_size=self.step_size, device=real_z.device, temperature=self.temperature)
        else:
            fake_z, fake_classes = self.model.energy_model.sample_new_exmps(steps=self.num_steps, step_size=self.step_size, device=real_z.device, temperature=self.temperature)

        real_input = torch.cat([real_z, real_classes], dim=-1)
        if self.model.energy_model.sampler.MARGINALIZED:
            batch_size, latent_dim = fake_z.shape
            class_idx = torch.arange(self.model.energy_model.sampler.num_classes, device=fake_z.device).reshape(1, -1) # 1 x Trial
            class_trials = self.model.class_embedding(class_idx).expand(batch_size, -1, -1).to(fake_z.device) # B x Trial x Emb
            continuum_trials = fake_z.reshape(batch_size, 1, latent_dim).expand(-1, self.model.energy_model.sampler.num_classes, -1) # B x Trial x Latent
            fake_input = torch.cat([continuum_trials, class_trials], dim=-1)[:real_input.shape[0]]
            real_out = self.model.energy_model(real_input)
            fake_out = self.model.energy_model(fake_input).sum(1) # Partition Function over all classes

        else:
            fake_input = torch.cat([fake_z, self.model.class_embedding(fake_classes)], dim=-1)[:real_input.shape[0]] # make sure we align on the batch size
            inp = torch.cat([real_input, fake_input], dim=0)
            real_out, fake_out = self.model.energy_model(inp).chunk(2, dim=0)

        # Calculate losses
        reg_loss = self.energy_norm * (real_out ** 2 + fake_out ** 2)#.mean()
        cdiv_loss = fake_out - real_out#.mean()
        energy_loss = reg_loss + cdiv_loss
        
        class_idx = torch.tensor([self.class_map[name] for name in class_names], dtype=torch.long).to(real_z.device)
        target = F.one_hot(class_idx, num_classes=self.num_classes).to(torch.float32)
        bce_loss = self.bce_loss(self.model.predict_class(real_z, probs=True), target).reshape(-1, self.num_classes).mean(-1).reshape(*energy_loss.shape)
        energy_loss = energy_loss + bce_loss

        if 'class_mask' in out:
            return energy_loss * self.get_class_weights(batch) * out['class_mask'][:, None]

        return energy_loss * self.get_class_weights(batch)[:, None]


    def redshift_loss(self, out, batch):
        # TODO: Optional Redshift Error
        if self.fit_redshift:
            valid_mask = (batch['redshift'] > 0) & (batch['redshift'] < 10)
            redshift_true = batch['redshift'][valid_mask]
            redshift_pred = out['parameters']['redshift'][valid_mask]
            class_weight = self.get_class_weights(batch)[valid_mask]
            if 'redshift_error' in batch:
                redshift_var = torch.square(batch['redshift_error'][valid_mask]) + 1e-2
            else:
                redshift_var = 1.0

            redshift_loss = ((redshift_true - redshift_pred)**2 * class_weight / redshift_var)# / (valid_mask.to(torch.float32).mean()+1)
        else:
            redshift_loss = torch.zeros_like(batch['class_weight'])

        return redshift_loss

    def reconstruction_loss(self, out, batch):

        delta_scaler = None
        if self.scale_delta_by is not None:
            delta_scaler = batch[self.scale_delta_by]

        flux_nn, target, sigma = out["reconstructed"], batch["flux_full"], batch["flux_err_full"]
        flux_err_nn = out['error'] if 'error' in out else None
        flux_pred, flux_err_pred = self.post_process_prediction(flux_nn, flux_err_nn, inverse_transform=self.inverse_transform)
        flux_target, flux_err_target = self.post_process(target, sigma, inverse_transform=self.inverse_transform)
        '''
        assert torch.all(torch.isfinite(flux_nn)), f"Pred Flux NN Failed: {batch['x_input'][~torch.all(torch.isfinite(flux_nn), dim=(1, 2))]}"

        assert torch.all(torch.isfinite(flux_err_target)), f"True Flux Err Failed: {flux_err_target.max()}"
        assert torch.all(torch.isfinite(flux_err_pred)), f"Pred Flux Err Failed: {flux_err_nn.max()}"
        '''
        if flux_err_pred is not None:
            sigma_eff = torch.sqrt(flux_err_target.clamp_max(1e18)**2 + flux_err_pred.clamp_max(1e18)**2)
        else:
            sigma_eff = flux_err_target
        '''
        assert torch.all(torch.isfinite(sigma_eff)), f"Effective Flux Err Failed: Target:{flux_err_target.max()}, Pred:{flux_err_pred.max()}"
        '''
        reconstruction_loss = self.recon_loss(flux_pred, flux_target, sigma_eff, delta_scaler) # (B, S, E)
        
        if self.weight_bands:
            reconstruction_loss *= self.get_band_weights(batch)[:, :, None]

        if self.weight_classes:
            reconstruction_loss *= self.get_class_weights(batch)[:, None, None]

        padding_mask = batch["pad_mask_full"].unsqueeze(-1)
        '''
        assert torch.all(padding_mask.sum(1) > 0), "Padding Mask Has Fully Masked Entries!"
        '''
        reconstruction_loss = (padding_mask * reconstruction_loss).sum(1) / (padding_mask.sum(1))

        return reconstruction_loss

    def kl_divergence_loss(self, out, batch):

        return out['elbo'][:, None] * self.get_class_weights(batch)[:, None]

    @torch.compiler.disable
    @torch.no_grad
    def get_band_weights(self, batch):

        if self.weight_bands:
            if self.weight_by_batch:
                band_idx = batch['band_idx_full']+1 # Offset by 1 lets us mask out the bands by setting the index to 0
                band_one_hots = F.one_hot(band_idx.squeeze(-1)) # B, T, num_bands
                freqs = torch.mean((band_one_hots * batch['pad_mask_full'].reshape(*band_one_hots.shape[:-1], 1)).to(torch.float32), dim=(0, 1)) + 1e-6
                rates = 1/freqs
                #print(rates.shape, band_idx.shape, file=sys.stderr)
                weights = torch.gather(rates, 0, band_idx.flatten()).reshape(band_idx.shape[:2])
                return weights/weights.sum()*weights.numel()

            return batch['band_weight']
        else:
            return torch.ones_like(batch['band_weight'])

    @torch.compiler.disable
    @torch.no_grad
    def get_class_weights(self, batch):

        if self.weight_classes:
            if self.weight_by_batch:
                class_names = batch['class_name']
                # Use a +1 offset in case there are unknown classes
                class_idx = torch.tensor([self.class_map[name]+1 for name in class_names], dtype=torch.long).to(batch['x_input'].device)
                class_onehots = F.one_hot(class_idx, num_classes=self.num_classes+1).to(torch.float32) # B x num_classes+1
                freqs = class_onehots.mean(0) + 1e-6 # num_classes
                rates = 1.0/freqs
                weights = torch.gather((rates), 0, class_idx)
                return weights/weights.sum()*weights.numel()

            return batch['class_weight']
        else:
            return torch.ones_like(batch['class_weight'])


    def rescale_prediction(self, flux_nn, flux_err_nn=None):

        if not self.inverse_scale_reconstruction:
            scale = self.data.dataset.flux_normalizer.max_value
            flux_pre = (flux_nn + 0.5) / scale - 0.5 # we want predicted scaled flux f is flux_norm(semilog(F))
            if flux_err_nn is not None:
                flux_err_pre = flux_err_nn / scale
            else:
                flux_err_pre = None
        else:
            flux_pre = flux_nn
            flux_err_pre = flux_err_nn

        return flux_pre, flux_err_pre


    def post_process(self, flux_pre, flux_err_pre=None, inverse_transform=True):

        if inverse_transform:
            inverted = self.data.dataset.inverse_transform(flux_pre, flux_err_pre)
            if flux_err_pre is None:
                flux = inverted
                flux_err = None
            else:
                flux, flux_err = inverted
        else:
            flux, flux_err = flux_pre, flux_err_pre
        
        return flux, flux_err


    def post_process_prediction(self, flux_nn, flux_err_nn=None, inverse_transform=True):

        flux_pre, flux_err_pre = self.rescale_prediction(flux_nn, flux_err_nn)
        flux, flux_err = self.post_process(flux_pre, flux_err_pre, inverse_transform=inverse_transform)
        
        return flux, flux_err

    
    def loss_function(self, out, batch):
        """
        Compute total loss = in-sample MSE + (out-of-sample MSE) + KL divergence + smoothness penalty.
        """
        
        
        # Energy Based Loss Component
        #reconstruction_loss = self.reconstruction_loss(out, batch)
        #loss_gate = F.relu(1-reconstruction_loss.mean().detach())
        #energy_loss = self.energy_loss(out, batch)# * loss_gate
        
        #kl_loss = self.kl_divergence_loss(out, batch) #* loss_gate
        #redshift_loss = self.redshift_loss(out, batch) 
        if self.LeJEPA:
            lejepa_loss = self.lejepa_loss(out, batch)# * loss_gate
        else:
            lejepa_loss = 0.0
        #i2sb_loss = self.i2sb_loss(out, batch)
        '''
        if torch.any(~torch.isfinite(energy_loss)):
            print("Energy Loss:", energy_loss.max(), file=sys.stderr)
            print("x_input:", batch['x_input'].max(dim=0).values.max(dim=0), file=sys.stderr)
        if torch.any(~torch.isfinite(reconstruction_loss)):
            print("Recon Loss:", reconstruction_loss.max(), file=sys.stderr)
            print("x_input:", batch['x_input'].max(dim=0).values.max(dim=0), file=sys.stderr)
        if torch.any(~torch.isfinite(kl_loss)):
            print("kl_loss:", kl_loss.max(), file=sys.stderr)
            print("x_input:", batch['x_input'].max(dim=0).values.max(dim=0), file=sys.stderr)
        if torch.any(~torch.isfinite(redshift_loss)):
            print("redshift_loss:", redshift_loss.max(), file=sys.stderr)
            print("x_input:", batch['x_input'].max(dim=0).values.max(dim=0), file=sys.stderr)
        '''
        #if self.norm_loss and self.training:
        #    total_loss = (
        #    reconstruction_loss.mean()/reconstruction_loss.detach().mean() + kl_loss.mean()/(kl_loss.detach().mean()) + energy_loss.mean() / (energy_loss.detach().mean()) + redshift_loss.mean()/redshift_loss.detach().mean() + lejepa_loss/lejepa_loss.detach()
        #)
        #else:
        total_loss = (
            lejepa_loss
        )
        '''
        if torch.any(~torch.isfinite(total_loss)):
            print("total_loss:", total_loss.max(), file=sys.stderr)
            print("x_input:", batch['x_input'][~torch.isfinite(total_loss)])
        '''

        return {"loss": total_loss,
                'lejepa_loss':lejepa_loss.detach() if self.LeJEPA else lejepa_loss}

    def plot_band_embeddings(self):

        if not hasattr(self.model.decoder, 'lambda_grid'):
            return None

        #IDX2NAME = {0: "g", 1: "r", 2: "i", 3: "z", 4: "y", 5: "u"}
        BAND_COL = self.data.band_index_to_colors
        IDX2NAME = self.data.index_band_map
        #BAND_COL = ["#2da328ff", "#e41a1c", "#ff7f00", "#333333", "#984ea3", "#377eb8"] + [None]*len(self.data.band_index_map)
        #IDX2NAME = dict(zip(self.data.band_index_map.values(), self.data.band_index_map.keys()))

        band_idx = torch.arange(len(self.data.band_index_map), device=self.device)[:, None, None]
        band_emb = self.model.decoder.get_band_embedding(band_idx).cpu().detach().numpy()
        wave = self.model.decoder.lambda_grid[0, 0, :].cpu().detach().numpy()

        fig = plt.figure()
        for i in range(len(self.data.band_index_map)):
            plt.step(wave, band_emb[i, 0, :, 0]/band_emb[i, 0, :, 0].max(), label=IDX2NAME[i], color=BAND_COL[i])

        plt.legend(ncols=3)
        plt.xlabel('Wavelength Grid')
        plt.xscale('log')
        plt.ylabel('Normalized Band Embedding')

        return fig

    def training_step(self, batch, batch_idx):
        #torch.compiler.cudagraph_mark_step_begin()
        out = self(batch)

        results= self.loss_function(out, batch)
        self.log("train_loss", results["loss"].detach(), sync_dist=True)
        #self.log("train_accuracy", out['accuracy'].detach(), sync_dist=True)
        self.log("train_lejepa", results['lejepa_loss'], sync_dist=True)
        #self.log("train_i2sb", results['i2sb_loss'], sync_dist=True)
        #self.log("train_recon", results['reconstruction_loss'], sync_dist=True)
        #self.log("train_kl", results['kl_divergence'], sync_dist=True)
        #self.log("train_energy", results['energy_loss'], sync_dist=True)
        #self.log("train_redshift", results['redshift_loss'], sync_dist=True)
        return results

    def validation_step(self, batch, batch_idx):
        
        out = self(batch)

        loss = self.loss_function(out, batch)
        self.log("val_loss", loss['loss'], sync_dist=True)
        #self.log("val_accuracy", out['accuracy'].detach(), sync_dist=True)
        self.log("val_lejepa", loss['lejepa_loss'], sync_dist=True)
        #self.log("val_i2sb", loss['i2sb_loss'], sync_dist=True)
        #self.log("val_recon", loss['reconstruction_loss'], sync_dist=True)
        #self.log("val_kl", loss['kl_divergence'], sync_dist=True)
        #self.log("val_energy", loss['energy_loss'], sync_dist=True)
        #self.log("val_redshift", loss['redshift_loss'], sync_dist=True)


        result = {"loss": loss["loss"], "out": out, "batch": batch,
                }
        self.validation_step_outputs.append(result)
        return result

    def on_train_epoch_start(self):
        torch.compiler.cudagraph_mark_step_begin()
        self.model.train()
        

    def on_validation_epoch_start(self):
        torch.compiler.cudagraph_mark_step_begin()
        
        self.validation_step_outputs.clear()
        self.model.eval()

    def on_validation_epoch_end(self):
        try:
            self.log("val_epoch_sentinel", torch.tensor(1.0, device=self.device), on_epoch=True, sync_dist=True)

            outputs = self.validation_step_outputs
            if len(outputs) == 0:
                return

            result = outputs[0]  # just visualize one batch
            loss_val = result["loss"]
            out = result["out"]
            batch = result["batch"]

            val_loss = torch.stack([o['loss'] for o in outputs]).mean()

            self.log("val_loss", val_loss, sync_dist=True)

            for i in range(self.model.latent_dim):
                self.logger.experiment.add_histogram(f"z_{i}", out['z_mean'][:, i], self.current_epoch)

            #return

            if self.current_epoch == 30:
                    self.best_val = 1e32

            if val_loss.item() < self.best_val:
                if self.current_epoch < 0:
                    return
                else:
                    print("Plotting Validation Batch")
                    self.best_val = val_loss.item()

            else:
                return

            self.logger.experiment.add_embedding(out['memory'], global_step=self.current_epoch, tag='Embedding', metadata=batch['class_name'])
            #self.logger.experiment.add_figure('z_proj', plot_latents(outputs[0], color_by="class_weight")['fig'], self.current_epoch)
        finally:
            self.validation_step_outputs.clear()


@register_module
class ModularSELDONExperiment(pl.LightningModule):

    """
    This experiment is designed for the ModularSELDON Class
    which does more handling on the base class

    This class acts as a sort of wrapper for computing losses and performing
    additional preprocessing tasks
    """

    def __init__(self, 
                 model,
                 params: typing.Dict[str, typing.Any] = None,
                 data=None,
                 reconstruction_weight: float=1.0,
                 elbo_weight: float = 0.001,
                 energy_weight=1.0,
                 lejepa_weight=1.0,
                 i2sb_weight=1.0,
                 redshift_weight=1.0,
                 energy_norm=0.1,
                 weight_bands=True,
                 weight_classes=True,
                 weight_by_batch=False,
                 temperature=1.0,
                 step_size=1,
                 num_steps=60,
                 preprocess_reconstruction_loss=False,
                 freeze_layers=None,
                 *args, **kwargs):

        super().__init__()

        assert len(args) == 0, f"Found Extra Args: {args}"
        assert len(kwargs) == 0, f"Found Extra Kwargs: {kwargs}"

        self.model = model
        self.data = data
        self.params = params

        # loss weights
        self.elbo_weight = elbo_weight
        self.reconstruction_weight = reconstruction_weight
        self.energy_weight = energy_weight
        self.i2sb_weight = i2sb_weight
        self.lejepa_weight = lejepa_weight
        self.redshift_weight = redshift_weight

        # batch and sequence weighting Scheme
        self.weight_bands = weight_bands
        self.weight_classes = weight_classes
        self.weight_by_batch = weight_by_batch

        # Energy Model Config
        self.energy_norm = energy_norm
        self.temperature = temperature
        self.step_size = step_size
        self.num_steps = num_steps

        self.num_classes = self.model.num_classes
        self.class_map = self.data.class_map


        self.freeze_layers(freeze_layers)
        self.configure_loss_terms()
        self.preprocess_reconstruction_loss = preprocess_reconstruction_loss
        import sys
        print("Initialized SELDON with", self.num_classes, "classes", file=sys.stderr)

    def freeze_layers(self, layer_names):

        if layer_names is None:
            return
        for layer_name in layer_names:
            layer = self
            for layer_name_part in layer_name.split('.'):
                layer = getattr(layer, layer_name_part)
            layer.requires_grad_(False)
            print("Froze:", layer_name, file=sys.stderr)


    def configure_loss_terms(self):

        self.loss_terms = {
            'reconstruction': self.reconstruction_weight != 0,
            'elbo': self.elbo_weight != 0,
            'energy': self.energy_weight != 0,
            'i2sb': self.i2sb_weight != 0,
            'lejepa': self.lejepa_weight != 0,
            'redshift': self.redshift_weight != 0
        }
        print("Using the Following Loss Terms:", self.loss_terms, file=sys.stderr)
        self.requires_decodings = self.loss_terms['reconstruction'] or self.loss_terms['redshift']
        self.requires_embeddings = self.loss_terms['elbo'] or self.loss_terms['energy'] or self.requires_decodings
        self.requires_local_view_embeddings = self.loss_terms['lejepa'] or self.loss_terms['i2sb']

    def configure_optimizers(self):
        """optimizers. By default it is Adam. The options include RAdam, Ranger, and Adam_WU."""
        # self.params["optimizer"]["config"]["model"] = self.model
        optimizer_class = get_module(
            self.params["optimizer"]["name"],
            self.params["optimizer"]["config"],
        )
        optimizer = optimizer_class(self.model)
        return optimizer

    def class_to_index(self, class_names, device=None):

        return torch.tensor([self.class_map[name] for name in class_names], dtype=torch.long, device=device)

    def prepare_inputs_from_batch(self, batch):

        # This needs to return
        # time_nn, flux_nn, flux_error_nn, band_idx, detection_flag, mask, class_idx
        
        time_nn = batch['x_input'][..., 0]
        flux_nn = batch['x_input'][..., 1]
        flux_error_nn = batch['x_input'][..., 2]
        detection_flag = batch['x_input'][..., 3].to(torch.long)
        band_idx_nn = batch['band_idx'][..., 0]
        mask = batch['pad_mask_part']
        class_idx = self.class_to_index(batch['class_name'], device=time_nn.device)

        return {
            'time_nn': time_nn,
            'flux_nn': flux_nn,
            'flux_error_nn': flux_error_nn,
            'detection_flag': detection_flag,
            'band_idx': band_idx_nn,
            'mask': mask,
            'class_idx': class_idx,
        }

    def prepare_inputs_from_views(self, batch, local_view=True):

        postfix = '_v' if local_view else '_g'
        num_views = len([key for key in batch if f'x_input{postfix}' in key])
        x_input = torch.cat([batch[f"x_input{postfix}{i}"] for i in range(num_views)])
        band_idx_part = torch.cat([batch[f"band_idx{postfix}{i}"] for i in range(num_views)])
        mask = torch.cat([batch[f"pad_mask_part{postfix}{i}"] for i in range(num_views)])
        class_name = sum([batch[f"class_name{postfix}{i}"] for i in range(num_views)], start=[])

        return self.prepare_inputs_from_batch({'x_input':x_input, 'band_idx':band_idx_part, 'pad_mask_part': mask, 'class_name': class_name}), num_views

    def forward(self, batch): # This should compute the loss (essentially our "loss_function" method)
        # The train_step... methods should perform any preprocessing we need to do
        """
        Forward pass: reconstruct flux values over full time grid.
        """

        outputs = {'loss':{}}

        class_weights = self.get_class_weights(batch)
        batch_size = class_weights.size(0)

        if self.requires_embeddings:

            batch_nn = self.prepare_inputs_from_batch(batch) # NOTE: Move this to the train/val step functions
        
            embeddings = self.model(
                time_nn=batch_nn['time_nn'],
                flux_nn=batch_nn['flux_nn'],
                flux_error_nn=batch_nn['flux_error_nn'],
                band_idx=batch_nn['band_idx'],
                detection_flag=batch_nn['detection_flag'],
                mask=batch_nn['mask'],
                class_idx=batch_nn['class_idx'],
            )

            outputs.update({'embeddings':embeddings})

        if self.loss_terms['elbo']:
            padding_mask = batch['pad_mask_full'].reshape(batch_size, -1) # Weight the ELBO by the number of refon points
            elbo_loss = self.elbo_loss(embeddings['z_mean'], embeddings['z_sigma'], weights=class_weights)
            outputs['loss'].update(elbo_loss)

        if self.requires_decodings:
            flux_pred, flux_error_pred, parameters = self.model.decode(embeddings['z'], batch['time_full'], batch['band_idx_full'])
            parameters = {key+"_pred": value for key, value in parameters.items()}
            decodings = {'flux_pred': flux_pred, 'flux_error_pred': flux_error_pred}
            outputs['decodings'] = decodings
            outputs['parameters'] = parameters

            if self.loss_terms['reconstruction']:
                band_weights = self.get_band_weights(batch)
                flux_target = batch['flux_full'].reshape(batch_size, -1)
                flux_error_target = batch['flux_err_full'].reshape(batch_size, -1)
                padding_mask = batch['pad_mask_full'].reshape(batch_size, -1)
                loss_reconstruction = self.reconstruction_loss(
                    flux_pred, flux_error_pred, flux_target, flux_error_target, 
                    padding_mask, sequence_weights=band_weights, weights=class_weights,
                    preprocess=self.preprocess_reconstruction_loss
                )
                outputs['loss'].update(loss_reconstruction)

            if self.loss_terms['redshift']:
                redshift_pred = parameters['redshift_pred']
                redshift_target = batch['redshift']
                redshift_error_target = batch['redshift_error']
                redshift_loss = self.redshift_loss(redshift_pred, redshift_target, redshift_error_target, weights=class_weights*batch['pad_mask_full'].reshape(batch_size, -1).sum(1))
                outputs['loss'].update(redshift_loss)
                

        if self.loss_terms['energy']:
            energy_loss = self.energy_loss(
                embeddings['memory'] if self.model.from_memory else embeddings['z'], embeddings['class_emb'], 
                num_steps=self.num_steps, step_size=self.step_size, 
                temperature=self.temperature, weights=class_weights)
            outputs['loss'].update(energy_loss)
            outputs['loss'].update(self.energy_constrastive_loss(embeddings['memory'] if self.model.from_memory else embeddings['z'], batch_nn['class_idx'], weights=class_weights))

        if self.requires_local_view_embeddings:
            local_batch, num_local_views = self.prepare_inputs_from_views(batch, local_view=True)
            local_embeddings = self.model(
                time_nn=local_batch['time_nn'],
                flux_nn=local_batch['flux_nn'],
                flux_error_nn=local_batch['flux_error_nn'],
                band_idx=local_batch['band_idx'],
                detection_flag=local_batch['detection_flag'],
                mask=local_batch['mask'],
                class_idx=local_batch['class_idx'],
            )
            memory_local = local_embeddings['memory']
            if self.loss_terms['lejepa']:
                lejepa_loss = self.lejepa_loss(memory_local, num_local_views, weights=class_weights)
                outputs['loss'].update(lejepa_loss)

            if self.loss_terms['i2sb']:
                global_batch, num_global_views = self.prepare_inputs_from_views(batch, local_view=False)
                global_embeddings = self.model(
                    time_nn=global_batch['time_nn'],
                    flux_nn=global_batch['flux_nn'],
                    flux_error_nn=global_batch['flux_error_nn'],
                    band_idx=global_batch['band_idx'],
                    detection_flag=global_batch['detection_flag'],
                    mask=global_batch['mask'],
                    class_idx=global_batch['class_idx'],
                )
                memory_global = global_embeddings['memory']
                time_local = local_batch["time_nn"]
                time_global = global_batch["time_nn"]
                
                i2sb_loss = self.i2sb_loss(time_local, time_global, memory_local, memory_global, num_local_views, num_global_views, weights=class_weights)
                outputs['loss'].update(i2sb_loss)

        contributing_loss_terms = [outputs['loss'][term] for term in outputs['loss'] if term.endswith('_loss')]
        outputs['loss']['loss'] = sum(contributing_loss_terms)

        return outputs
                
    '''
    def backward(self, loss, *args, **kwargs):

        result = super().backward(loss, *args, **kwargs)

        raise_error = False
        names = []
        for name, param in self.model.named_parameters():
            if param.grad is not None and not torch.isfinite(param.grad).all():
                raise_error = True
                names.append(name)
        if raise_error:
            names = "\n     "+"\n     ".join(names) +"\n"
            raise RuntimeError(f"Gradients exploded to NaN/Inf in layer: {names} The total loss was {loss}")
        return result
    '''


    @torch.compile
    def lejepa_loss(self, memory, num_views, weights=None):

        memory_views = torch.stack(memory.chunk(num_views, dim=0))
        memory_centroid = memory_views.mean(0, keepdim=True)
        loss_jepa = torch.mean((memory_views - memory_centroid)**2, dim=(0, -1)) # batch is dim=1, (N_views x batch x z_dim-1)
        loss_sigreg = torch.stack([sigreg_loss(memory, weights=weights) for memory in memory_views]).mean() # Batch is dim=1
        if weights is not None:
            loss_jepa = loss_jepa * weights / weights.mean().clamp_min(1.0)
        loss_jepa = loss_jepa.mean()

        return {'LeJEPA_loss': (0.95*loss_jepa*0.95 + 0.05*loss_sigreg)*self.lejepa_weight, 'JEPA_centroid': loss_jepa, 'SIGReg': loss_sigreg}

    def i2sb_loss(self, time_local, time_global, memory_local, memory_global, num_local_views, num_global_views, weights=None):

        
        memory_views = torch.stack(memory_local.chunk(num_local_views, dim=0))
        last_times = torch.stack(time_local.max(dim=1).values.chunk(num_local_views, dim=0))

        global_views = torch.stack(memory_global.chunk(num_global_views, dim=0)).expand(*memory_views.shape)
        global_last_times = torch.stack(time_global[:, :, 0].max(dim=1).values.chunk(num_global_views, dim=0)).expand(*last_times.shape)
        group_index = torch.arange(memory_views.shape[1], device=global_views.device)[None, :].expand(num_views, -1)
        

        i2sb_batch = {
            "x0": global_views.flatten(0, 1),
            "x1": memory_views.flatten(0, 1),
            "group_ids": group_index.flatten(0, 1),
            "time_ratio": (last_times / global_last_times.clamp_min(1e-12)).clamp(0.0, 1.0).flatten(0, 1),
            }

        i2sb_loss_terms = compute_training_loss(self.model.i2sb_model, i2sb_batch, self.model.i2sb_model.args, device=global_views.device)

        return {
            'I2SB_loss': i2sb_loss_terms['loss']*self.i2sb_weight,
            'I2SB_bridge': i2sb_loss_terms['loss_i2sb'],
            'I2SB_centroid': i2sb_loss_terms['loss_centroid'],
        }

    def energy_cross_entropy_loss(self, x_continuum, class_idx, weights=None):

        class_logits = torch.log(self.model.predict_class(x_continuum, probs=True))
        ce = F.cross_entropy(class_logits, class_idx, reduction='none')
        if weights is not None:
            ce = ce * weights / weights.mean()

        return {'cross_entropy_loss': ce.mean()*self.energy_weight}

    def energy_constrastive_loss(self, x_continuum, class_idx, weights=None):

        class_logits = torch.log(self.model.predict_class(x_continuum, probs=True))
        class_true = torch.gather(class_logits, 1, class_idx[:, None])
        class_contrast =  class_logits.clamp(min=-44.0, max=44.0) + torch.log(1-F.one_hot(class_idx, num_classes=self.num_classes))
        energy_contrastive_loss = -(class_true - torch.logsumexp(class_contrast, dim=-1))
    
        if weights is not None:
            energy_contrastive_loss = energy_contrastive_loss * weights / weights.mean()

        return {'energy_contrastive_loss': energy_contrastive_loss.mean()*self.energy_weight}


    def energy_loss(self, x_continuum, x_categorical, num_steps=60, step_size=0.005, temperature=1.0, weights=None):

        real_out, fake_out = self.model.energy_model.sample_partition_function(x_continuum, x_categorical, num_steps=num_steps, step_size=step_size, temperature=temperature)
        
        # Calculate losses
        reg_loss = self.energy_norm * (real_out ** 2 + fake_out ** 2)
        cdiv_loss = fake_out - real_out
        
        if weights is not None:
            reg_loss = reg_loss * weights / weights.mean().clamp_min(1.0)
            cdiv_loss = cdiv_loss * weights / weights.mean().clamp_min(1.0)
        energy_loss = reg_loss + cdiv_loss

        return {'contrastive_divergence':cdiv_loss.mean(), 'energy_reg':reg_loss.mean(), 'energy_loss':energy_loss.mean()*self.energy_weight}


    def redshift_loss(self, redshift_pred, redshift_target, redshift_error=None, weights=None):
        redshift_pred = redshift_pred.reshape(-1)
        redshift_target = redshift_target.reshape(-1)

        valid_mask = (redshift_target > 0) & (redshift_target < 10) & (torch.isfinite(redshift_target))
        redshift_var = torch.square(0.05 * (1 + torch.where(valid_mask, redshift_target, torch.zeros_like(redshift_target))))
        if redshift_error is not None:
            redshift_error = redshift_error.reshape(-1)
            variance_mask = redshift_error > 0.0
            redshift_var = redshift_var + torch.where(variance_mask, torch.square(redshift_error), torch.zeros_like(redshift_error))
        #redshift_error = torch.where(variance_mask, redshift_error, torch.ones_like(redshift_error))

        redshift_loss = ((redshift_target - redshift_pred)**2 / redshift_var)

        if weights is not None:
            weights = weights.reshape(-1) * valid_mask
            redshift_loss = redshift_loss * weights / weights.mean().clamp_min(1.0)

        return {'redshift_loss':redshift_loss.mean()*self.redshift_weight}

    def reconstruction_loss(self, flux_pred, flux_error_pred, flux_target, flux_error_target, padding_mask, sequence_weights=None, weights=None, preprocess=False):

        if preprocess:
            flux_pred, flux_error_pred = self.model.preprocess(flux=flux_pred.clamp_max(1e9), flux_error=flux_error_pred.clamp_max(1e9))
            flux_target, flux_error_target = self.model.preprocess(flux=flux_target, flux_error=flux_error_target)
        variance = (torch.square(flux_error_pred.clamp_max(1e9)) + torch.square(flux_error_target)).clamp_min(1e-6)
        reconstruction_loss = 0.5*torch.square(flux_pred.clamp_max(1e9) - flux_target) / variance + 0.5*torch.log(variance*2*math.pi) # (B, S, E)
        
        if sequence_weights is not None:
            sequence_weights = padding_mask * sequence_weights
        else:
            sequence_weights = padding_mask

        reconstruction_loss = (sequence_weights * reconstruction_loss).sum(1)# / (sequence_weights.sum(1).clamp_min(1.0))

        if weights is not None:
            reconstruction_loss = reconstruction_loss * weights / weights.mean().clamp_min(1.0)

        return {'reconstruction_loss': reconstruction_loss.mean()*self.reconstruction_weight}

    def elbo_loss(self, z_mean, z_sigma, weights=None):

        elbo = self.model.compute_elbo(z_mean, z_sigma)
        if weights is not None:
            elbo = elbo * weights / weights.mean().clamp_min(1.0)

        return {'ELBO_loss': elbo.mean()*self.elbo_weight}

    @torch.compiler.disable
    @torch.no_grad
    def get_band_weights(self, batch):

        if self.weight_bands:
            if self.weight_by_batch:
                band_idx = batch['band_idx_full']+1 # Offset by 1 lets us mask out the bands by setting the index to 0
                band_one_hots = F.one_hot(band_idx.squeeze(-1)) # B, T, num_bands
                freqs = torch.mean((band_one_hots * batch['pad_mask_full'].reshape(*band_one_hots.shape[:-1], 1)).to(torch.float32), dim=(0, 1)) + 1e-6
                rates = 1/freqs
                #print(rates.shape, band_idx.shape, file=sys.stderr)
                weights = torch.gather(rates, 0, band_idx.flatten()).reshape(band_idx.shape[:2])
                return weights/weights.mean()

            return batch['band_weight']
        else:
            return torch.ones_like(batch['band_weight'])

    @torch.compiler.disable
    @torch.no_grad
    def get_class_weights(self, batch):

        if self.weight_classes:
            if self.weight_by_batch:
                class_names = batch['class_name']
                # Use a +1 offset in case there are unknown classes
                class_idx = torch.tensor([self.class_map[name]+1 for name in class_names], dtype=torch.long).to(batch['x_input'].device)
                class_onehots = F.one_hot(class_idx, num_classes=self.num_classes+1).to(torch.float32) # B x num_classes+1
                freqs = class_onehots.mean(0) + 1e-6 # num_classes
                rates = 1.0/freqs
                weights = torch.gather((rates), 0, class_idx)
                return weights/weights.mean()

            return batch['class_weight']
        else:
            return torch.ones_like(batch['class_weight'])

    def training_step(self, batch, batch_idx, dataloader_idx=0):
        #torch.compiler.cudagraph_mark_step_begin()
        outputs = self(batch)
        for loss_term in outputs['loss']:
            self.log("_".join(["train", loss_term]), outputs['loss'][loss_term], sync_dist=True)

        return outputs['loss']['loss']

    @torch.compiler.disable
    @torch.no_grad
    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        
        outputs = self(batch)
        for loss_term in outputs['loss']:
            self.log("_".join(["val", loss_term]), outputs['loss'][loss_term], sync_dist=True)

        if batch_idx == 0:
            self.plot_validation_data(batch, outputs)

        return outputs['loss']['loss']

    '''
    def on_train_batch_end(self, outputs, batch, batch_idx):

        if batch_idx == 0:
            for name, parameter in self.model.named_parameters():
                if parameter.grad is not None:
                    self.logger.experiment.add_histogram(name+"_grad", parameter.grad.flatten(0, -1), self.current_epoch*141+batch_idx)
    '''

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        self.model.train()
        

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        self.model.eval()

    def plot_band_embeddings(self):

        if not hasattr(self.model.embedder.band_embedding, 'lambda_grid'):
            return None

        BAND_COL = self.data.band_index_to_colors
        IDX2NAME = self.data.index_band_map

        band_idx = torch.arange(self.model.embedder.band_embedding.num_bands, device=self.device)[:, None, None]
        band_emb = self.model.embedder.band_embedding.emb(band_idx).cpu().detach().numpy()
        wave = self.model.embedder.band_embedding.lambda_grid.cpu().detach().numpy().ravel()

        fig = plt.figure()
        for i in range(len(band_emb)):
            plt.step(wave, band_emb[i].ravel()/band_emb[i].ravel().max(), label=IDX2NAME[i], color=BAND_COL[i])

        plt.legend(ncols=3)
        plt.xlabel('Wavelength Grid')
        plt.xscale('log')
        plt.ylabel('Normalized Band Embedding')

        return fig

    def predict_light_curve(self, z, time_grid, band_grid, t_bounds=None, memory=None):
        # band_grid B x N
        # t_grid is T
        # z is B
        # t_bounds is a tuple of (min: B, max B) tensors
        b = z.size(0)
        n = band_grid.size(0)
        t = time_grid.size(0)
        time_grid = time_grid.unsqueeze(0).unsqueeze(-1).expand(b, -1, n).transpose(-1, -2) # B x N x T
        if t_bounds is not None:
            t_min, t_max = t_bounds
            t_range = (t_max - t_min)
            t_min_offset = t_range*0.1
            time_grid = time_grid * (1.2*t_range[:, None, None]) + t_min[:, None, None] - t_min_offset[:, None, None]
        time_grid = time_grid.flatten(0, 1)
        band_grid = band_grid.unsqueeze(0).unsqueeze(1).expand(b, t, -1).transpose(-1, -2).flatten(0, 1) # B x N x T
        z_ = z.unsqueeze(-2).expand(-1, n, -1).flatten(0, 1)

        flux_pred, flux_error_pred, parameters = self.model.decode(z_, time_grid, band_grid)
        class_probs_pred = self.model.predict_class(z if memory is None else memory, probs=True)
        class_pred = torch.argmax(class_probs_pred, dim=-1)

        return {
            "flux_pred": flux_pred.reshape(b, n, t).cpu().numpy(), 
            "flux_error_pred": flux_error_pred.reshape(b, n, t).cpu().numpy(),
            "band_grid": band_grid.reshape(b, n, t).cpu().numpy(),
            "time_grid": time_grid.reshape(b, n, t).cpu().numpy(),
            "class_pred": class_pred.reshape(b, 1).cpu().numpy(),
            "class_pred_prob": class_probs_pred.max(dim=-1).values.reshape(b, 1).cpu().numpy(),
            "redshift_pred": parameters['redshift'].reshape(b, n).cpu().numpy(),
            }

    def plot_validation_light_curve(self, predicted_light_curve, true_light_curve):
        # band_grid B x N
        # t_grid is B x T
        # z is B
        idx_to_class = dict(zip(self.class_map.values(), self.class_map.keys()))
        fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        for i, ax in enumerate(axes.flat):
            available_bands = np.unique(true_light_curve['band_idx_full'][i][true_light_curve['pad_mask_full'][i]])
            for band_idx in available_bands:
                color = self.data.band_index_to_colors[band_idx]
                name = self.data.index_band_map[band_idx]
                band_mask_true = true_light_curve['band_idx_full'][i] == band_idx
                band_mask_pred = predicted_light_curve['band_grid'][i] == band_idx
                for in_sample in [True, False]:
                    markerfacecolor = color if in_sample else 'none'
                    sample_mask = (true_light_curve['in_sample_mask'][i] == in_sample) & true_light_curve['pad_mask_full'][i]
                    for flag in [True, False]:
                        marker = 'o' if flag else 'v'
                        flag_mask = true_light_curve['detection_flag'][i] == flag
                        shape = true_light_curve['time_full'][i].shape
                        mask = flag_mask.reshape(shape) & sample_mask.reshape(shape) & band_mask_true.reshape(shape)
                        if np.any(mask):
                            time_true = true_light_curve['time_full'][i][mask]
                            flux_true = true_light_curve['flux_full'][i][mask]
                            flux_error_true = true_light_curve['flux_err_full'][i][mask]
                            ax.errorbar(
                                time_true, flux_true, yerr=flux_error_true, 
                                color=color, marker=marker, markerfacecolor=markerfacecolor,
                                label=name if in_sample and flag else None, ls='none'
                            )
                flux_pred = predicted_light_curve['flux_pred'][i][band_mask_pred].ravel()
                flux_error_pred = predicted_light_curve['flux_error_pred'][i][band_mask_pred].ravel()
                #interval_lower = np.exp(np.log(flux_pred) - np.sqrt(np.log(1 + flux_error_pred**2 / flux_pred**2)))
                #interval_upper = np.exp(np.log(flux_pred) + np.sqrt(np.log(1 + flux_error_pred**2 / flux_pred**2)))
                interval_lower = flux_pred - flux_error_pred
                interval_upper = flux_pred + flux_error_pred
                time_pred = predicted_light_curve['time_grid'][i][band_mask_pred].ravel()
                ax.fill_between(
                    time_pred, interval_lower, interval_upper, 
                    color=color, zorder=-10, alpha=0.1
                )
                ax.plot(
                    time_pred, flux_pred, color=color
                )
            ax.legend()
            class_name = true_light_curve['class_name'][i]
            try:
                pred_class_name = idx_to_class[int(predicted_light_curve['class_pred'][i, 0])]
            except:
                print(idx_to_class)
                raise
            class_prob = predicted_light_curve['class_pred_prob'][i, 0]
            title_class = ' | '.join([
                f"True Class: {class_name}",
                f"Predicted Class:{pred_class_name}",
                f"Prob: {class_prob:.2e}"
            ])
            redshift = true_light_curve['redshift'][i]
            redshift_error = true_light_curve['redshift_error'][i]
            redshift_pred = predicted_light_curve['redshift_pred'][i, 0]
            title_redshift = ' | '.join([
                f"True Redshift: {redshift:.2f} +/- {redshift_error:.2f}",
                f"Predicted Redshift: {redshift_pred:.2f}",
            ])
            title = '\n'.join([title_class, title_redshift])
            ax.set_title(title)
        fig.tight_layout()

        return fig

    def plot_validation_data(self, batch, outputs):
        
        
        if self.requires_embeddings:
            # Latent Z histograms
            for i in range(outputs['embeddings']['z'].shape[-1]):
                self.logger.experiment.add_histogram(f"z_{i}", outputs['embeddings']['z'][:, i], self.current_epoch)

            # Memory embedding plots
            transient_classes = ["SNIa", "SNII", "SNIIb", "SNIIn", "SNIb/c", "SNIax", "SLSN", "KN", "ILOT", "CART", "M-dwarf Flare", "TDE", "Dwarf Novae", "ULens", "PISN"]
            meta_data = {
                'class name': batch['class_name'],
                'class_type': ["transient" if name in transient_classes else "variable" for name in batch['class_name']],
            }
            self.logger.experiment.add_embedding(
                outputs['embeddings']['memory'], 
                global_step=0, # save some disk space 
                tag='Memory Embedding', 
                metadata=list(zip(*meta_data.values())),
                metadata_header=list(meta_data.keys()),
            )

        # Parameter histograms
        if self.requires_decodings:
            for parameter in outputs['parameters']:
                self.logger.experiment.add_histogram(parameter, outputs['parameters'][parameter].view(-1), self.current_epoch)

            # Band embedding plots
            fig = self.plot_band_embeddings()
            if fig is not None:
                self.logger.experiment.add_figure("Normalized Band Embedding", fig, self.current_epoch)

            # Big light curve forecast plot
            time_grid = torch.linspace(0, 1.0, 100, device=outputs['embeddings']['z'].device)
            band_grid = torch.arange(self.model.embedder.band_embedding.num_bands, device=outputs['embeddings']['z'].device)
            z = outputs['embeddings']['z']
            for i in range(0, min(z.shape[0], 4*4), 4):
                time = batch['time_full'][i:i+4].reshape(4, -1)
                t_bounds = (time.min(dim=1).values, time.max(dim=1).values)
                predicted_light_curve = self.predict_light_curve(z[i:i+4], time_grid, band_grid, t_bounds=t_bounds, memory=outputs['embeddings']['memory'][i:i+4] if self.model.from_memory else None)
                true_light_curve = {
                    'time_full': batch['time_full'][i:i+4].cpu().numpy(),
                    'flux_full': batch['flux_full'][i:i+4].cpu().numpy(),
                    'flux_err_full': batch['flux_err_full'][i:i+4].cpu().numpy(),
                    'band_idx_full': batch['band_idx_full'][i:i+4].cpu().numpy(),
                    'detection_flag': ((batch['flux_full'][i:i+4] / batch['flux_err_full'][i:i+4]) > 4).cpu().numpy(),
                    'pad_mask_full': batch['pad_mask_full'][i:i+4].cpu().numpy(),
                    'in_sample_mask': batch['in_sample_mask'][i:i+4].cpu().numpy(),
                    'class_name': batch['class_name'][i:i+4],
                    'redshift': batch['redshift'][i:i+4].cpu().numpy(),
                    'redshift_error': batch['redshift_error'][i:i+4].cpu().numpy()
                }
                fig = self.plot_validation_light_curve(predicted_light_curve, true_light_curve)
                self.logger.experiment.add_figure(f"reconstruction_{i}", fig, self.current_epoch)
