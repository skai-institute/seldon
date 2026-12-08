import numpy as np
import torch
from torch import nn
from TAE.util import register_module, map_transmission_filters
import torch
from TAE.models.ModelNN import ResNet, ResidualBlock, ResidualNetwork, Partial
from torch.nn import functional as F
from TAE.models.ModelNN import ExponentialDistriubtionQuantileMapping, NormalDistriubtionQuantileMapping, SlidingBasisSuppression
import typing
from TAE.models.basis import DoubleSigmoid, SpectrumBasis, FullSpectrumBasis, SpectrumBasis2, ParameterModelCollection, ParameterModel, RedshiftTransform, SquareRedshiftTransform, AmplitudeTransform, OffsetTransform
from TAE.models.embeddings import PositionalEncoding
import torch.nn.init as init
from TAE.datasets.utils import BAND_IDX_MAP
from TAE.models.spectral_basis import *

# Consider the following wave-basis
# - Sum of Gaussians
# - Sum of Sincs
# - Fourier Transforms of square integrable functions
# - Sums of pdfs
@register_module
class SpectralDecoder(nn.Module):
    def __init__(
        self, 
        offset_model, # B x 1 -> B x 1
        amplitude_model, # B x 1 -> B x 1
        redshift_model, # B x 1 -> B x 1
        wave_basis, # B x dof + 1 -> B x N (this class handles -> B x 1 x lambda x N), ideally square integrable
        time_basis, # B x dof + 1 -> B x N (this class handles -> B x T x 1 x N), sum(dim=-1) = 1.0
        bandpass_embedding,
        dof=3,
        use_logspace=False, # Note: Put this in the transmission integration class
        logscale_output=True, # Ditto
        detach_redshift=False,
        **kwargs,
    ):
        super().__init__()

        self.use_logspace = use_logspace
        self.logscale_output = logscale_output
        self.detach_redshift = detach_redshift

        self.offset_model = offset_model
        self.amplitude_model = amplitude_model
        self.redshift_model = redshift_model
        self.dof = 3

        self.time_basis = time_basis
        self.wave_basis = wave_basis
        self.band_emb = bandpass_embedding
        lambda_grid = self.band_emb.lambda_grid # 1 x W
        self.register_buffer('lambda_grid', lambda_grid)
        
        self.log10e = np.log10(np.e)

        self.compile(mode='reduce-overhead')

    def get_parameters(self, z):

        global_offset = self.offset_model(z[..., 0:1])
        global_amplitude = torch.exp((self.amplitude_model(z[..., 1:2])*2+8).clamp_max(20.0))
        redshift = torch.exp(self.redshift_model(z[..., 2:3]).clamp_max(20.0)) - 0.5

        if self.detach_redshift:
            with torch.no_grad():
                one_plus_z = 1.0 + redshift.clone()
        else:
            one_plus_z = 1.0 + redshift

        params = {
            'global_offset': global_offset,
            'global_amplitude': global_amplitude / (one_plus_z)**2,
            'redshift': redshift,
        }

        return params

    def get_time_basis(self, time, z): # Time is B x T

        return self.time_basis(time.unsqueeze(-1), z[..., self.dof:].unsqueeze(-2)) # B x T x N

    def get_wave_basis(self, wavelength, z): # Wavelength is B x W

        return self.wave_basis(wavelength.unsqueeze(-1), z[..., self.dof:].unsqueeze(-2)) # B x W x N
    
    def get_basis(self, time, wavelength, z):

        return self.get_time_basis(time, z), self.get_wave_basis(wavelength, z)
    
    def get_band_embedding(self, band_idx, return_log=False):

        e_b = torch.exp(self.band_emb(band_idx[:, :, 0])) # (B, T, W)
        return e_b[..., None]

    def get_temporal_grid(self, time, params): # Time is (B, T)

        offset = params['global_offset']
        if self.detach_redshift:
            with torch.no_grad():
                redshift = params['redshift'].clone()
        else:
            redshift = params['redshift']

        time_grid = (time - offset) / (1 + redshift)  # (B, T) 

        return time_grid

    def get_spatial_grid(self, wavelength, params): # Wavelength is (B, W)

        if self.detach_redshift:
            with torch.no_grad():
                redshift = params['redshift'].clone()
        else:
            redshift = params['redshift']
        wavelength_grid = wavelength / (1 + redshift)
        
        return wavelength_grid

    def get_temporal_spatial_grid(self, time, wavelength, params):

        time_grid = self.get_temporal_grid(time, params) # (B, T)
        wavelength_grid = self.get_spatial_grid(wavelength, params) # (B, W)
        
        return time_grid, wavelength_grid

    def logsumexp_trapz(self, y, x):

        dx = torch.log(x[:, :, 1:] - x[:, :, :-1])
        y_minus = y[:, :, :-1]
        y_plus = y[:, :, 1:]
        term = y_minus + F.softplus(y_plus - y_minus) + dx - np.log(2)
        logsum = torch.logsumexp(term, dim=-2)
        return logsum

    def apply_band_filters(self, sed_surface, e_b):

        #return (e_b * sed_surface).sum(dim=2, keepdim=True) / (e_b).sum(dim=2, keepdim=True)
        x = self.lambda_grid.unsqueeze(-1)
        if self.use_logspace: # assumes SED surface and e_b are already in logspace, lambda_grid is linear space
            x = self.lambda_grid.unsqueeze(-1)
            log_x = torch.log(x)
            return (self.logsumexp_trapz(e_b + sed_surface + log_x, x=x) - self.logsumexp_trapz(e_b + log_x, x=x))

        else:
            return (torch.trapezoid(e_b * sed_surface * x, x=x, dim=-2) / torch.trapezoid(e_b*x, x=x, dim=-2).clamp_min(1e-5)) # B x T x N

    def merge_basis(self, time_basis, wave_basis, band_emb, params):

        # Time Basis is B x T x N
        # Wave Basis is B x W x N
        # Band emb is B x T x W
        # Params is B x 1 each
        
        normalized_photometry = self.apply_band_filters(wave_basis.unsqueeze(1), band_emb.unsqueeze(-1)) # B x T x N

        if self.use_logspace: # WARNING: Don't use this, we are assuming the time-basis is already in logspace
            log_photometry = normalized_photometry + time_basis
            mean_log_photometry = torch.logsumexp(log_photometry, dim=-1) - np.log(basis.shape[-1])
            basis = torch.exp(mean_log_photometry.clamp(min=-20.0, max=20.0)) # B x T
        else:
            photometry = normalized_photometry * time_basis # (B, T, N)
            basis = torch.mean(photometry, dim=-1) * params['global_amplitude'] # B x T

        return basis

    def post_process(self, f):

        if self.logscale_output: # In theory this should work better with redshifts due to amplitude scaling
            #light_curve = (torch.sign(f)*torch.log10(1+torch.absolute(f)) - 0.5) 
            light_curve = (torch.special.xlog1py(torch.sign(f)*self.log10e, torch.absolute(f)) - 0.5)
        else:
            light_curve = (f - 0.5) 

        return light_curve

    def forward(self, z: torch.Tensor, t: torch.Tensor, band_idx: torch.Tensor, return_parameters: bool=False):
        """
        Args
        ----
        z        : (B, latent_dim)
        t        : (B, T, 1)
        band_idx : (B, T, 1)

        Returns
        -------
        out : (B, T, 1)  scaled flux
        """
        
        time = t.squeeze(-1)
        wavelength = self.lambda_grid.reshape(1, -1)

        params = self.get_parameters(z) # B x 1

        time_grid, wavelength_grid = self.get_temporal_spatial_grid(time, wavelength, params)

        time_basis, wave_basis = self.get_basis(time_grid, wavelength_grid, z) # (batch_size, seq_len, wavelength_len, 1 x num_basis)

        e_b = self.get_band_embedding(band_idx, return_log=self.use_logspace).squeeze(-1) # (B, T, W)

        basis = self.merge_basis(time_basis, wave_basis, e_b, params)

        f = self.post_process(basis).unsqueeze(-1) # (B, T, 1)

        if return_parameters:
            result = (f, params)
        else:
            result = f

        return result

