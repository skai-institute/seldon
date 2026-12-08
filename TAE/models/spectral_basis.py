import torch
from torch import nn
import math
from TAE.util import register_module

@register_module
class PositionalEncoding1D(nn.Module):

    def __init__(self, d_model, temperature=10000.0, dropout=0.0):

        super().__init__()
        self.d_model = d_model
        self.half_dim = d_model // 2
        self.temperature = temperature
        self.log_T = math.log(temperature)
        self.dropout = nn.Dropout(dropout)

    def forward(self, y, x=None): 
        # Assumes y is 3d (B x S x E)
        # or x is (B x S x 1)

        with torch.no_grad():
            if x is None:
                x = torch.arange(y.shape[-1], device=y.device, dtype=y.dtype)[None, :, None]
            frequency_grid = torch.exp(-self.log_T / self.d_model * torch.arange(0, self.d_model, 2, dtype=x.dtype, device=x.device))
        points = frequency_grid[None, None, :] * x # (B or 1 x S x E/2)
        pe = torch.cat([points.sin(), points.cos()], dim=-1)

        return self.dropout(y + pe)


@register_module
class ModuleProduct(nn.Module):

    def __init__(self, model_a, model_b):

        super().__init__()
        self.model_a = model_a
        self.model_b = model_b

    def forward(self, *args, **kwargs):

        return self.model_a(*args, **kwargs) * self.model_b(*args, **kwargs)

@register_module
class RotaryBasis(nn.Module):
    # Takes in coordinates, features, returns N basis components who sum to 1

    def __init__(self, model, num_features, d_model, temperature=10000.0, dropout=0.0, dim=-1):

        super().__init__()
        self.model = model
        self.input_proj = nn.Linear(num_features, d_model)
        self.pos_encoding = PositionalEncoding1D(d_model=d_model, temperature=temperature, dropout=dropout)
        self.softmax = nn.Softmax(dim=dim)

    def forward(self, coordinates, features):

        # Coordinates as B x S x 1
        # features are B x 1 x E

        input_proj = self.input_proj(features)
        input_proj_pos_encoded = self.pos_encoding(input_proj, x=coordinates)
        output_features = self.model(input_proj_pos_encoded)
        output_features_normed = self.softmax(output_features)

        return output_features_normed

@register_module
class ImpulseBasis(nn.Module):
    # Applies a single impulse of impulse_function
    # with a scale and offset set by model
    # Model *must* have an output size of 2
    

    def __init__(self, model, num_features, d_model, impulse_function=None):

        super().__init__()
        self.model = model
        self.d_model = d_model
        self.input_proj = nn.Linear(num_features, d_model)
        if impulse_function is None:
            impulse_function = lambda x, gamma, beta: torch.exp(-(x*gamma+beta)**2)
        self.impulse_function = impulse_function

    def forward(self, coordinates, features):
        # Coordinates as B x S x 1
        # features are B x 1 x E

        input_proj = self.input_proj(features)
        args = self.model(input_proj).unsqueeze(-2).unbind(-1) # 2 x (B x 1 x 1)
        return self.impulse_function(coordinates, *args) # B x S x 1


class StaticSpectrumBasis(nn.Module):
    """Creates sets of standard basis functions in wavelength and time and uses the latent variable for selection"""

    def __init__(self, partial_network, n_features=8, n_output=1, separable=False, sine_transform=False, **kwargs):

        super().__init__()

        self.n_features = n_features
        self.n_output = n_output
        self.separable = separable
        self.sine_transform = sine_transform
        self.neural_network = partial_network(n_features=self.n_features + 2, n_output=n_output, **kwargs)
        self.temporal_neural_network = partial_network(n_features=self.n_features + 2, n_output=n_output, **kwargs)
        self.selector_neural_network = partial_network(n_features=self.n_features + 2, n_output=n_output*2, **kwargs)
        assert self.separable
            

        self.wavelength_encoding = nn.Linear(1, self.n_features+2)
        self.latent_encoding = nn.Linear(self.n_features, self.n_features+2)
        self.time_encoding = nn.Linear(1, self.n_features+2)

        self.softmax = nn.Softmax(-1)
        


    def forward(self, time, wavelength, features):

        # Time: (* x seq_length x 1) or (* x 1)
        # Wavelength: (* x 1 x wavelength_length) or (* x 1)
        # Features: (* x n_features)
        # Typically * is batch_size x num_basis

        wavelength_shape = wavelength.shape
        time_shape = time.shape

        latent_encoding = self.latent_encoding(features[..., None, None, :]) # B, 1, 1, E -> B, 1, 1, F
        wavelength_encoding = self.wavelength_encoding(wavelength[..., None]) # B, 1, L, 1 -> B, 1, L, F
        if self.sine_transform:
            wavelength_encoding = torch.sin(wavelength_encoding) + wavelength_encoding
        time_encoding = self.time_encoding(time[..., None]) # B, S, 1, 1 -> B, S, 1, F

        selector = self.selector_neural_network(latent_encoding)
        time_selector, wave_selector = selector.reshape(*selector.shape[:-1], 2, -1).unbind(-2) # Each are B, 1, 1, n_output
        time_selector = self.softmax(time_selector)
        wave_selector = self.softmax(wave_selector)

        time_component = self.temporal_neural_network(time_encoding)
        wave_component = self.neural_network(wavelength_encoding)



        return self.neural_network(wavelength_encoding), self.temporal_neural_network(time_encoding)