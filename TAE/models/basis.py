'''
basis.py

Collection of alternative basis functions
for parametric basis decoders
'''

import torch
from torch import nn
import torch.nn.functional as F
import sys
from TAE.util import register_module

class ParametricTransform:

    transform_name = "MISSING"
    transform_type = "input"

    def __call__(self, input, parameter):
        
        return input

class RedshiftTransform(ParametricTransform):

    transform_name = "redshift"
    transform_type = "input"

    def __call__(self, input, parameter):

        return input / (1 + parameter)

class SquareRedshiftTransform(ParametricTransform):

    transform_name = "redshift"
    transform_type = "input"

    def __call__(self, input, parameter):

        return input / (1 + parameter)**2

class AmplitudeTransform(ParametricTransform):

    transform_name = "global_amplitude"
    transform_type = "output"

    def __call__(self, input, parameter):

        return input * parameter

class OffsetTransform(ParametricTransform):

    transform_name = "global_offset"
    transform_type = "input"

    def __call__(self, input, parameter):

        return input - parameter

class ChainTransform(ParametricTransform):

    transform_name = "chain"
    transform_type = "chain"

    def __init__(self, *transforms):

        super().__init__()
        self.transforms = transforms

    def __call__(self, input, parameters):

        out = self.transforms[0](input, parameter=parameters[0])
        for i in range(1, len(self.transforms)):
            out = self.transforms[i](out, parameter=parameters[i])
        return out

    def __iter__(self):

        return iter(self.transforms)

class ParameterModel(nn.Module):
    '''This class contains a name, a model, and a transformation

    name - str the name of the transformation
    model - nn.Module the model that will map some input to the parameter
    parametric_transforms - dict[str, ParametricTransform] a mapping between an input variable name 
        and a transform that should be applied to it
    
    It will act as a component to a ParametricBasisCollection
    '''

    def __init__(self, name: str, model: nn.Module, parametric_transforms: dict[str, ParametricTransform], num_inputs=1):

        super().__init__()
        self.name = name
        self.model = model
        self.num_inputs = num_inputs
        self.transforms = {key: ChainTransform(*[transform for transform in parametric_transforms[key]]) for key in parametric_transforms}

    def transform(self, input_variables: dict[str, torch.Tensor], parameter: torch.Tensor):

        input_variables_transformed = {}
        input_variables_transformed.update(input_variables)
        for key in set(input_variables) & set(self.transforms):
            input_variables_transformed[key] = self.input_transforms[key](input_variables_transformed[key])
        return input_variables_transformed

    def forward(self, z:torch.Tensor):

        return self.model(z)

class ParameterModelCollection(nn.Module):
    '''A Collection of Parameter Models

    Each Parameter model is applied to a set of inputs and functions

    Construction Example:

    pmc = ParameterModelCollection(
        ParameterModel(
            name="redshift",
            model=nn.Linear(1, 1),
            parametric_transforms={
                "time": ChainTransform(
                    RedshiftTransform(),
                    OffsetTransform(),
                ),
                "wavelength": RedshiftTransform(),
                "amplitude": SquareRedshiftTransform(),
            }
        ),
        ParameterModel(
            name="amplitude",
            model=nn.Sequential(nn.Linear(1, 2), nn.GELU(), nn.Linear(2, 1)),
            parametric_transforms={
                "function": AmplitudeTransform(),
            }
        )
    )

    Usage example:

    my_model = lambda time, wavelength, features: func(time, wavelength, features)


    '''

    def __init__(self, *parameter_models):

        super().__init__()
        self.models = nn.ModuleDict({model.name:model for model in parameter_models})
        self.dof = sum(model.num_inputs for model in self.models.values)

    def transform(self, function, input_variables: dict[str, torch.Tensor], parameters: dict[str, torch.Tensor], **function_kwargs):
        """
            function - nn.Module a function that takes in **input_variables and outputs a tensor
            input_variables - dict[str, Tensor] map between name of an input variable and its value
            parameters - dict[str, Tensor] map bewteen name of a parameter and its value
            function_kwargs - additional kwargs to pass to the function
        """

        outputs = {}
        outputs.update(input_variables) # The input variables we would like to transform
        outputs.update(parameters) # Allow parameters to also be transformed
        for key in self.models: # Update the input variables and parameters from the ordered dict keys (in order)
            outputs.update(self.models[key].transform(outputs, parameters[key]))
        transformed_inputs = {key: outputs[key] for key in input_variables}
        outputs['function'] = function(**transformed_inputs, **function_kwargs) # Evaluate the Function
        for key in self.models: # Apply any other transformations back to the function
            outputs.update(self.models[key].transform({'function': outputs['function']}, parameters[key]))
        return outputs

    def forward(self, z:torch.Tensor):
        outputs = {}
        count = 0
        for key in list(self.models)[::-1]:
            outputs[key] = self.models[key](z[..., count:count+self.models[key].num_inputs])
            count += self.models[key].num_inputs

        return outputs


class ParametricBasis(nn.Module):

    def __init__(self, model, parametric_transforms): # WARNING: Order Matters

        super().__init__()
        self.model = model
        self.parameter_names = [transform.transform_name for transform in parametric_transforms]
        self.parametric_transforms = parametric_transforms
        self.output_transforms = ChainTransform(*[transform for transform in parametric_transforms if transform.transform_type == 'output'])
        self.input_transforms = ChainTransform(*[transform for transform in parametric_transforms if transform.transform_type == 'input'])
        self.dof = len(self.parametric_transforms)

        self.input_parameter_names = [parameters[transform.transform_name] for transform in self.input_transforms]
        self.output_parameter_names = [parameters[transform.transform_name] for transform in self.output_transforms]

    # Think about the following:
    # Inputs could be a dictionary of independent variables
    # and Transforms could be tagged for inputs
    def transform(self, func, parameters, *inputs, **kwargs):

        input_parameters = {key:parameters[key] for key in self.input_parameter_names}
        output_parameters = {key:parameters[key] for key in self.output_parameter_names}

        return self.output_transforms(func(self.input_transforms(*inputs, parameters=input_parameters), **kwargs), output_parameters)

    def extract_parameters(self, parameters):

        named_parameters = dict(zip(self.parameter_names, parameters.unbind(-1)))
        return named_parameters

    def forward(self, z):

        return self.extract_parameters(self.model(z[..., :self.dof]))


class DoubleSigmoid(nn.Module):

    DOF = 5

    def __init__(self):

        super().__init__()

        self.sigmoid = nn.Sigmoid()

    def forward(self, t, amplitude, rise_rate, decline_rate, offset, width):

        rise = self.sigmoid((t - (offset - width/2))*rise_rate)
        fall = self.sigmoid(decline_rate*(t - (offset + width/2)))
        return amplitude * rise * (1 - fall)

@register_module
class DoubleSigmoid2(nn.Module):

    DOF = 5

    def __init__(self, *args, **kwargs):

        super().__init__()

        self.sigmoid = nn.Sigmoid()
        self.softplus = nn.Softplus()

    def forward(self, t, amplitude_, rise_rate_, decline_rate_, width_):


        amplitude = self.sigmoid(amplitude_)
        rise_rate = self.softplus(rise_rate_)
        decline_rate = self.softplus(decline_rate_)
        width = self.softplus(width_)

        rise = self.sigmoid((t - (-width/2))*rise_rate)
        fall = self.sigmoid(decline_rate*(t - (width/2)))
        return amplitude * rise * (1 - fall)


class DoubleExponential(nn.Module):
    # Some Notes
    # There is a swap degeneracy between a, b
    #   Should constrain a > b
    # a, b must be positive
    #   Should constrain a > 0, a > b > 0
    # Either use tanh or sigmoid to bound b for Lipshitz bounding
    # Function must not ever be negative, should set either ReLU constraint or some kind of soft-plus constraint

    DOF = 2

    def __init__(self, eps=1e-4):

        super().__init__()
        self.relu = nn.ReLU()
        self.softplus = nn.Softplus()
        self.sigmoid = nn.Sigmoid()
        self.eps = 1e-4

    def d_root(self, a, b):

        return torch.log(a/b)/(a - b)

    def func(self, t, a, b):

        return self.relu((torch.exp(-b*t) - torch.exp(-a*t)))
    
    def forward(self, t, a_unconstrained, b_unconstrained):

        a = self.softplus(a_unconstrained) + self.eps
        b = self.sigmoid(b_unconstrained)*(a - self.eps)
        t_max = self.d_root(a, b)
        #assert torch.all(torch.isfinite(a)), 'a'
        #assert torch.all(torch.isfinite(b)), 'b'
        #assert torch.all(t_max>0), f't_max a={a}, b={b}'
        #assert torch.all(self.func(t_max, a, b)>0), f'f(t_max) a={a}, b={b}'
        
        return self.func(t, a, b) / self.func(t_max, a, b)
    
class DoubleSigmoidBasis(nn.Module):

    def __init__(self):
        super().__init__()
        self.basis = DoubleSigmoid()

    def forward(self, t, parameters):

        weight, r1, r2, mu, width = parameters

        basis = self.basis(t, weight, r1, r2, mu, width)
        f = torch.mean(basis, dim=-1, keepdim=True)
        return f

class FourierActivation(nn.Module):

    def forward(self, x):

        return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)

class Sine(nn.Module):

    def forward(self, x):

        return torch.sin(x)

class Sinc(nn.Module):

    def forward(self, x):

        return torch.sinc(x)

class SIREN(nn.Module):

    def __init__(self, n_features=128, num_layers=1):

        super().__init__()
        self.n_features = n_features
        self.num_layers = num_layers

        self.net = nn.Sequential(*[nn.Sequential(nn.Linear(n_features, n_features), Sine()) for _ in range(num_layers)])

    def forward(self, x):

        return self.net(x)

class SCIREN(nn.Module):

    def __init__(self, n_features=128, num_layers=1):

        super().__init__()
        self.n_features = n_features
        self.num_layers = num_layers

        self.net = nn.Sequential(*[nn.Sequential(nn.Linear(n_features, n_features), Sinc()) for _ in range(num_layers)])

    def forward(self, x):

        return self.net(x)


class TimeBasis2(nn.Module):

    def __init__(self, partial_network, n_features, n_output=1, embedding_expansion=1, **kwargs):

        super().__init__()

        #self.basis = DoubleExponential()
        self.basis = DoubleSigmoid2()
        self.n_features = n_features
        self.n_output = n_output
        self.dof = self.basis.DOF
        self.embedding_expansion = embedding_expansion
        embedding_dim = (self.n_features + 2) * self.embedding_expansion

        self.neural_network = partial_network(n_features=embedding_dim, n_output=self.dof, **kwargs)
        self.weights_network = partial_network(n_features=embedding_dim, n_output=n_output, **kwargs)
        self.latent_encoding = nn.Linear(self.n_features, embedding_dim, bias=True)
        self.time_encoding = nn.Sequential(nn.Linear(1, embedding_dim), FourierActivation(), nn.Linear(embedding_dim*2, embedding_dim))
        self.softmax = nn.Softmax(-1)

    def forward(self, time, features):

        #assert torch.all(torch.isfinite(features)), 'features'
        #print(features.mean(), features.std(), file=sys.stderr)

        t = time[..., None] # B x S x 1 x 1
        latent_enc = self.latent_encoding(features[..., None, None, :]) # B x 1 x 1 x n_features -> emb_dim
        params = self.neural_network(latent_enc.clone())[..., None].unbind(-2)
        weights = self.softmax(self.weights_network(latent_enc.clone() + self.time_encoding(t.clone())))*self.n_output # B x S x 1 x N
        basis = self.basis(t, *params) # B x S x 1 x 1

        return basis * weights # B x S x 1 x N

class TimeBasis(nn.Module):

    def __init__(self, partial_network, n_features, n_output=1, embedding_expansion=1, **kwargs):

        super().__init__()

        self.basis = DoubleSigmoid()
        self.n_features = n_features
        self.n_output = n_output
        self.dof = self.basis.DOF
        self.embedding_expansion = embedding_expansion
        embedding_dim = (self.n_features + 2) * self.embedding_expansion

        self.neural_network = nn.ModuleList([partial_network(n_features=embedding_dim, n_output=n_output, **kwargs) for _ in range(self.dof)]) # Note: can make this faster by switching to n_output=dof*n_output and reshape to (..., n_output, dof) then unbind, does not work since n_output=n_heads
        #self.neural_network = partial_network(n_features=embedding_dim, n_output=n_output*self.dof, **kwargs)
        self.latent_encoding = nn.Linear(self.n_features, embedding_dim, bias=True)

        self.sigmoid = nn.Sigmoid()
        self.softplus = nn.Softplus()


    def forward(self, time, features):

        t = time[..., None] # B x S x 1 x 1
        latent_enc = self.latent_encoding(features[..., None, None, :]) # B x 1 x 1 x n_features -> emb_dim
        # WARNING: Commenting this block breaks SELDON!
        amplitude_, rise_rate_, decline_rate_, offset_, width_ = [nn(latent_enc.clone()) for nn in self.neural_network] # 5 (B x 1 x 1 x n_output)
        #amplitude_, rise_rate_, decline_rate_, offset_, width_ = torch.unflatten(self.neural_network(latent_enc), -1, (self.n_output, self.dof)).unbind(-1)

        amplitude = self.sigmoid(amplitude_)
        rise_rate = self.softplus(rise_rate_)
        decline_rate = self.softplus(decline_rate_)
        offset = offset_ - torch.mean(offset_, dim=(-1,), keepdims=True)
        width = self.softplus(width_)

        basis = self.basis(t, amplitude, rise_rate, decline_rate, offset, width)

        return basis



class WavelengthSpectrumBasis(nn.Module):
    '''Like the spectrum basis but only the wavelength dependent part'''
    def __init__(self, partial_network, n_features=8, n_output=1, embed_freqs=False, embedding_expansion=1, **kwargs):

        super().__init__()

        self.n_features = n_features
        self.n_output = n_output
        self.embedding_expansion = embedding_expansion
        self.embed_freqs = embed_freqs
        embedding_dim = (self.n_features + 2) * self.embedding_expansion
        self.neural_network = partial_network(n_features=embedding_dim, n_output=n_output, **kwargs)

        self.wavelength_encoding = nn.Sequential(nn.Linear(1, embedding_dim), FourierActivation(), nn.Linear(embedding_dim*2, embedding_dim))

        self.latent_encoding = nn.Linear(self.n_features, embedding_dim, bias=False)


    def forward(self, wavelength, features):

        # wavelength: N x * x 1
        # features: N x n_features
        if self.embed_freqs:
            wave = 1/wavelength[..., None]
        else:
            wave = wavelength[..., None]
        latent = features[..., None, None, :]

        return self.neural_network(self.wavelength_encoding(wave)+self.latent_encoding(latent))


class SpectrumBasis2(nn.Module):

    def __init__(self, partial_network, n_features=8, n_output=1, separable=False, sine_transform=False, time_impulse_first=False, embed_freqs=False, embedding_expansion=1, use_modular_basis=False, **kwargs):

        super().__init__()

        self.n_features = n_features
        self.n_output = n_output
        self.separable = separable
        self.sine_transform = sine_transform
        self.time_impulse_first = time_impulse_first
        self.embedding_expansion = embedding_expansion
        self.embed_freqs = embed_freqs
        self.use_modular_basis = use_modular_basis

        if self.use_modular_basis:
            self.wave_basis = WavelengthSpectrumBasis(partial_network, n_features=n_features, n_output=n_output, embed_freqs=embed_freqs, embedding_expansion=embedding_expansion, **kwargs)
            self.time_basis = TimeBasis2(partial_network, n_features=n_features, n_output=n_output, embedding_expansion=embedding_expansion, **kwargs)

        else:
            embedding_dim = (self.n_features + 2) * self.embedding_expansion
            self.neural_network = partial_network(n_features=embedding_dim, n_output=n_output, **kwargs)
            if self.separable:
                self.temporal_neural_network = partial_network(n_features=embedding_dim, n_output=n_output, **kwargs)

            self.wavelength_encoding = nn.Linear(1, embedding_dim)
            if self.sine_transform:
                self.wavelength_encoding2 = nn.Linear(1, embedding_dim) # NOTE: SOME MODELS NEED THIS SET!
                #self.wavelength_encoding2 = nn.Identity()
            self.latent_encoding = nn.Linear(self.n_features, embedding_dim, bias=False)
            self.time_encoding = nn.Linear(1, embedding_dim, bias=False)
        


    def forward(self, time, wavelength, features):

        # Time: (* x seq_length x 1) or (* x 1)
        # Wavelength: (* x 1 x wavelength_length) or (* x 1)
        # Features: (* x n_features)
        # Typically * is batch_size x num_basis

        if self.use_modular_basis:
            return self.wave_basis(wavelength, features.clone()), self.time_basis(time, features.clone())

        wavelength_shape = wavelength.shape
        time_shape = time.shape
        if not self.separable:
            w_enc = self.wavelength_encoding(1/wavelength[..., None] if self.embed_freqs else wavelength[..., None])
            time_enc = self.time_encoding(time[..., None])
            if self.time_impulse_first:
                time_enc = F.sigmoid(time_enc) + (1 - F.sigmoid(time_enc))
            if self.sine_transform:
                w_enc = torch.sin(w_enc) + self.wavelength_encoding2(wavelength[..., None])
            input_encoding = w_enc + time_enc + self.latent_encoding(features[..., None, None, :])
            return self.neural_network(input_encoding), None
        else:
            w_enc = self.wavelength_encoding(1/wavelength[..., None] if self.embed_freqs else wavelength[..., None])
            time_enc = self.time_encoding(time[..., None])
            if self.time_impulse_first:
                time_enc = F.sigmoid(time_enc) + (1 - F.sigmoid(time_enc))
            if self.sine_transform:
                # Removed ading back wavelength scale
                w_enc = torch.sin(w_enc) + self.wavelength_encoding2(wavelength[..., None])
            wavelength_encoding = w_enc + self.latent_encoding(features[..., None, None, :])
            time_encoding = time_enc + self.latent_encoding(features[..., None, None, :])
            return self.neural_network(wavelength_encoding), self.temporal_neural_network(time_encoding)



class SpectrumBasis(nn.Module):

    def __init__(self, partial_network, n_features=8, n_output=1, separable=False, sine_transform=False, time_impulse_first=False, embed_freqs=False, embedding_expansion=1, use_modular_basis=False, **kwargs):

        super().__init__()

        self.n_features = n_features
        self.n_output = n_output
        self.separable = separable
        self.sine_transform = sine_transform
        self.time_impulse_first = time_impulse_first
        self.embedding_expansion = embedding_expansion
        self.embed_freqs = embed_freqs
        self.use_modular_basis = use_modular_basis

        if self.use_modular_basis:
            self.wave_basis = WavelengthSpectrumBasis(partial_network, n_features=n_features, n_output=n_output, embed_freqs=embed_freqs, embedding_expansion=embedding_expansion, **kwargs)
            self.time_basis = TimeBasis(partial_network, n_features=n_features, n_output=n_output, embedding_expansion=embedding_expansion, **kwargs)

        else:
            embedding_dim = (self.n_features + 2) * self.embedding_expansion
            self.neural_network = partial_network(n_features=embedding_dim, n_output=n_output, **kwargs)
            if self.separable:
                self.temporal_neural_network = partial_network(n_features=embedding_dim, n_output=n_output, **kwargs)

            self.wavelength_encoding = nn.Linear(1, embedding_dim)
            if self.sine_transform:
                self.wavelength_encoding2 = nn.Linear(1, embedding_dim) # NOTE: SOME MODELS NEED THIS SET!
                #self.wavelength_encoding2 = nn.Identity()
            self.latent_encoding = nn.Linear(self.n_features, embedding_dim, bias=False)
            self.time_encoding = nn.Linear(1, embedding_dim, bias=False)
        


    def forward(self, time, wavelength, features):

        # Time: (* x seq_length x 1) or (* x 1)
        # Wavelength: (* x 1 x wavelength_length) or (* x 1)
        # Features: (* x n_features)
        # Typically * is batch_size x num_basis

        if self.use_modular_basis:
            return self.wave_basis(wavelength, features.clone()), self.time_basis(time, features.clone())

        wavelength_shape = wavelength.shape
        time_shape = time.shape
        if not self.separable:
            w_enc = self.wavelength_encoding(1/wavelength[..., None] if self.embed_freqs else wavelength[..., None])
            time_enc = self.time_encoding(time[..., None])
            if self.time_impulse_first:
                time_enc = F.sigmoid(time_enc) + (1 - F.sigmoid(time_enc))
            if self.sine_transform:
                w_enc = torch.sin(w_enc) + self.wavelength_encoding2(wavelength[..., None])
            input_encoding = w_enc + time_enc + self.latent_encoding(features[..., None, None, :])
            return self.neural_network(input_encoding), None
        else:
            w_enc = self.wavelength_encoding(1/wavelength[..., None] if self.embed_freqs else wavelength[..., None])
            time_enc = self.time_encoding(time[..., None])
            if self.time_impulse_first:
                time_enc = F.sigmoid(time_enc) + (1 - F.sigmoid(time_enc))
            if self.sine_transform:
                # Removed ading back wavelength scale
                w_enc = torch.sin(w_enc) + self.wavelength_encoding2(wavelength[..., None])
            wavelength_encoding = w_enc + self.latent_encoding(features[..., None, None, :])
            time_encoding = time_enc + self.latent_encoding(features[..., None, None, :])
            return self.neural_network(wavelength_encoding), self.temporal_neural_network(time_encoding)


class FullSpectrumBasis(nn.Module):
    '''Like the spectrum basis but the partial network acts on the entire wavelength vector
    rather than on specific points'''

    def __init__(self, partial_network, latent_dim=8, wavelength_dim=100, n_output=1, **kwargs):

        super().__init__()

        self.n_features = wavelength_dim * n_output
        self.wavelength_dim = wavelength_dim
        self.n_basis = n_output
        self.n_output = n_output * wavelength_dim
        self.neural_network = partial_network(n_features=self.n_features, n_output=self.n_output, **kwargs)
        self.wavelength_encoding = nn.Linear(wavelength_dim, self.n_features)
        self.latent_encoding = nn.Linear(latent_dim, self.n_features, bias=False)
        self.time_encoding = nn.Linear(1, self.n_features, bias=False)


    def forward(self, time, wavelength, features):

        # Time: (* x seq_length x 1)
        # Wavelength: (* x 1 x wavelength_length)
        # Features: (* x n_features)
        # Typically * is batch_size 

        input_encoding = self.wavelength_encoding(wavelength) + self.latent_encoding(features[..., None, :]) + self.time_encoding(time)
        return self.neural_network(input_encoding).reshape(*input_encoding.shape[:-1], self.wavelength_dim, self.n_basis), None # (* x seq_len x wavelength_dim x n_basis)

