import typing

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from TAE.util import register_module, map_transmission_filters
from TAE.datasets.utils import BAND_IDX_MAP
from TAE.models.embeddings import LinearTimeEmbedding, FPEmbedding, PlotterEmbedding, PositionalEncoding
from TAE.models.ModelNN import ResNet, Partial, ResidualConnection
from TAE.models.neuralode import RNNODEEncoder, ODEDecoder
from TAE.models.deepset import SimpleDeepSet
from copy import deepcopy

from torch.nn.attention.bias import causal_upper_left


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

class RopeAttention(nn.Module):

    def __init__(self, d_model, num_heads, dropout=0.0, temperature=5000):

        super().__init__()
        self.d_model = d_model
        self.half_dim = d_model // 2
        self.num_heads = num_heads
        self.head_dim = self.d_model // self.num_heads
        self.dropout = dropout
        self.temperature = temperature
        self.log_T = np.log(temperature)

        thetas = torch.exp(-self.log_T / self.d_model * torch.arange(0, self.d_model, 2))
        self.register_buffer("thetas", thetas)

        self.qkv_ = nn.Linear(d_model, 3*d_model)

    def get_terms(self, t):

        with torch.no_grad():
            cos_terms = torch.zeros((*t.shape, self.d_model), device=t.device) # B x S x d_model
            cos_terms[:, :, ::2] = torch.cos(t.unsqueeze(-1)*self.thetas.reshape(1, 1, -1))
            cos_terms[:, :, 1::2] = torch.cos(t.unsqueeze(-1)*self.thetas.reshape(1, 1, -1))

            sin_terms = torch.zeros((*t.shape, self.d_model), device=t.device)
            sin_terms[:, :, ::2] = -torch.sin(t.unsqueeze(-1)*self.thetas.reshape(1, 1, -1))
            sin_terms[:, :, 1::2] = torch.sin(t.unsqueeze(-1)*self.thetas.reshape(1, 1, -1))

        return cos_terms, sin_terms

    #@torch.compiler.disable
    def apply_terms(self, x, cos_terms, sin_terms):

        *lead, e = x.shape
        x1, x2 = x.reshape(*lead, self.half_dim, 2).unbind(-1)
        x_flipped = torch.stack([x2, x1], dim=-1)
        return x_flipped.reshape(*lead, e) * sin_terms.reshape(*lead, e) + x*cos_terms.reshape(*lead, e)


    def get_R_theta(self, t):
        # For the efficient implimentation:
        # a = torch.arange(8)
        # (torch.flip(a.reshape(4,2), dims=(-1,))*torch.tensor([[-1.0, 1.0]]).reshape(-1)
        # Or use the sin vector for the sign
        # Gives the sin component


        with torch.no_grad():
            cos_terms = torch.zeros((*t.shape, self.d_model), device=t.device) # B x S x d_model
            cos_terms[:, :, ::2] = torch.cos(t.unsqueeze(-1)*self.thetas.reshape(1, 1, -1))
            cos_terms[:, :, 1::2] = torch.cos(t.unsqueeze(-1)*self.thetas.reshape(1, 1, -1))

            minus_sin_terms = torch.zeros((*t.shape, self.d_model), device=t.device)
            sin_terms = torch.zeros((*t.shape, self.d_model), device=t.device)

            minus_sin_terms[:, :, ::2] = -torch.sin(t.unsqueeze(-1)*self.thetas.reshape(1, 1, -1))
            sin_terms[:, :, 1::2] = torch.sin(t.unsqueeze(-1)*self.thetas.reshape(1, 1, -1))

            R = torch.diag_embed(cos_terms) + torch.diag_embed(sin_terms[:, :, 1:], offset=-1) + torch.diag_embed(minus_sin_terms[:, :, :-1], offset=1)
            # B x S x E x E
        
        return R

    def qkv(self, x, t):

        b, s, e = x.shape
        #R = self.get_R_theta(t).reshape(b*s, e, e) # (B x S) x E x E
        q, k, v = self.qkv_(x.reshape(b*s, e)).chunk(3, dim=-1) # 3 (B x S) x E

        cos_terms, sin_terms = self.get_terms(t)
        q_r = self.apply_terms(q, cos_terms, sin_terms)
        k_r = self.apply_terms(k, cos_terms, sin_terms)

        #q_r, k_r = torch.bmm(R, torch.stack([q, k], dim=-1)).unbind(-1) # 2 (B x S) x E
        return torch.stack([q_r, k_r, v], dim=-1).reshape(b, s, 3*e)

    def forward(self, x, t, mask=None, *args, **kwargs):
        # x: B x S x E
        # t: B x S
        # mask: B x S

        b, s, e = x.shape

        q, k, v = (
            self.qkv(x, t)
            .reshape(
                b,
                s,
                3,
                self.num_heads,
                self.head_dim,
            )
            .permute(2, 0, 3, 1, 4) # B x H x S x dH
        ).unbind(0)

        with torch.no_grad():
            #attn_mask = torch.zeros((b, s, s), dtype=x.dtype, device=x.device)
            #attn_mask.masked_fill_((mask[:, None, :] & mask[:, :, None]).logical_not(), float("-inf"))
            #attn_mask = attn_mask.reshape(b, 1, s, s) # B x H x S x S
            attn_mask = torch.zeros((b, 1, 1, s), dtype=x.dtype, device=x.device)
            attn_mask.masked_fill_(mask[:, None, None, :].logical_not(), float("-inf"))
            attn_mask = attn_mask.expand(b, 1, s, s)

        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0).transpose(1, 2).reshape(b, s, e)


class RopeTransformerBlock(nn.Module):


    def __init__(self, d_model, dim_feedforward, num_heads=1, dropout=0.0, **kwargs):
        super().__init__()
        self.d_model = d_model
        self.dim_feedforward = dim_feedforward
        self.num_heads = num_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )

        self.attention = RopeAttention(d_model=d_model, num_heads=num_heads, dropout=dropout, **kwargs)
        

    def forward(self, x, t, mask, args=None):

        x1 = self.attention(self.norm1(x), t, mask) + x
        x2 = self.ff(x1) + x1
        return x2

@register_module
class RopeSetTransformer(nn.Module):


    def __init__(self, d_model, dim_feedforward, num_layers, num_heads=1, dropout=0.0, **kwargs):
        super().__init__()
        self.num_layers = num_layers
        self.ode_solver = None
        self.hidden_size = d_model
        self.transformer_layers = nn.ModuleList(
            [
                RopeTransformerBlock(d_model, dim_feedforward, num_heads, dropout, **kwargs)
            for _ in range(num_layers)]
        )
        #self.compile(mode='max-autotune')

    def rnn(*args, **kwargs):

        return self(*args, **kwargs)

    def forward(self, x, t, mask, args=None):

        x = x * mask[:, :, None]
        t = t * mask
        for layer in self.transformer_layers:
            x = layer(x, t, mask)
        return x, torch.sum(x * mask[:, :, None], dim=-2)/torch.sum(mask[:, :, None], dim=-2).clamp_min(1.0)


class BaseEncoder(nn.Module):
    """Base encoder specifying minimal init protocol."""

    def __init__(self, observation_dim: int) -> None:
        super().__init__()
        self.observation_dim = observation_dim

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs


@register_module
class AttentiveLightCurveEmbedding(nn.Module):
    '''Module that performs the embedding for the dependent variables in a time-series'''

    def __init__(self, 
                 input_dim: int = 1,
                 output_dim: int = 128,
                 num_bands: int = 6,
                 band_emb_dim: int = 2,
                 embed_flux_error=False,
                 embed_meta_data=False,
                 embed_time=False,
                 dropout: float = 0.0,
                 scale_embedding_grad_by_freq: bool = False,
                 activation: typing.Union[str, None] = None,
                 band_embedding_files = None,
                 norm= True # Unused
                 ):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_bands = num_bands
        self.band_emb_dim = band_emb_dim
        self.embed_flux_error = embed_flux_error
        self.embed_meta_data = embed_meta_data
        self.embed_time = embed_time
        self.dropout = nn.Dropout(dropout)
        self.scale_embedding_grad_by_freq = scale_embedding_grad_by_freq
        self.activation = getattr(nn, activation) if activation is not None else activation

        if self.embed_meta_data and not self.embed_flux_error:
            self.embed_meta_data = False
            import sys
            print("WARNING: embed_meta_data is True but embed_flux_error is False, will not perform any embedding", file=sys.stderr)

        self.band_embedding_files = band_embedding_files
        if self.band_embedding_files is not None:
            lambda_grid, filters = map_transmission_filters(self.band_embedding_files, n_points=band_emb_dim)
            band_idx = [BAND_IDX_MAP[key] for key in filters]
            throughput = np.vstack(list(filters.values())).astype(np.float32)
            throughput = torch.tensor(throughput[np.argsort(band_idx)], requires_grad=False)
            self.band_emb = nn.Embedding.from_pretrained(throughput, freeze=True)
            self.num_bands = len(filters)
            self.band_emb_dim = len(lambda_grid)

        else:

            self.band_emb = nn.Embedding(self.num_bands, self.band_emb_dim, scale_grad_by_freq=scale_embedding_grad_by_freq)
            lambda_grid = torch.linspace(0.1, 2.0, self.band_emb_dim, requires_grad=False)[None, None, :, None]
        self.register_buffer("lambda_grid", torch.from_numpy(lambda_grid))


        emb_inputs = self.input_dim
        if self.embed_meta_data:
            self.detection_embedding = nn.Embedding(2, 2)
            emb_inputs += 2
        if self.embed_flux_error:
            self.flux_error_embedding = FPEmbedding(1, self.input_dim)
            emb_inputs += input_dim
        if self.embed_time:
            self.time_embedding = FPEmbedding(1, self.input_dim)
            emb_inputs += input_dim
        self.flux_embedding = FPEmbedding(1, self.input_dim)
        if self.activation is None:
            self.to_hidden_dim = nn.Sequential(nn.Linear(emb_inputs, self.output_dim), self.dropout)
            self.band_to_hidden_dim = nn.Sequential(nn.Linear(2, self.output_dim), self.dropout)
        else:
            self.to_hidden_dim = nn.Sequential(nn.Linear(emb_inputs, self.output_dim), self.activation(), self.dropout)
            self.band_to_hidden_dim = nn.Sequential(nn.Linear(2, self.output_dim), self.activation(), self.dropout)

        self.mht = nn.MultiheadAttention(1, num_heads=1, kdim=self.output_dim, vdim=self.output_dim, batch_first=True, dropout=dropout, add_bias_kv=True)

    @torch.jit.export
    def forward(self, flux, flux_error, band_idx, detection_flag=None, time=None):
        '''
        x : (B, S, K)
            K = 0: time
            K = 1: flux
            K = 2: flux error
            K = 3: Detection Flag
            K = 
        '''

        e_b = self.band_emb(band_idx.squeeze(2))
        emb = self.flux_embedding(flux)

        if self.embed_flux_error:
            e_e = self.flux_error_embedding(flux_error)
            emb = torch.cat([emb, e_e], dim=-1)

        if self.embed_meta_data:
            e_d = self.detection_embedding(detection_flag)
            emb = torch.cat([emb, e_d], dim=-1)

        if self.embed_time:
            e_t = self.time_embedding(time)
            emb = torch.cat([emb, e_t], dim=-1)

        #x = torch.cat([emb, e_b], dim=-1)
        x = self.to_hidden_dim(emb)[:, :, :, None] # B, S, K, 1
        b, s, k, _ = x.shape

        transmission = self.band_to_hidden_dim(torch.cat([self.lambda_grid, e_b[..., None]], dim=-1)) # #B, S, K2, 2
        embedding = self.mht(
            x.reshape(b*s, k, 1), 
            transmission.reshape(b*s, -1, 2), 
            transmission.reshape(b*s, -1, 2),
            need_weights=False)[0].reshape(b, s, k)

        return embedding


class Permute(nn.Module):

    def __init__(self, *dims):

        super().__init__()
        self.dims = dims

    def forward(self, x):

        return torch.permute(x, self.dims)

@register_module
class FiLMConvEmbedding(nn.Module):
    r'''
    Module creates embedding over
    RF = T_b \lambda * f
    RS = T_b \lambda * S/N
    L = \lambda
    P = PosEncoding(\lambda)

    IMAGE = conv(cat(RF, RS, L, P), 1)
    BLOCK = conv(activation(conv(norm(conv(x))))) + x
    FILM = IMAGE * gamma + beta
    gamma, beta = MLP(metadata)

    out = Pool(BLOCKS(FILM(BLOCKS(IMAGE), metadata)))
    '''

    def __init__(
        self, 
        flux_embedding,
        aggregator_module,
        flux_error_embedding=None,
        meta_data_embedding=None,
        time_embedding=None,
        band_embedding=None,
        mode='cat',
        output_dim=128,
        ):

        super().__init__()

        self.output_dim = output_dim
        self.flux_embedding = flux_embedding
        self.flux_error_embedding = flux_error_embedding
        self.meta_data_embedding = meta_data_embedding
        self.time_embedding = time_embedding
        self.band_embedding = band_embedding
        self.aggregator_module = aggregator_module

        self.embed_time = self.time_embedding is not None # Legacy Support
        self.embed_meta_data = self.meta_data_embedding is not None # Legacy Support

        self.stem = nn.Conv1d(3, output_dim, 1)
        block = ResidualConnection(
            nn.Sequential(
                nn.Conv1d(output_dim, output_dim, 7, groups=output_dim, padding='same'),
                Permute(0, -1, -2),
                nn.LayerNorm(output_dim),
                Permute(0, -1, -2),
                nn.Conv1d(output_dim, 3*output_dim, 1),
                nn.GELU(),
                nn.Conv1d(output_dim*3, output_dim, 1)
            )
        )

        self.f1 = nn.Sequential(*[deepcopy(block) for _ in range(2)])
        self.f2 = nn.Sequential(*[deepcopy(block) for _ in range(2)])
        self.FiLM = nn.Sequential(
            nn.Linear(output_dim, 2*output_dim),
            nn.GELU(),
            nn.Linear(output_dim*2, 2*output_dim),
            nn.GELU(),
            nn.Linear(2*output_dim, 2*output_dim)
        )
        
    def compute_R(self, band_idx):
        # band_idx: B, T, 1
        T = self.band_embedding.emb(band_idx.squeeze(-1)) # B, T, E

        # lambda_grid is 1 x 1 x E
        R = self.band_embedding.lambda_grid * T
        return torch.log(1 + R / R.sum(-1, keepdim=True)) # Normalize it because amp does not matter


    def forward(self, flux, flux_error=None, band_idx=None, detection_flag=None, time=None):
        # Everything is B x T x 1
        b, s, _ = flux.shape
        R = self.compute_R(band_idx)
        RF = flux + R
        RS = (RF - flux_error)
        L = self.band_embedding.lambda_grid.expand(b, s, -1)
        img = torch.stack([RF, RS, L], dim=-2) # B, S, 3, E
        *lead, E, S_L = img.shape 
        image = img.reshape(-1, E, S_L)
        first_pass = self.f1(self.stem(image)) # B*S, output_dim, E
        md_emb = self.meta_data_embedding(detection_flag.reshape(b*s)) # B*S, 2*output_dim
        #import sys
        #print(self.FiLM(md_emb).shape, file=sys.stderr)
        gamma, beta = self.FiLM(md_emb)[:, :, None].chunk(2, dim=-2) # 2 B*S x output_dim x 1
        second_pass = self.f2(first_pass * (1 + gamma) + beta)
        pool = torch.mean(second_pass, dim=-1).reshape(b, s, -1) # B x S x output_dim
        return self.aggregator_module(pool)



@register_module
class ModularLightCurveEmbedding(nn.Module):
    '''and embedding class that you can provide individual modules to.
    This class is more flexible but relies upon the user to correctly configure it
    
    '''
    def __init__(
        self, 
        flux_embedding, 
        aggregator_module,
        flux_error_embedding=None,
        meta_data_embedding=None,
        time_embedding=None,
        band_embedding=None,
        mode='cat',
        output_dim=128,
        ):

        super().__init__()

        assert mode in (
            'cat', 'add'
        )
        self.output_dim = output_dim

        self.flux_embedding = flux_embedding
        self.flux_error_embedding = flux_error_embedding
        self.meta_data_embedding = meta_data_embedding
        self.time_embedding = time_embedding
        self.band_embedding = band_embedding

        self.embed_time = self.time_embedding is not None # Legacy Support
        self.embed_meta_data = self.meta_data_embedding is not None # Legacy Support

        self.aggregator_module = aggregator_module
        
        self.mode = mode

    @torch.jit.export
    def forward(self, flux, flux_error=None, band_idx=None, detection_flag=None, time=None):
        # all inputs assumed to be of shape (B, S, *)

        f_emb = self.flux_embedding(flux)
        f_err_emb = self.flux_error_embedding(flux_error) if self.flux_error_embedding is not None else 0
        md_emb = self.meta_data_embedding(detection_flag) if self.meta_data_embedding is not None else 0
        t_emb = self.time_embedding(time) if self.time_embedding is not None else 0
        b_emb = self.band_embedding(band_idx.squeeze(2)) if self.band_embedding is not None else 0

        if self.mode == 'cat':
            base_emb = torch.cat([emb for emb in [f_emb, f_err_emb, md_emb, t_emb, b_emb] if isinstance(emb, torch.Tensor)], dim=-1)
        else:
            base_emb = f_emb + f_err_emb + md_emb + t_emb + b_emb

        return self.aggregator_module(base_emb)


register_module(nn.Identity)
@register_module
class ModularSELDONLightCurveEmbedding(nn.Module):
    '''and embedding class that you can provide individual modules to.
    This class is more flexible but relies upon the user to correctly configure it
    # Note: use nn.Identity to pass through
    
    '''
    def __init__(
        self, 
        flux_embedding, 
        aggregator_module=None,
        flux_error_embedding=None,
        meta_data_embedding=None,
        time_embedding=None,
        band_embedding=None,
        mode='cat',
        output_dim=128,
        ):

        super().__init__()

        assert mode in (
            'cat', 'add'
        )
        self.output_dim = output_dim

        self.flux_embedding = flux_embedding
        self.flux_error_embedding = flux_error_embedding
        self.meta_data_embedding = meta_data_embedding
        self.time_embedding = time_embedding
        self.band_embedding = band_embedding
        self.aggregator_module = aggregator_module

        self.embed_time = self.time_embedding is not None # Legacy Support
        self.embed_meta_data = self.meta_data_embedding is not None # Legacy Support


    @torch.jit.export
    def forward(self, flux, flux_error=None, band_idx=None, detection_flag=None, time=None):
        # all inputs assumed to be of shape (B, S, *)

        f_emb = self.flux_embedding(flux)
        f_err_emb = self.flux_error_embedding(flux_error) if self.flux_error_embedding is not None else 0
        md_emb = self.meta_data_embedding(detection_flag) if self.meta_data_embedding is not None else 0
        t_emb = self.time_embedding(time) if self.time_embedding is not None else 0
        b_emb = self.band_embedding(band_idx) if self.band_embedding is not None else 0

        base_emb = torch.cat([emb for emb in [f_emb, f_err_emb, md_emb, t_emb, b_emb] if isinstance(emb, torch.Tensor)], dim=-1)

        if self.aggregator_module is not None:
            return self.aggregator_module(base_emb)
        return base_emb

NUM_BANDS = 6  # keep the same constants you use elsewhere
BAND_EMB_DIM = 2

@register_module
class LightCurveEmbedding(nn.Module):
    '''Module that performs the embedding for the dependent variables in a time-series'''

    def __init__(self, 
                 input_dim: int = 1,
                 output_dim: int = 128,
                 num_bands: int = 6,
                 band_emb_dim: int = 2,
                 embed_flux_error=False,
                 embed_meta_data=False,
                 embed_time=False,
                 dropout: float = 0.0,
                 scale_embedding_grad_by_freq: bool = False,
                 activation: typing.Union[str, None] = None,
                 band_embedding_files = None,
                 norm = False,
                 ):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_bands = num_bands
        self.band_emb_dim = band_emb_dim
        self.embed_flux_error = embed_flux_error
        self.embed_meta_data = embed_meta_data
        self.embed_time = embed_time
        self.dropout = nn.Dropout(dropout)
        self.scale_embedding_grad_by_freq = scale_embedding_grad_by_freq
        self.activation = getattr(nn, activation) if activation is not None else activation
        self.norm = norm

        if self.embed_meta_data and not self.embed_flux_error:
            self.embed_meta_data = False
            import sys
            print("WARNING: embed_meta_data is True but embed_flux_error is False, will not perform any embedding", file=sys.stderr)

        self.band_embedding_files = band_embedding_files
        if self.band_embedding_files is not None:
            lambda_grid, filters = map_transmission_filters(self.band_embedding_files, n_points=band_emb_dim)
            band_idx = [BAND_IDX_MAP[key] for key in filters]
            throughput = np.vstack(list(filters.values())).astype(np.float32)
            throughput = torch.tensor(throughput[np.argsort(band_idx)], requires_grad=False)
            self.band_emb = nn.Embedding.from_pretrained(throughput, freeze=True)
            self.num_bands = len(filters)
            self.band_emb_dim = len(lambda_grid)

        else:

            self.band_emb = nn.Embedding(self.num_bands, self.band_emb_dim, scale_grad_by_freq=scale_embedding_grad_by_freq)
        emb_inputs = self.input_dim + self.band_emb_dim
        if self.embed_meta_data:
            self.detection_embedding = nn.Embedding(2, 2)
            emb_inputs += 2
        if self.embed_flux_error:
            self.flux_error_embedding = FPEmbedding(1, self.input_dim, dropout=0.0)
            emb_inputs += input_dim
        if self.embed_time:
            self.time_embedding = FPEmbedding(1, self.input_dim, dropout=0.0)
            emb_inputs += input_dim
        self.flux_embedding = FPEmbedding(1, self.input_dim, dropout=0.0)
        if norm:
            self.layer_norm = nn.LayerNorm(self.output_dim)
        if self.activation is None:
            if norm:
                self.to_hidden_dim = nn.Sequential(nn.Linear(emb_inputs, self.output_dim), self.layer_norm, self.dropout)
            else:
                self.to_hidden_dim = nn.Sequential(nn.Linear(emb_inputs, self.output_dim), self.dropout)
        else:
            if norm:
                self.to_hidden_dim = nn.Sequential(nn.Linear(emb_inputs, self.output_dim), self.layer_norm, self.activation(), self.dropout)
            else:
                self.to_hidden_dim = nn.Sequential(nn.Linear(emb_inputs, self.output_dim), self.activation(), self.dropout)

        
    @torch.jit.export
    def forward(self, flux, flux_error, band_idx, detection_flag=None, time=None):
        '''
        x : (B, S, K)
            K = 0: time
            K = 1: flux
            K = 2: flux error
            K = 3: Detection Flag
            K = 
        '''

        e_b = self.band_emb(band_idx.squeeze(2))
        emb = self.flux_embedding(flux)

        if self.embed_flux_error:
            e_e = self.flux_error_embedding(flux_error)
            emb = torch.cat([emb, e_e], dim=-1)

        if self.embed_meta_data:
            e_d = self.detection_embedding(detection_flag)
            emb = torch.cat([emb, e_d], dim=-1)

        if self.embed_time:
            e_t = self.time_embedding(time)
            emb = torch.cat([emb, e_t], dim=-1)

        x = torch.cat([emb, e_b], dim=-1)
        x = self.to_hidden_dim(x)

        return x


@register_module
class SELDONEncoder(nn.Module):
    """
    GRU-based encoder for single-band supernova light curves.
    Encodes [time, normalized flux] sequences into latent vector z.

    V2 has a simplified, but more explicit, interface

    Encoder classes **MUST** have a hidden_dim attribute for proper autoencoder gluing
    """

    def __init__(self, 
                 rnn,
                 ):
        """
        Args:
            input_dim: number of input features (e.g., time + normalized flux + dummy 1)
            hidden_dim: hidden size of GRU
            latent_dim: dimension of latent z vector
        """
        # NEEDS TO BE BAND AWARE!
        super().__init__()
        self.rnn = rnn

        #self.compile(mode='max-autotune-no-cudagraphs')


    #@torch.jit.export
    def forward(self, x, t, mask, return_sequence=False, args=None):
        """
        Args:
            x: (B, T, input_dim) input sequence

        Returns:
            h_t: (B, input_dim) final hidden state
            h_s: (B, T, input_dim) hidden state sequence
        """
        
        h_s, h_n = self.rnn(x, t, mask, args=args)

        return h_n, h_s if return_sequence else None
    
@register_module
class RecurrentODEEncoderV2(nn.Module):
    """
    GRU-based encoder for single-band supernova light curves.
    Encodes [time, normalized flux] sequences into latent vector z.

    V2 has a simplified, but more explicit, interface

    Encoder classes **MUST** have a hidden_dim attribute for proper autoencoder gluing
    """

    def __init__(self, 
                 embedder,
                 rnn,
                 aggregator=None, # Run forward ODE and aggregate with a sequence to embedding network
                 output_network=None, # Run output of aggregator or final hidden state and run a network on it
                 t_max: float=1.0, 
                 N_points: float=50,  
                 autoscale_input_time: bool=True,
                 autoscale_output_time: bool=True,
                 ):
        """
        Args:
            input_dim: number of input features (e.g., time + normalized flux + dummy 1)
            hidden_dim: hidden size of GRU
            latent_dim: dimension of latent z vector
        """
        # NEEDS TO BE BAND AWARE!
        super().__init__()
        self.embedder = embedder
        self.hidden_dim = self.embedder.output_dim
        self.rnn = rnn(hidden_size=self.hidden_dim) if isinstance(rnn, Partial) else rnn
        self.aggregator = aggregator(input_dim=self.hidden_dim+1, hidden_dim=self.hidden_dim) if isinstance(aggregator, Partial) else aggregator
        self.output_network = output_network(ninp=self.hidden_dim, noutp=self.hidden_dim, nhid=self.hidden_dim) if isinstance(output_network, Partial) else output_network
        
        self.t_max = t_max
        self.N_points = N_points
        self.t_grid = None

        self.autoscale_input_time = autoscale_input_time
        self.autoscale_output_time = autoscale_output_time

        if self.autoscale_input_time:
            self.input_time_scaling = nn.Parameter(torch.randn(1)*0+1, requires_grad=True) # Let the network determine the backwards dt
        else:
            self.input_time_scaling = 1.0

        if self.autoscale_output_time:
            self.output_time_scaling = nn.Parameter(torch.randn(1)*0+1, requires_grad=True)
        else:
            self.output_time_scaling = 1.0
        

        self.softplus = nn.Softplus()
        self.compile(mode='max-autotune-no-cudagraphs')#, dynamic=True)#-no-cudagraphs')


    #@torch.jit.export
    def forward(self, x, band_idx, mask, return_sequence=False, args=None):
        """
        Args:
            x: (B, T, input_dim) input sequence

        Returns:
            z: sampled latent vector (B, latent_dim)
            z_mean: mean of latent distribution (B, latent_dim)
            z_logvar: log-variance of latent distribution (B, latent_dim)
        """
        if self.t_grid is None: 
            self.t_grid = torch.linspace(0.0, self.t_max, self.N_points, device=x.device)
            if not (self.autoscale_input_time or self.autoscale_output_time):
                self.t_grid = self.t_grid.detach() # Don't backprop through time
        t = x[..., 0]
        t_scale_input = self.softplus(self.input_time_scaling) if self.autoscale_input_time else self.input_time_scaling
        t = t * t_scale_input

        flux = x[..., 1].unsqueeze(-1)
        flux_error = x[..., 2].unsqueeze(-1)
        time = x[..., 0].unsqueeze(-1) if self.embedder.embed_time else None
        detection_flag = x[..., 3].to(torch.int32) if self.embedder.embed_meta_data else None
        x = self.embedder(flux, flux_error, band_idx, detection_flag=detection_flag, time=time) # (B, S, hidden_dim)
        
        h_s, h_n = self.rnn(x, t, mask, args=args)  # h_n: (B, hidden_dim), might think of something to do with the hidden sequence since each value is technically a valid observation just shifted in time
        # Could time-shift the t_grids based on the positions in time, then have a (B, S, N_output, hidden_dim) where S_1 is the position of each sequence element and N_output is the forward evolution
        # Should take care since deepsets aggregates over dim=1
        # Time shifting won't have an effect on the forward evolution time grid (Unless all samples evolved to the same point on a common grid)
        # so care would need to be taken in the decoder offsets

        if self.aggregator is not None:
            t_scale_output = self.softplus(self.output_time_scaling) if self.autoscale_output_time else self.output_time_scaling
            t_out = (t_scale_output*self.t_grid).expand(h_n.shape[0], -1) # (B, N_points)
            _, zs = self.rnn.integrator(h_n, t_out) # (B, S, E)
            zs = torch.cat((zs, t_out[:, :, None]), dim=-1) # (B, S, hidden_dim + 1)
            h_n = self.aggregator(zs) # (B, H)
   
        if self.output_network is not None:
            h_n = self.output_network(h_n)
            if return_sequence: # WARNING! This might be huge!
                h_s = self.output_network(h_s)

        if return_sequence:
            return h_n, h_s
        return h_n, None

@register_module
class RecurrentODEEncoder(nn.Module):
    """
    GRU-based encoder for single-band supernova light curves.
    Encodes [time, normalized flux] sequences into latent vector z.
    """

    def __init__(self, 
                 input_dim=3, 
                 hidden_dim=128, 
                 dropout=0.0, 
                 BAND_EMB_DIM=2, 
                 NUM_BANDS=6, 
                 t_max=2.0, 
                 N_points=50, 
                 nlayers=4, 
                 pooling="mean", 
                 norm=True,
                 aggregate_with_deepsets=True,
                 activation_ode='Softplus',
                 activation_deepsets='PReLU',
                 embed_flux_error=False,
                 embed_meta_data=False,
                 bias=True,
                 use_hyper_integrator=False,
                 atol=1.0, rtol=1.0, pcoeff=0.2, icoeff=0.5, 
                 dcoeff=0.0, dt_max=0.5, dt_min=0.0,
                 use_fixed_solver=False,
                 scale_embedding_grad_by_freq: bool = False,
                 autoscale_time: bool=True,
                 use_embedder: bool=False,
                 activation_embedding: typing.Union[str, None]=None,
                 fixed_solver_steps: int = 1):
        """
        Args:
            input_dim: number of input features (e.g., time + normalized flux + dummy 1)
            hidden_dim: hidden size of GRU
            latent_dim: dimension of latent z vector
        """
        # NEEDS TO BE BAND AWARE!
        super().__init__()
        self.hidden_dim = hidden_dim
        self.NUM_BANDS = NUM_BANDS
        self.BAND_EMB_DIM = BAND_EMB_DIM
        self.t_max = t_max
        self.N_points = N_points
        self.nlayers = nlayers
        self.activation_ode = activation_ode
        self.activation_deepsets = activation_deepsets
        self.aggregate_with_deepsets = aggregate_with_deepsets
        self.embed_flux_error = embed_flux_error
        self.embed_meta_data = embed_meta_data
        self.use_hyper_integrator = use_hyper_integrator
        self.use_fixed_solver = use_fixed_solver
        self.autoscale_time = autoscale_time
        self.use_embedder = use_embedder
        self.activation_embedding = activation_embedding
        self.fixed_solver_steps = fixed_solver_steps

        if embed_meta_data and not embed_flux_error:
            import sys
            print("WARNING: embed_meta_data is True but embed_flux_error is False, will not perform any embedding")

        if use_embedder:
            self.embedder = LightCurveEmbedding(input_dim=input_dim,
                                                output_dim=hidden_dim,
                                                num_bands=NUM_BANDS,
                                                band_emb_dim=BAND_EMB_DIM,
                                                embed_flux_error=embed_flux_error,
                                                embed_meta_data=embed_meta_data,
                                                dropout=dropout,
                                                scale_embedding_grad_by_freq=scale_embedding_grad_by_freq,
                                                activation=activation_embedding,)
        else:
            self.band_emb = nn.Embedding(NUM_BANDS, BAND_EMB_DIM, scale_grad_by_freq=scale_embedding_grad_by_freq)
            emb_inputs = input_dim + BAND_EMB_DIM
            if self.embed_meta_data:
                self.detection_embedding = nn.Embedding(2, 2)
                emb_inputs += 2
            if self.embed_flux_error:
                self.flux_error_embedding = FPEmbedding(1, input_dim)
                emb_inputs += input_dim
            
            self.flux_embedding = FPEmbedding(1, input_dim)
            self.linear_layer = nn.Linear(emb_inputs, hidden_dim)

        self.rnn = RNNODEEncoder(
            hidden_dim,
            batch_first=True,
            bias=bias,
            nlayers=nlayers,
            norm=norm,
            activation=activation_ode,
            dropout=dropout,
            use_hyper_integrator=use_hyper_integrator,
            atol=atol, rtol=rtol, pcoeff=pcoeff, icoeff=icoeff, 
            dcoeff=dcoeff, dt_max=dt_max, dt_min=dt_min,
            use_fixed_solver=use_fixed_solver,
            fixed_solver_steps=self.fixed_solver_steps
        )
        #self.rnn = torch.compile(self.rnn)

        

        #additional tests
        
        #self.to_latent_timeseries = torch.compile(self.to_latent_timeseries)
        #self.deepset = SimpleDeepSet(hidden_dim, hidden_dim, activation='PReLU', dropout=dropout)
        # Want to include times
        if self.aggregate_with_deepsets:
            self.to_latent_timeseries = ODEDecoder(hidden_size=hidden_dim, activation=activation_ode, batch_first=True)
            self.to_latent_timeseries.integrator = self.rnn.integrator
            self.deepset = SimpleDeepSet(hidden_dim+1, 
                                        hidden_dim, 
                                        activation=activation_deepsets, 
                                        dropout=dropout, 
                                        pooling=pooling,
                                        norm=norm)
        self.t_grid = None
        if self.autoscale_time:
            self.time_scaling = nn.Parameter(torch.randn(1), requires_grad=True) # Let the network determine the dt
        else:
            self.time_scaling = 1.0
        self.softplus = nn.Softplus()
        self.dropout = nn.Dropout(dropout)

        if not self.use_hyper_integrator:
            self.compile(mode='max-autotune-no-cudagraphs')


    @torch.jit.export
    def forward(self, x, band_idx, mask, time_sorted=None, sequence_batch_mask=None):
        """
        Args:
            x: (B, T, input_dim) input sequence

        Returns:
            z: sampled latent vector (B, latent_dim)
            z_mean: mean of latent distribution (B, latent_dim)
            z_logvar: log-variance of latent distribution (B, latent_dim)
        """
        if self.t_grid is None:
            self.t_grid = torch.linspace(0.0, self.t_max, self.N_points, device=x.device)#.detach() # (S)

        t = x[..., 0]
        t_scale = self.softplus(self.time_scaling) if self.autoscale_time else self.time_scaling
        t = t * t_scale

        if self.use_embedder:
            flux = x[..., 1].unsqueeze(-1)
            flux_error = x[..., 2].unsqueeze(-1)
            detection_flag = x[..., 3].to(torch.int32) if self.embed_meta_data else None
            x = self.embedder(flux, flux_error, band_idx, detection_flag=detection_flag)
        else:
            e_b = self.band_emb(band_idx.squeeze(2))
            f = x[..., 1:2]
            emb = self.flux_embedding(f) # 

            if self.embed_flux_error:
                f = x[..., 2:3]
                e_e = self.flux_error_embedding(f)
                emb = torch.cat([emb, e_e], dim=-1)

            if self.embed_meta_data:
                d = x[..., 3].to(torch.int32)
                e_d = self.detection_embedding(d)
                emb = torch.cat([emb, e_d], dim=-1)

            x = torch.cat([emb, e_b], dim=-1)
            x = self.linear_layer(x)
            x = self.dropout(x)
        
        _, h_n = self.rnn(x, t, mask, time_sorted, sequence_batch_mask)  # h_n: (B, hidden_dim)

        if self.aggregate_with_deepsets:
            if self.N_points == 1:
                zs = h_n[:, None, :]
            else:
                _, zs = self.to_latent_timeseries(t_scale*self.t_grid, h_n) # (B, S, E)
            # concat the time points!
            zs = torch.cat((zs, t_scale*self.t_grid.expand(zs.shape[0], -1)[:, :, None]), dim=-1)
            z = self.deepset(zs) # (B, H)
            return z
        return h_n


@register_module
class GRUEncoder(nn.Module):
    """
    GRU-based encoder for single-band supernova light curves.
    Encodes [time, normalized flux] sequences into latent vector z.
    """

    def __init__(self, input_dim=3, hidden_dim=128, num_layers=1, dropout=0.0):
        """
        Args:
            input_dim: number of input features (e.g., time + normalized flux + dummy 1)
            hidden_dim: hidden size of GRU
            latent_dim: dimension of latent z vector
        """
        # NEEDS TO BE BAND AWARE!
        super().__init__()
        self.hidden_dim = hidden_dim

        self.band_emb = nn.Embedding(NUM_BANDS, BAND_EMB_DIM, scale_grad_by_freq=True)
        self.time_embedding = LinearTimeEmbedding(emb_dim=input_dim)
        self.float_embedding = FPEmbedding(1, input_dim)
        self.gru = nn.GRU(
            input_dim + BAND_EMB_DIM,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            bias=False,
            dropout=dropout,
        )

        #self.fc_mean = nn.Linear(hidden_dim, latent_dim)
        #self.fc_logvar = nn.Linear(hidden_dim, latent_dim)


    def forward(self, x, band_idx, mask):
        """
        Args:
            x: (B, T, input_dim) input sequence

        Returns:
            z: sampled latent vector (B, latent_dim)
            z_mean: mean of latent distribution (B, latent_dim)
            z_logvar: log-variance of latent distribution (B, latent_dim)
        """
        e_b = self.band_emb(band_idx[:, :, 0])
        t = x[..., :1]
        t_emb = self.time_embedding(t)
        f = x[..., 1:2]
        f_emb = self.float_embedding(f)
        x = f_emb + t_emb
        x = torch.cat([x, e_b], dim=-1)
        x[~mask] = 0.0
        _, h_n = self.gru(x)  # h_n: (1, B, hidden_dim)
        h_n = h_n.squeeze(0)  # (B, hidden_dim)

        
        return h_n


@register_module
class GRUMaskedEncoder(nn.Module):
    """
    GRU-based encoder for multiband supernova light curves.
    Encodes [time, normalized flux, scalar_flux] + band embedding
    into a memory vector using masking to ignore padded time steps.
    """

    def __init__(self, input_dim=3, hidden_dim=128, num_layers=1):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.band_emb = nn.Embedding(NUM_BANDS, BAND_EMB_DIM)
        self.gru = nn.GRU(
            input_size=input_dim + BAND_EMB_DIM,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            bias=False,
        )

    def forward(self, x: torch.Tensor, band_idx: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x         : (B, T, 3) - input features per time step [time, flux, scalar_norm]
            band_idx  : (B, T, 1) - int band index per time step
            pad_mask  : (B, T)    - bool mask (True = valid, False = padded)

        Returns:
            memory    : (B, hidden_dim) - per-curve summary memory vector
        """
        B, T, _ = x.shape

        # ── 1. Embed bands and concatenate with x
        e_b = self.band_emb(band_idx[:, :, 0])    # (B, T, BAND_EMB_DIM)
        x_cat = torch.cat([x, e_b], dim=-1)       # (B, T, input_dim + BAND_EMB_DIM)

        # ── 2. Compute actual lengths from pad_mask (sum of valid tokens)
        lengths = pad_mask.sum(dim=1).to(torch.int64)  # (B,)

        # ── 3. Sort by length for packing (required by some PyTorch versions)
        # pack_padded_sequence requires that sequences be sorted in decreasing order of length if enforce_sorted=True.
        lengths, perm_idx = lengths.sort(descending=True)
        x_cat = x_cat[perm_idx]
        
        # ── 4. Pack the sequence
        x_packed = nn.utils.rnn.pack_padded_sequence(
            x_cat, lengths.cpu(), batch_first=True, enforce_sorted=True
        )

        # ── 5. GRU encoding
        _, h_n = self.gru(x_packed)   # h_n: (num_layers, B, hidden_dim)
        h_n = h_n[-1]                 # Final layer's hidden state → (B, hidden_dim)

        # ── 6. Undo the permutation to restore original order
        _, unperm_idx = perm_idx.sort()
        h_n = h_n[unperm_idx]         # (B, hidden_dim)

        return h_n
