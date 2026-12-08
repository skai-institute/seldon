import pickle
import numpy as np
import torch
from collections import defaultdict
import lightning.pytorch as pl
from torch.utils.data import TensorDataset, DataLoader, Dataset, random_split
from pathlib import Path
from tqdm import tqdm
import torch
from torch.utils.data import Dataset
from torch import nn
from enum import Enum
from TAE.util import fill_config, extract_curves_from_filtered_data
from multiprocessing import Process, Manager
from TAE.datasets.utils import BAND_IDX_MAP
from TAE.datasets.preprocessing import *
from TAE.datasets.masking import *
from TAE.util import register_module
import pandas as pd

class DataCache:

    def __init__(self, **data_caches):

        self.data_caches = data_caches
        self.data_names = data_names

    def __getattr__(self, attr):

        if attr in self.data_names:
            return self.data_names[attr]
        else:
            return super().__getattr__(attr)

    def __getitem__(self, index):

        return {key: value[index] for key, value in self.data_caches.items()}



@register_module
class LightCurvePreprocessor(Dataset):
    """
    Light curve preprocessor that applies augmentation and normalization to light curves.
    """

    def __init__(
        self,
        light_curves,
        class_names,
        class_weights,
        band_indices,
        band_weights,
        flux_stats,
        meta_data=None,
        flux_normalization="minmax",
        log_flux=True,
        time_normalization="std",
        augmentations=None,
        min_points=5,
        max_length=400,
        min_obs_fraction=0.5,
        resample=False,
        max_points=50,
        t_offset=0.0,
        force_zero_non_detections=False, # when resampling, keep non-detections as zero
        gumbel_transform=False,
        cache_normalized=False,
        update_resampled_non_detection_flags=False,
        num_views=1,
        random_rescale=False,
        aggression=0.5,
        **kwargs,
    ):
        if len(kwargs):
            import sys
            print(f"WARNING: Extra kwargs passed but not used: {kwargs}", file=sys.stderr)
        
        self.num_views = num_views
        self.max_length = max_length # Max length of the observed lightcurve to fit in the loss
        self.light_curves = light_curves
        self.class_weights = class_weights
        self.class_names = class_names
        self.band_indices = band_indices
        self.band_weights = band_weights
        self.cache_normalized = cache_normalized
        self.update_resampled_non_detection_flags = update_resampled_non_detection_flags
        self.random_rescale = random_rescale

        self.meta_data = meta_data
        
        self.t_offset = t_offset
        self.flux_normalization = flux_normalization
        self.log_flux = log_flux
        self.time_normalization = time_normalization
        self.augmentations = augmentations
        self.min_points = min_points
        self.min_obs_fraction = min_obs_fraction
        self.flux_stats = flux_stats
        self.resample = resample
        self.max_points = max_points
        self.force_zero_non_detections = force_zero_non_detections

        np.random.seed(42)

        if self.augmentations is not None:
            self.augmenter = IndexAugmentationPipeline(*self.augmentations, min_points=min_points, max_points=max_points, aggression=aggression)
            self.full_augmenter = FullSample(min_points=min_points, max_points=max_points)
        else:
            self.augmenter = FullSample(min_points=min_points, max_points=max_points)

        self.augmentation_masker = AugmentationIndexMask(max_length)
        self.padding_masker = PaddingMask(max_length)

        self.transforms = [IdentityTransform()]

        if gumbel_transform:
            self.gumbel_transform = GumbelTransform(**kwargs)
            self.transforms.append(self.gumbel_transform)

        if self.log_flux:
            self.semilog_transform = SemilogTransform()
            max_flux = self.semilog_transform.transform(self.flux_stats['max'])
            self.transforms.append(self.semilog_transform)
            print(f"Log Flux is True, max log: {max_flux}")
        else:
            max_flux = self.flux_stats['max']

        if self.flux_normalization == "minmax":
            self.flux_normalizer = MaxTransform(max_value=max_flux)
            self.transforms.append(self.flux_normalizer)
        self.transforms = TransformPipeline(*self.transforms)

        if self.cache_normalized:
            lengths = list(map(len, self.light_curves))
            max_light_curve_length = max(lengths)
            data_packages = []
            for i in tqdm(range(len(self.light_curves)), desc='Caching...'):
                package = {}
                lc = self.light_curves[i]
                time = lc[:, 0]
                order = np.argsort(time)
                time = time[order]
                flux = lc[order, 1]
                flux_err = lc[order, 2]
                bands = self.band_indices[i][order]
                flux_norm, flux_err_norm = self.transform(flux, flux_err)
                length = lengths[i]
                padding = max_light_curve_length - length
                package['time'] = np.pad(time, ((0, pad_length),), mode='edge')
                package['flux_norm'] = np.pad(flux_norm, ((0, pad_length),))
                package['flux_err_norm'] = np.pad(flux_err_norm, ((0, pad_length),))
                package['length'] = length
                if self.meta_data is not None:
                    meta_data = self.meta_data['detection_flag'][i][order]
                    package['meta_data'] = np.pad(meta_data, ((0, pad_length),))

                data_packages.append(package)
            data_cache = {key: np.stack([data_packages[i][key] for i in len(self)]) for key in data_cache[0]}
            self.data_cache = DataCache(**data_cache)


    def __len__(self):

        return len(self.light_curves)
    
    def transform(self, data, error=None):

        return self.transforms.transform(data, error)
    
    def inverse_transform(self, data, error=None):

        return self.transforms.inverse_transform(data, error)

    def get(self, index, t0=None, augment=True, f0=None):
        
        # Make sure to sort first
        order = np.argsort(self.light_curves[index][:, 0])
        light_curve = self.light_curves[index][order]
        band_indices = self.band_indices[index][order]
        # Access the variables
        window = len(self.light_curves[index]) - self.max_length
        if window > 0:
            if t0 is not None:
                i0 = np.where(light_curve[:, 0] == t0)[0][0] # Must guarantee that t0 is in the light curve
                if window >= i0:
                    start = i0
                else:
                    start = i0#np.random.randint(window, i0)
            else:
                start = np.random.randint(window)
            end = self.max_length + start
        else:
            if t0 is not None:
                start = np.where(light_curve[:, 0] == t0)[0][0]
            else:
                start = 0
            end = self.max_length
        light_curve = light_curve.copy()[start:end] # TODO: Handle This Better
        
        band_indices = band_indices[start:end]
        band_weights = np.array(list(map(self.band_weights.get, band_indices)))
        class_name = self.class_names[index]
        class_weight = self.class_weights[class_name]

        # extract metadata (currently just detection flag) and append to the light curve for optional encoding
        if self.meta_data is not None:
            meta_data = self.meta_data['detection_flag'][index][order][start:end]
            light_curve = np.hstack((light_curve, meta_data.astype(np.float32))) # can add conditioning on non-detections

        # Resample the light curve | TODO: Random Redshift Jitter on the band embedding
        if self.random_rescale: # be careful, this screws up jepa embeddings
            if f0 is None:
                f0 = 10**(np.random.random()*6-3)
            light_curve[:, 1:3] *= f0
            #if np.random.random() < 0.5:
            light_curve[:, 2] = light_curve[:, 2] * (1 + np.random.random(light_curve[:, 2].shape))
        else:
            f0 = 1.0

        if self.resample:
            light_curve[:, 1] = light_curve[:, 1] + np.random.randn(*light_curve[:, 1].shape) * light_curve[:, 2]
            if self.update_resampled_non_detection_flags:
                meta_data = meta_data.copy()
                meta_data[light_curve[:, 1] < 4*light_curve[:, 2], 0] = 0.0
            if self.meta_data is not None and self.force_zero_non_detections:
                light_curve[meta_data[:, 0]==0.0, 1] = 0.0

        # Process Flux
        light_curve[:, 1], light_curve[:, 2] = self.transform(light_curve[:, 1], error=light_curve[:, 2])

        # Augmentation and Masking
        if augment:
            augmentation_index = self.augmenter.transform(light_curve, band_indices)
        else:
            augmentation_index = self.full_augmenter.transform(light_curve, band_indices)
        # If non-detections are included, make sure we have min_points detections
        if self.meta_data is not None: 
            if meta_data[augmentation_index, 0].sum() < self.min_points:
                augmentation_index = np.union1d(augmentation_index, np.where(meta_data[:, 0])[0][:self.min_points])
                augmentation_index = augmentation_index[:self.max_points]

        if len(augmentation_index) < self.min_points:
            augmentation_index = np.arange(self.min_points)
        assert len(augmentation_index) >= self.min_points, f"{self.min_points}, {augmentation_index}"
        augmentation_mask = self.augmentation_masker.transform(light_curve, augmentation_index)
        padding_mask = self.padding_masker.transform(light_curve)

        # Process Time (Do we augment or not?)
        if t0 is None:
            t0 = light_curve[augmentation_mask[:len(light_curve)]][:, 0].min()
        else:
            # If a t0 is provided, we need the first point in the light curve to align to the same t0 value
            #import sys
            #if not np.any(augmentation_mask[:len(light_curve)][light_curve[:, 0] >= t0]):
            #    print(i, i0, file=sys.stderr)
            #    print(i, augmentation_mask, file=sys.stderr)
            #    print(i, light_curve[augmentation_mask[: len(light_curve)], 0], file=sys.stderr)
            #    print(i, t0, file=sys.stderr)
            augmentation_mask[:len(light_curve)][light_curve[:, 0] < t0] = False # Clear out any points below t0
            #assert np.any(augmentation_mask)
            augmentation_mask[:len(light_curve)][light_curve[:, 0] == t0] = True # Make sure we always include the t0 point
            while augmentation_mask.sum() > self.max_points: # TODO: This probably indicates a bug
                augmentation_mask[np.where(augmentation_mask)[0][1]] = False # Just eliminate in the second value
        light_curve[:, 0] -= t0 #light_curve[:, 0].min()
        if self.time_normalization == "std":
            light_curve[:, 0] /= self.flux_stats['t_max']
            light_curve[:, 0] += self.t_offset

        pad_length = self.max_length - len(light_curve)
        if pad_length <=0:
            pad_length = 0
            #print(pad_length)
            #import pdb; pdb.set_trace()
        output = {
            "light_curve": torch.from_numpy(np.pad(light_curve, ((0, pad_length), (0,0)), mode='edge')),
            "band_indices": torch.from_numpy(np.pad(band_indices, (0, pad_length))),
            "augmentation_mask": torch.from_numpy(np.pad(augmentation_mask, (0, self.max_length-len(augmentation_mask)))),
            "padding_mask": torch.from_numpy(padding_mask),
            "index": index,
            "class_name": class_name,
            "class_weight": class_weight,
            "band_weights": torch.from_numpy(np.pad(band_weights, (0, pad_length))),
            "scale": self.flux_normalizer.max_value if hasattr(self, 'flux_normalizer') else 1.0,
            "t0": t0,
            "f0": f0
        }
        

        output.update({'meta_data':None, 'redshift':None, 'redshift_error': None})
        if self.meta_data is not None:
            output.update({"meta_data": torch.from_numpy(np.pad(meta_data, ((0, pad_length), (0, 0))))})
            if 'REDSHIFT_FINAL' in self.meta_data:
                output.update({'redshift': self.meta_data['REDSHIFT_FINAL'][index]})
            if 'REDSHIFT_FINAL_ERR' in self.meta_data:
                output.update({'redshift_error': self.meta_data['REDSHIFT_FINAL_ERR'][index]})


        light_curve_part = light_curve[augmentation_mask[: len(light_curve)]]
        pad_length = self.max_points - len(light_curve_part) # note: max_points here vs max_length above
        if pad_length <=0:
            pad_length = 0
        output['light_curve_part'] = torch.from_numpy(np.pad(light_curve_part, ((0, pad_length), (0,0)), mode='edge'))
        output['pad_mask_part'] = torch.from_numpy(np.pad(augmentation_mask[augmentation_mask], (0, self.max_points-len(augmentation_mask[augmentation_mask]))))
        output['band_idx_part'] = torch.from_numpy(np.pad(band_indices[augmentation_mask[: len(light_curve)]], (0, pad_length)))

        if np.random.random() < 0.0:
            output['pad_mask_part'][0] = False # Randomly let the model extrapolate to t0, enforces consistency in the ODE

        return output

    def __getitem__(self, index):

        #example = self.legacy_get(index)
        #import pdb; pdb.set_trace()

        if self.num_views == 1:
            return self.legacy_get(index)
        else:
            base_view = self.legacy_get(index)
            t0 = base_view['t0']
            f0 = base_view['f0']
            global_view = {f"{key}_g{0}": value for key, value in self.legacy_get(index, t0=t0, augment=False, f0=f0).items()} # grab a full light-curve global view
            base_view.update(global_view)
            for i in range(self.num_views):
                next_view = self.legacy_get(index, t0=t0, f0=f0)
                next_view = {f"{key}_v{i}": value for key, value in next_view.items()}
                base_view.update(next_view)
            return base_view

    def legacy_get(self, index, *args, **kwargs):

        training_data = self.get(index, *args, **kwargs)

        return {
            "x_input": training_data["light_curve_part"],
            "x_input_full": training_data["light_curve"],
            "time_part": training_data["light_curve_part"][:, 0].unsqueeze(1),
            "flux_part": training_data["light_curve_part"][:, 1].unsqueeze(1),
            "flux_err_part": training_data["light_curve_part"][:, 2].unsqueeze(1),
            "band_idx_part": training_data["band_idx_part"].unsqueeze(1),
            "time_full": training_data["light_curve"][:, 0].unsqueeze(1),
            "flux_full": training_data["light_curve"][:, 1].unsqueeze(1),
            "flux_err_full": training_data["light_curve"][:, 2].unsqueeze(1),
            "band_idx_full": training_data["band_indices"].unsqueeze(1),
            "in_sample_mask": training_data["augmentation_mask"].unsqueeze(1),
            "pad_mask": training_data['padding_mask'].unsqueeze(1),
            "pad_mask_part": training_data['pad_mask_part'].unsqueeze(1),
            "length": training_data['padding_mask'].sum(),
            "peak_time": training_data['light_curve'][:, 0].max(),
            "peak_flux": training_data['light_curve'][:, 1].max(),
            "raw_idx": training_data['index'],
            "class_name": training_data['class_name'],
            "class_weight": training_data['class_weight'],
            "band_weight": training_data['band_weights'],
            "flux_norm_info": ['log', 'log', 'minmax', training_data["scale"]],
            "time_norm_info": None,
            "meta_data": training_data['meta_data'],
            "redshift": training_data['redshift'],
            "redshift_error": training_data['redshift_error'],
            "t0": training_data['t0'],
            "f0": training_data['f0']
        }

# Light Curve Structure:
# Sequence Attributes:
#  Time
#  Flux
#  Flux error
#  Band
#  Flag
#  Index
#  band weights
# MetaData Attributes
#  Redshift
#  Redshift Error
#  Class Name
#  Length
#  class weights
#  ...
# So let us make a light curve into a set of dictionaries

# Think about band_name -> band_encoding (band_name.encode("utf-8")) -> lookup, possibly through a one_hot multiplied by the encodings then a booling compare.  e.g. argmax(band_encoding == band_encoding_table, dim=1)
@register_module
class RawLightCurveDataSet(Dataset):

    def __init__(self, **tensors):

        super().__init__()
        self.tensors = tensors
        self.keys = list(tensors.keys())
        for key in self.keys:
            assert len(self.tensors[key]) == len(self), f"Size Mismatch in {key}"
        
    def __len__(self):

        return len(self.tensors[self.keys[0]])

    @classmethod
    def from_dataframe(self, dataframe):

        return dataframe.to_dict(orient='list')

    @classmethod
    def from_dataframes(self, *dataframes):

        return self.from_dataframe(pd.concat(*dataframes))

    @classmethod
    def from_elasticc(self, directory):
        all_files = Path(directory).glob('**/parquet/*.parquet')
        file_types = {
            'HEAD':{
                'SNID': 'snid',
                'SIM_TYPE_NAME': 'class',
                'REDSHIFT_FINAL': 'redshift',
                'REDSHIFT_FINAL_ERR': 'redshift_error',
                'SIM_REDSHIFT_CMB': 'redshift_sim',
                'SIM_PEAK_MJD': 'peak_mjd',
                'NOBS': 'n_obs',
                'NOBS_LSST': 'n_obs_lsst',
                'NDET_LSST': 'n_det_lsst',
                'NOBS_ZTF': 'n_obs_ztf',
                'NDET_ZTF': 'n_det_ztf',
                'NOBS_PS1': 'n_obs_ps1',
                'NDET_PS1': 'n_det_ps1',
                'NOBS_ROMAN': 'n_obs_roman',
                'NDET_ROMAN': 'n_det_roman',
                'HOSTGAL_SNSEP': 'host_sn_sep', 
                'HOSTGAL_DDLR': 'host_ddlr',
                'HOSTGAL_MAG_u': 'host_mag_u', 
                'HOSTGAL_MAGERR_u': 'host_mag_u_error', 
                'HOSTGAL_MAG_g': 'host_mag_g',
                'HOSTGAL_MAGERR_g': 'host_mag_g_error', 
                'HOSTGAL_MAG_r': 'host_mag_r', 
                'HOSTGAL_MAGERR_r': 'host_mag_r_error',
                'HOSTGAL_MAG_i': 'host_mag_i', 
                'HOSTGAL_MAGERR_i': 'host_mag_i_error', 
                'HOSTGAL_MAG_z': 'host_mag_z',
                'HOSTGAL_MAGERR_z': 'host_mag_z_error', 
                'HOSTGAL_MAG_Y': 'host_mag_y', 
                'HOSTGAL_MAGERR_Y': 'host_mag_y_error',
                'HOSTGAL_LOGMASS': 'host_log_mass', 
                'HOSTGAL_LOGSFR': 'host_log_sfr'
            }, 
            'PHOT':{
                'SNID': 'snid',
                'MJD': 'mjd',
                'FLUXCAL': 'flux',
                'FLUXCALERR': 'flux_error',
                'BAND': 'band_name',
                'SURVEY': 'survey',
                'PHOTFLAG': 'phot_flag',
                'SIM_FLUXCAL_TRUE': 'flux_sim',
            }, 
        }
        dataframes = zip(dict(file_types, [[] for _ in range(len(file_types))]))
        for filename in all_files:
            for key in file_types:
                if key in filename.basename:
                    dataframes[key].append(pd.read_parquet(filename, columns=file_types[key].keys()).rename(columns=file_types[key]).set_index('SNID'))
                    continue
        for key in dataframes:
            dataframes[key] = pd.concat(dataframes[key], axis=0)
        dataframes = pd.concat(list(dataframes.values()), axis=1)
        dataframes['band'] = [(survey.lower() if survey not in ['ROMAN', 'JWST'] else '') + ('::' if survey == 'PS1' else '') + band.lower() for survey, band in dataframes[['survey','band_name']].values]
        dataframes.reset_index(inplace=True)
        return self.from_dataframe(dataframes)

    def __getitem__(self, index):

        output = {}
        for key, value in self.tensors.items():
            if hasattr(value[index], '__iter__'):
                if not isinstance(value[index][0], 'str') and not isinstance(value[index], torch.Tensor):
                    output[key] = torch.tensor(value[index])
                else:
                    output[key] = value[index]
            elif not isinstance(value[index], 'str') and not isinstance(value[index], torch.Tensor):
                output[key] = torch.tensor(value[index])
            else:
                output[key] = value[index]
            
        return output



@register_module
class LightCurveBatchPreprocessingPipeline:
    """
    Light curve preprocessor that applies augmentation and normalization to light curves.
    The Light Curve data is a list of dictionaries with all required information
    It is not part of the class, instead the class acts on one of these dictionaries
    Assumes the length of the lightcurve is the initial length
    All other information is on the transforms and augmentation classes
    """

    def __init__(
        self,
        max_length=128,
        min_length_augmented=8,
        max_length_augmented=None,
        augmentations=None,
        **kwargs,
    ):
        if len(kwargs):
            import sys
            print(f"WARNING: Extra kwargs passed but not used: {kwargs}", file=sys.stderr)
        
        self.max_length = max_length
        self.min_length_augmented = min_length_augmented
        self.max_length_augmented = max_length_augmented if max_length_augmented is not None else max_length

        np.random.seed(42)

        if self.augmentations is not None:
            self.augmenter = IndexAugmentationPipeline(*augmentations)
            self.augment = True
        else:
            self.augment = False

    def augment(self, light_curve):

        return self.augmenter(light_curve) if self.augment else np.arange(len(light_curve['flux']))

    def preprocess_full(self, light_curve_collection, stage="train"): # Perform the random crop on the light curves
        # Light curve collection is a collated batch of lists of tensors in the sequences, tensors in the scalars
        lengths = light_curve_collection['length']
        bs = len(lengths)
        window_sizes = lengths - self.max_length
        largest_length = max(lengths)
        # First stack/pad sequences, then crop sequences
        output_collection = {key:nn.utils.rnn.pad_sequence(light_curve_collection[key], padding_value=0) for key in ('flux', 'flux_error', 'time', 'band_idx')}
        if stage == "predict":
            index_selection = torch.arange(largest_length)[None, :]
            output_collection['padding_mask'] = torch.arange(largest_length)[None, :] < lengths[:, None]
        else:
            index_selection = torch.arange(self.max_length)[None, :] # index of the target max length of the batch
            start = (torch.rand((bs, 1)) * (window_sizes+1)[None, :]).to(torch.int) # crop start index
            sequence_selection = index_selection + start # get the windows
            padding_mask = index_selection < (lengths.clamp_max(self.max_length) - start) # The cropped sequence lengths are reduced in length by the crop window
            output_collection = {key:torch.gather(value, dim=1, index=sequence_selection) for key, value in output_collection.items()} # crop all sequences
            output_collection['padding_mask'] = padding_mask # save the padding mask

        output_collection.update({key: value for key, value in light_curve_collection.items() if len(value.shape) == 1}) # get the scalars
        output_collection['length'] = lengths.clamp_max(self.max_length)

        return output_collection

    def preprocess_augmented(self, light_curve_collection, stage="train"):
        lengths = light_curve_collection['length']
        bs = len(lengths)
        window_sizes = lengths - self.max_length_augmented
        largest_length = max(lengths)
        output_collection = {key:nn.utils.rnn.pad_sequence(light_curve_collection[key], padding_value=0) for key in ('flux', 'flux_error', 'time', 'band_idx')}

        if stage == "train": # apply augmentations
            # First, random band dropout
            band_idx = light_curve_collection['band_idx']
            bs = len(band_idx)
            band_target = torch.randint(low=band_idx.min(), high=band_idx.max()+1, size=bs)
            pass
  