import pickle
import numpy as np
import random
import torch
import sys
from collections import defaultdict
import lightning.pytorch as pl
from torch.utils.data import TensorDataset, DataLoader, Dataset, random_split
from pathlib import Path
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
import torch
from enum import Enum
from TAE.util import fill_config, extract_curves_from_filtered_data, registry, register_module
from multiprocessing import Process, Manager
from TAE.datasets.bandpasses import BandIndexMap
from TAE.datasets.utils import BAND_IDX_MAP
from TAE.datasets.preprocessing import *
from TAE.datasets.masking import *
from TAE.datasets.lightcurve_preprocessor import LightCurvePreprocessor
from TAE.datasets.lightcurve_dataset import enhanced_collate_fn_n_views as enhanced_collate_fn
import pandas as pd
from TAE.datasets.elasticc_utils import ELAsTiCC_to_Astrophysical_mappings
import pyarrow
from pyarrow import parquet
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import inspect

"A more flexible Dataloader for arbitrary data that can be instructed for how to interpret files from the config"

OPTIONAL_KEYS = ['class']

REQUIRED_KEYS = ['class','MJD','FLUXCAL','FLUXCALERR','BAND','PHOTFLAG', 'REDSHIFT_FINAL', "SNID", "REDSHIFT_FINAL_ERR"]
default_values = dict(
    zip(['MJD','FLUXCAL','FLUXCALERR','BAND','PHOTFLAG', 'REDSHIFT_FINAL', "SNID", "class", "REDSHIFT_FINAL_ERR"],
    [0.0, 0.0, 0.0, 'g', 0, -9, 0, "Unknown", 0.0])

)
default_column_map = dict(
    zip(['ELASTICC_class','MJD','FLUXCAL','FLUXCALERR','BAND','PHOTFLAG', 'REDSHIFT_FINAL', "SNID", "REDSHIFT_FINAL_ERR"],
    ['class','MJD','FLUXCAL','FLUXCALERR','BAND','PHOTFLAG', 'REDSHIFT_FINAL', "SNID", "REDSHIFT_FINAL_ERR"])
) # File Keys to Data Keys


def extract_column_names(parquet_file):
    schema = parquet.read_schema(parquet_file, memory_map=True)
    return list(schema.names)


def parse_dataframe(filepath, column_map=None, fill_values=None, conversion_map=None, **kwargs):
    extension = str(filepath).split('.')[-1]
    parser = getattr(pd, 'read_'+extension)
    sig = inspect.signature(parser)
    parser_kwargs = {key: kwargs[key] for key in sig.parameters.keys() if key in kwargs}
    other_kwargs = {key: kwargs[key] for key in kwargs if key not in parser_kwargs}
    column_map = column_map if column_map is not None else default_column_map
    accessible_columns = set(available_columns) & set(self.column_map.keys())
    fill_values = fill_values if fill_values is not None else default_values
    conversion_map = conversion_map if conversion_map is not None else {}

    if extension == 'parquet':
        available_columns = extract_column_names(path)
        accessible_columns = set(available_columns) & set(column_map.keys())
        if 'ELASTICC_class' not in accessible_columns:
            accessible_columns |= set(['class'])
            column_map = {key: column_map[key] for key in keys if 'ELASTICC' not in keys} # TEMP WORKAROUND
            column_map['class'] = 'class'
        column_map = {key: value for key, value in column_map.items() if key in accessible_columns}

    dataframe = parser(filepath, **parser_kwargs) # Note, for reading specific columns from parquet, use needs to input which
    dataframe.rename(columns={key:value for key, value in column_map.items() if key in dataframe.columns})
    for key in REQUIRED_KEYS:
        if key not in dataframe.columns:
            if key == 'SNID': fill_values[key] = np.arange(len(dataframe))
            dataframe[key] = fill_values[key]
        if key in conversion_map:
            dataframe[key] = dataframe[key].map(lambda x: conversion_map[key].get(x, x))

    return dataframe

@register_module
class FlexibleLightCurveDataLoader(pl.LightningDataModule):
    """
    Light curve preprocessor that applies augmentation and normalization to light curves.
    """

    def __init__(
        self,
        lightcurve_path=".",
        column_map=None,
        class_mapping=None,
        fine_tune_data=None,
        class_filter=None,
        min_points=5,
        max_points=100,
        t_max=200,
        batch_size=32,
        augmentations=None,
        num_workers=0,
        mode='pickle',
        include_non_detections=False,
        include_meta_data=False,
        group_classes=True,
        zero_non_detections=False,
        pin_memory=True,
        balance_class_samples=False,
        flux_stats=None, # Dataloader Cache attributes to be initialzied from pre-trained model
        band_weights=None,
        class_map=None,
        setup_from_data=True,
        zero_point_flux=1.0,
        band_index_map=None,
        convert_bands_to_sncosmo_from_filename=False,
        **kwargs
    ):
        super().__init__()
        
        self.manager = Manager()

        self.flux_stats = flux_stats
        self.band_weights = band_weights
        self.class_map = class_map
        self.setup_from_data = setup_from_data
        self.class_weights = None
        self.convert_bands_to_sncosmo_from_filename = convert_bands_to_sncosmo_from_filename

        if band_index_map is None:
            self.band_index_map = BAND_IDX_MAP
        else:
            self.band_index_map = band_index_map

        self.index_band_map = dict(zip(self.band_index_map.values(), self.band_index_map.keys()))
        cmap = plt.colormaps['nipy_spectral_r']
        rgba_colors = cmap(np.linspace(0, 1, len(self.index_band_map)//2+2))
        self.band_index_to_colors = [mcolors.to_hex(color) for color in rgba_colors[::2]] + [mcolors.to_hex(color) for color in rgba_colors[::-2]]+ [mcolors.to_hex(color) for color in rgba_colors[1::2]] + [mcolors.to_hex(color) for color in rgba_colors[1::][::-2]]

        if column_map is None:
            self.column_map = default_column_map
        else:
            self.column_map = column_map
        if class_mapping is None:
            self.class_mapping = ELAsTiCC_to_Astrophysical_mappings
        else:
            self.class_mapping = class_mapping

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.min_points = min_points
        self.max_points = max_points
        self.t_max = t_max
        self.mode = mode
        self.lightcurve_path = lightcurve_path
        self.class_filter = class_filter
        self.prefetch_factor = 2 if self.num_workers else None
        self.persistent_workers = self.num_workers > 0
        self.include_non_detections = include_non_detections
        self.include_meta_data = include_meta_data
        self.meta_data = None
        self.group_classes = group_classes
        self.zero_non_detections = zero_non_detections
        self.pin_memory = pin_memory
        self.balance_class_samples = balance_class_samples
        self.fine_tune_data = fine_tune_data
        self.is_set_up = not self.setup_from_data
        self.zero_point_flux = zero_point_flux
        if self.zero_non_detections and not include_non_detections:
            print("WARNING: zero_non_detections is True but non-detections are not used", file=sys.stderr)
            self.zero_non_detection = True
        if include_non_detections:
            if mode != "parquet":
                print("WARNING: include_non_detect only works with mode='parquet', ignoring", file=sys.stderr)
        
        if augmentations is not None:
            augmentations = [registry[aug](min_points=min_points, max_points=max_points) for aug in augmentations]
            kwargs.update({"augmentations": augmentations})

        self.kwargs = kwargs
        

    def load_data(self):

        def get_df(path):

            # path is a parquet file, or a DataFrame already in memory
            from_frame = isinstance(path, pd.DataFrame)
            source = "DataFrame" if from_frame else path
            print("Extracting", source, file=sys.stderr)
            available_columns = list(path.columns) if from_frame else extract_column_names(path)
            #print(available_columns, file=sys.stderr)
            accessible_columns = set(available_columns) & set(self.column_map.keys())
            if 'ELASTICC_class' not in accessible_columns and not from_frame:
                accessible_columns |= {'class'}
            unavailable_columns = set(self.column_map.keys()) - accessible_columns
            if len(unavailable_columns):
                print("WARNING: The following data columns were not found:", unavailable_columns, file=sys.stderr)

            try:
                column_map = {key: value for key, value in self.column_map.items() if key in accessible_columns}
                if from_frame:
                    df = path[list(accessible_columns)].copy()
                else:
                    df = pd.read_parquet(path, columns=list(accessible_columns))
            except:
                keys = list(column_map.keys()) # TEMP WORKAROUND
                keys = [key for key in keys if 'ELASTICC' not in key]
                column_map = {key: self.column_map[key] for key in keys}
                column_map['class'] = 'class'
                keys.extend(['class'])
                df = pd.read_parquet(path, columns=keys)
            print("Before Filtering, this dataframe contains", len(df), "samples", file=sys.stderr)
            df.rename(columns=column_map, inplace=True)
            for key in set(REQUIRED_KEYS) - set(df.columns):
                if key == 'SNID': # This must be unique
                    df[key] = np.arange(len(df))
                else:
                    df[key] = default_values[key]
            #df.rename(self.column_map, inplace=True)

            df['class'] = df['class'].map(lambda x: self.class_mapping.get(x, x))
            
            if self.class_filter is not None:
                print("Removed the following classes:", df['class'][~df['class'].isin(tuple(self.class_filter))].unique(), file=sys.stderr)
                df = df[df['class'].isin(tuple(self.class_filter))]
                
            else:
                print(f"No Class Filter Provided, extracting all classes: {len(df)} entries found", file=sys.stderr)
            print("Loaded", source, "with", len(df), "rows", file=sys.stderr)
            assert len(df)
            return df

        if isinstance(self.lightcurve_path, (str, pd.DataFrame)):
            df = get_df(self.lightcurve_path)
        else:
            df = pd.concat(list(map(get_df, self.lightcurve_path)), ignore_index=True)

        detection_flag = 4096
        first_detection_flag = 2048
        selected_flags = detection_flag | first_detection_flag
        saturation_flag = 1024 

        def include_point(f, include_non_detections=self.include_non_detections):
            f = f.astype(np.uint32)
            if include_non_detections:
                return (f & saturation_flag) ^ saturation_flag
            else:
                return (f & selected_flags) * ((f & saturation_flag) ^ saturation_flag)

        def filter_large_dt(t, dt_max=360):
            dt = t[1:] - t[:-1]
            keep = dt < dt_max
            filter = np.ones_like(t, dtype=bool)
            if np.any(~keep):
                filter[:np.argwhere(~keep)[-1][0]+1] = False
            return filter
        
        flags = df['PHOTFLAG'].to_numpy()
        df['nobs'] = [int(np.count_nonzero(include_point(np.asarray(f), False).astype(bool))) for f in flags]
        max_obs = df['nobs'].max()
        df = df[df['nobs'] >= self.min_points]
        print(f'Found {len(df)} entries with more than {self.min_points} detections', file=sys.stderr)
        print(f'Largest number of detections was {max_obs}', file=sys.stderr)

        kept_flags = [include_point(np.asarray(f)).astype(bool) for f in df['PHOTFLAG'].to_numpy()]
        kept_flags = [filter_large_dt(t) & kept_flag for t, kept_flag in zip(df['MJD'].to_numpy(), kept_flags)]


        MJD_arr      = df['MJD'].to_numpy()
        FLUX_arr     = df['FLUXCAL'].to_numpy()
        FLUXERR_arr  = df['FLUXCALERR'].to_numpy()
        BAND_arr     = df['BAND'].to_numpy()
        PHOTFLAG_arr     = df['PHOTFLAG'].to_numpy()

        df['MJD_clean']        = [np.asarray(m)[m0] for m, m0 in zip(MJD_arr,     kept_flags)]
        df['FLUXCAL_clean']    = [np.asarray(x)[m0]/self.zero_point_flux for x,  m0 in zip(FLUX_arr,    kept_flags)]
        df['FLUXCALERR_clean'] = [np.asarray(x)[m0]/self.zero_point_flux for x,  m0 in zip(FLUXERR_arr, kept_flags)]
        df['BAND_clean']       = [np.asarray(x)[m0] for x,  m0 in zip(BAND_arr,    kept_flags)]
        df['PHOTFLAG_clean']   = [np.asarray(x)[m0] for x,  m0 in zip(PHOTFLAG_arr,    kept_flags)]
        df['detection_flag_clean']   = [np.asarray(x)[m0] > 0 for x,  m0 in zip(PHOTFLAG_arr,    kept_flags)]
        df['nobs'] = [(m==4096).sum() for m in df['PHOTFLAG_clean'].to_numpy()]
        df = df[df['nobs'] >= self.min_points]

        print(f"After Quality Filtering, Dataframe has {len(df)} entries", file=sys.stderr)

        if not self.group_classes:
            if (df['ELASTICC_class'].isnull()).any() and 'class' in df.columns:
                pass
            else:
                df['class'] = df['ELASTICC_class']

        df = df.drop(columns=['MJD','FLUXCAL','FLUXCALERR','BAND'])

        self.full_light_curves = df.dropna()
        self.full_class_names = self.full_light_curves['class'].to_list() #self.manager.list(df['class'].to_list())
        assert len(self.full_light_curves), f"No Valid Light Curves Found:{df}\nPHOTFLAGS was {flags}\ninclude_non_detections was {self.include_non_detections}"
        
    def setup(self, *args, **kwargs):

        if self.is_set_up:
            if not self.setup_from_data:
                self.label2class = dict(zip(self.class_map.values(), self.class_map.keys()))
                self.class_label_names = sorted(list(set(self.class_map.keys())))
                self.full_light_curve_array = [np.array([[]], dtype=np.float64)]
                self.meta_data = {}
                self.t_max = self.flux_stats['t_max']
                self.full_class_names = []

            else:
                return
        else:
            self.load_data()
            self.init_class_weights()
            self.init_light_curves()
            self.init_band_index()
            self.init_meta_data()
            self.init_data_stats()
            if self.fine_tune_data is not None:
                self.lightcurve_path = self.fine_tune_data
                #self.class_filter = None
                self.batch_size=16
                self.load_data()
                self.init_class_weights()
                self.init_light_curves()
                self.init_band_index()
                self.init_meta_data()

        self.dataset = LightCurvePreprocessor(        
            light_curves = self.full_light_curve_array,
            class_names = self.full_class_names,
            class_weights = self.class_weights,
            band_indices = self.band_array,
            band_weights = self.band_weights,
            flux_stats = self.flux_stats,
            min_points=self.min_points,
            max_points=self.max_points,
            meta_data=self.meta_data,
            **self.kwargs
        )

        dataset = self.dataset

        train_size = int(0.8 * len(dataset))
        val_size = int(0.1 * len(dataset))
        test_size = len(dataset) - train_size - val_size

        self.train_data, self.val_data, self.test_data = random_split(
            dataset,
            [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(42),
        )
        if self.balance_class_samples:
            self.train_sample_class_weights = self.sample_class_weights[self.train_data.indices]
            self.val_sample_class_weights = self.sample_class_weights[self.val_data.indices]
        self.val_generator = torch.Generator().manual_seed(42)
        self.is_set_up = True
        
    def init_class_weights(self):

        print("Weighting Classes...")
        if self.class_weights is None:
            self.class_label_names = []#self.manager.list()
            self.class_label_names.extend(sorted(list(set(self.full_class_names))))

        
            self.class_map = {}#self.manager.dict()
            class_label_names = [name for name in self.class_label_names if 'Unknown' != name]
            self.class_map.update(dict(zip(sorted(class_label_names), range(len(class_label_names)))))
            self.class_map['Unknown'] = -1
        
        self.label2class = {}#self.manager.dict()
        self.label2class.update(dict(zip(self.class_map.values(), self.class_map.keys())))

        self.class_counts = {}#self.manager.dict()
        self.class_counts.update({key: self.full_class_names.count(key)+1 for key in self.class_map})

        self.class_weights = {}#self.manager.dict()
        self.class_weights.update({key: len(self.full_class_names)/self.class_counts[key]/len(self.class_label_names) for key in self.class_counts})

        self.sample_class_weights = np.array([self.class_weights[c] for c in self.full_class_names])

    def init_meta_data(self):

        if self.include_meta_data:
            assert self.mode == 'parquet', "Only `mode='parquet'` supports meta data"

            columns = ['detection_flag_clean']
            meta_data_array = [
                np.column_stack([np.asarray(self.full_light_curves.iloc[i][c], dtype=np.float32) for c in columns])
                for i in tqdm(range(len(self.full_light_curves)), desc="Extracting PHOT Flags")
            ]
            columns = ['REDSHIFT_FINAL']
            redshift_data_array = [
                np.column_stack([np.asarray(self.full_light_curves.iloc[i][c], dtype=np.float32) for c in columns])
                for i in tqdm(range(len(self.full_light_curves)), desc="Extracting Redshifts")
            ]
            columns = ['REDSHIFT_FINAL_ERR']
            redshift_err_data_array = [
                np.column_stack([np.asarray(self.full_light_curves.iloc[i][c], dtype=np.float32) for c in columns])
                for i in tqdm(range(len(self.full_light_curves)), desc="Extracting Redshift Errors")
            ]
            columns = ['SNID']
            snid_data_array = [
                np.column_stack([np.asarray(self.full_light_curves.iloc[i][c], dtype=np.int64) for c in columns])
                for i in tqdm(range(len(self.full_light_curves)), desc="Extracting SNID")
            ]
            self.meta_data = {'detection_flag':meta_data_array}
            self.meta_data.update({'REDSHIFT_FINAL': redshift_data_array})
            self.meta_data.update({'SNID': snid_data_array})
            self.meta_data.update({'REDSHIFT_FINAL_ERR': redshift_err_data_array})

        if self.zero_non_detections:
            if self.include_meta_data:
                for arr, detection_flag in tqdm(zip(self.full_light_curve_array, meta_data_array), desc='Setting Negative Fluxes to Zero'):
                    arr[arr[:, 1]<0, 1] = 0.0
                    arr[detection_flag[:, 0]==0, 1] = 0.0
            else:
                for arr in tqdm(self.full_light_curve_array, desc='Setting Negative Fluxes to Zero'):
                    arr[arr[:, 1]<0, 1] = 0.0
         

    def init_light_curves(self):

        if self.mode == 'parquet':
            columns = ["MJD_clean", "FLUXCAL_clean", "FLUXCALERR_clean"]
            self.full_light_curve_array = [
                np.column_stack([np.asarray(self.full_light_curves.iloc[i][c], dtype=np.float32) for c in columns])
                for i in tqdm(range(len(self.full_light_curves)), desc="Extracting LCs")
            ]
        elif self.mode == 'pickle':
            columns = ["days_since_first_observation", "FLUXCAL", "FLUXCALERR"]
            self.full_light_curve_array = [
                df[columns].astype(np.float32).reset_index(drop=True).to_numpy(copy=True)
                for df in tqdm(self.full_light_curves, desc="Extracting LCs") if len(df) >= self.min_points
            ]
        else:
            raise ValueError(f"Mode ({self.mode}) invalid.")

        #if self.zero_non_detections:
        #    for arr in tqdm(self.full_light_curve_array, desc='Setting Negative Fluxes to Zero'):
        #        arr[:, 1][arr[:, 1]<0] = 0.0
        #        
        #        #assert (arr[:, 1] >= 0).all() # BE CAREFUL! MANAGED LISTS ARE NOT REGULARLY MUTABLE
        
        #self.full_light_curve_array = self.manager.list(self.full_light_curve_array)
        
    def init_band_index(self):

        if self.mode == 'pickle':

            self.band_array = [
                df["band" if "band" in df.columns else "filter"]
                .map(self.band_index_map)
                .reset_index(drop=True)
                .values
                for df in tqdm(self.full_light_curves, desc="Mapping Bands to Indices") if len(df) >= self.min_points
            ]
        elif self.mode == 'parquet':
            self.band_array = [
                np.array([self.band_index_map[x.lower()] for x in self.full_light_curves.iloc[i]["BAND_clean"]])
                for i in tqdm(range(len(self.full_light_curves)), desc="Mapping Bands to Indices")
            ]
        if self.band_weights is None:
            all_bands = np.hstack(self.band_array)
            n_bands = len(set(all_bands))
            bin_counts = np.bincount(all_bands, minlength=int(all_bands.max()))
            self.band_weights = {} #self.manager.dict()
            self.band_weights.update({key: len(all_bands)/bin_counts[key]/n_bands for key in range(len(bin_counts))})
            print("Found Band Weighting", self.band_weights, "from", bin_counts, file=sys.stderr)

    def init_data_stats(self):

        self.full_lengths = [] #self.manager.list()
        self.full_lengths.extend([len(arr) for arr in tqdm(self.band_array, desc="Getting Lengths")])
        self.max_length = max(self.full_lengths)

        if self.t_max == "infer":
            ts = np.array([lc[:, 0].max()-lc[:, 0].min() for lc in tqdm(self.full_light_curve_array, desc="Getting Time Stats")])
            self.t_max = 2*ts.std()/2 # +/- 1 sigma
            print("Inferred t_max =", self.t_max)
        print("Found Maximum Light Curve Length:", self.max_length)

        # get flux stats
        print("Getting Flux Stats...")
        flat_lcs = np.concatenate(self.full_light_curve_array, axis=0)

        self.flux_stats = {} #self.manager.dict()
        self.flux_stats['min'] = flat_lcs[:, 1].min()
        self.flux_stats['max'] = flat_lcs[:, 1].max()
        self.flux_stats['mean'] = flat_lcs[:, 1].mean()
        self.flux_stats['std'] = flat_lcs[:, 1].std()
        self.flux_stats['t_max'] = self.t_max
        print('Got the Following Flux Stats:')
        for key in self.flux_stats:
            print(key, '|', self.flux_stats[key])
        print(
            f"Dataset contains {len(self.full_light_curves)} samples"
        )

    def train_dataloader(self):
        if self.balance_class_samples:
            sampler = WeightedRandomSampler(self.train_sample_class_weights, len(self.train_data))
        else:
            sampler = None
        return DataLoader(
            self.train_data,
            batch_size=self.batch_size,
            shuffle=not self.balance_class_samples,
            num_workers=self.num_workers,
            collate_fn=enhanced_collate_fn,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            prefetch_factor=self.prefetch_factor,
            drop_last=True,
            in_order=True,
            sampler=sampler,
        )

    def val_dataloader(self):
        if self.balance_class_samples:
            sampler = WeightedRandomSampler(self.val_sample_class_weights, len(self.val_data), generator=torch.Generator().manual_seed(42))
        else:
            sampler = None
        return DataLoader(
            self.val_data,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=enhanced_collate_fn,
            pin_memory=self.pin_memory,
            persistent_workers=False,
            prefetch_factor=self.prefetch_factor,
            drop_last=True,
            worker_init_fn=seed_worker,
            sampler=sampler,
            in_order=True,
            generator=torch.Generator().manual_seed(42),
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_data,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=enhanced_collate_fn,
            pin_memory=False,
            persistent_workers=False,
            prefetch_factor=None,
            drop_last=False,
        )

def seed_worker(worker_id):
    """Seed function to ensure deterministic behavior in background workers."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    
def test():

    import matplotlib.pyplot as plt
    from tqdm import tqdm
    # Run a test of the modules
    lightcurve_path = "/projects/ncsa/caps/skai/data/ELAsTiCC/complete.parquet"
    class_filters = ['SNIa', 'SNII', 'SNIb/c', 'SNIax', 'SN91bg', 'SLSN', 'KN', 'CART', 'TDE', 'PISN', 'Dwarf Novae', 'ILOT', 'M-dwarf Flare']
    mode = 'parquet'
    augmentations = ['CutOffSample', 'FullSample', 'BandSample', 'SparseSample', 'CutOnSample']

    dataloader = LightCurveDataLoader(lightcurve_path=lightcurve_path, 
                                      mode=mode, class_filter=class_filters, 
                                      num_workers=1, augmentations=augmentations,
                                      zero_non_detections=True, include_meta_data=True,
                                      include_non_detections=True, group_classes=False, resample=False, 
                                      t_offset=-1.0, flux_normalization='minmax', time_normalization='std',
                                      t_max='infer', pin_memory=True)
    dataloader.setup()

    batch_data = []

    for batch in dataloader.test_dataloader():
        len(batch)
        for i in tqdm(range(len(batch['x_input']))):
            batch_data.append(batch['x_input'][i][batch['in_sample_mask'][i]])
            #print(batch_data[-1].shape)
    batch_data = np.vstack(batch_data)
    for i in range(3):
        name = ['Scaled Time', 'Scaled Flux', 'Scaled Flux Error'][i]
        plt.figure()
        plt.hist(batch_data[:, i], bins=int(np.sqrt(len(batch_data))), histtype='step')
        plt.xlabel(name)
        plt.ylabel('counts')
        #plt.yscale('log')
        plt.savefig(f'figs/tests/test_dataloader_hist_{name}.png')
        


    light_curve = batch['x_input'].detach().cpu().numpy()
    print('Batch Shape:', light_curve.shape[0])

    
    for i in tqdm(range(light_curve.shape[0])):
        band_idx = batch['band_idx'][i, :, 0].detach().cpu().numpy()
        index = batch['raw_idx'][i]
        raw_light_curve = dataloader.dataset.light_curves[index].copy()[:dataloader.dataset.max_points]
        lc = light_curve[i]
        lc[:, 1], lc[:, 2] = dataloader.dataset.flux_normalizer.inverse_transform(lc[:, 1], error=lc[:, 2])
        lc[:, 1], lc[:, 2] = dataloader.dataset.semilog_transform.inverse_transform(lc[:, 1], error=lc[:, 2])
        plt.figure()
        plt.scatter(lc[:, 0], lc[:, 1], c=band_idx, label='Untransformed')
        plt.scatter(lc[:len(raw_light_curve), 0], raw_light_curve[:, 1], c='k', label='Original', marker='x')
        plt.legend()
        plt.savefig(f'figs/tests/test_dataloader_{i}.png')
        plt.close("all")