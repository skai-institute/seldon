"""Tests for loading light curves from an in-memory DataFrame.

FlexibleLightCurveDataLoader accepts its ``lightcurve_path`` as a parquet
path, a list of parquet paths, or a pandas DataFrame already in memory.
These tests pin the DataFrame route so a later refactor of ``load_data``
cannot drop it unnoticed, and check that the parquet route still works.
"""

import numpy as np
import pandas as pd
import pytest

import TAE.datasets.lightcurve_dataloader2 as loader_module
from TAE.datasets.lightcurve_dataloader2 import FlexibleLightCurveDataLoader

DETECTION_FLAG = 4096
SNIDS = [101, 102, 103]


def make_light_curves() -> pd.DataFrame:
    """Build three light curves in the one-row-per-object shape the loader reads.

    Each row holds array-valued photometry with six detections spaced ten
    days apart, so every row passes the loader's quality filters (at least
    ``min_points`` detections and no gap over 360 days).

    Returns:
        A DataFrame with one row per SNID.
    """
    n_points = 6
    rows = []
    for offset, snid in enumerate(SNIDS):
        rows.append(
            {
                "SNID": snid,
                "MJD": 60000.0 + 10.0 * np.arange(n_points),
                "FLUXCAL": 100.0 + offset + np.arange(n_points, dtype=float),
                "FLUXCALERR": np.full(n_points, 5.0),
                "BAND": np.array(["g", "r"] * (n_points // 2)),
                "PHOTFLAG": np.full(n_points, DETECTION_FLAG),
                "REDSHIFT_FINAL": 0.1,
                "REDSHIFT_FINAL_ERR": 0.01,
                "ELASTICC_class": "SNIa",
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def no_parquet_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every parquet read in the loader fail, so a file read cannot pass silently.

    Args:
        monkeypatch: pytest's monkeypatch fixture.
    """

    def refuse(*args, **kwargs):
        raise AssertionError("the loader tried to read a parquet file")

    monkeypatch.setattr(loader_module, "extract_column_names", refuse)
    monkeypatch.setattr(pd, "read_parquet", refuse)


def loaded_snids(lightcurve_path) -> list:
    """Run ``load_data`` on the given input and return the SNIDs it kept.

    Args:
        lightcurve_path: A DataFrame or a parquet path, as the loader accepts.

    Returns:
        The sorted SNIDs in the loader's ``full_light_curves`` table.
    """
    data_module = FlexibleLightCurveDataLoader(lightcurve_path=lightcurve_path)
    data_module.load_data()
    return sorted(data_module.full_light_curves["SNID"].tolist())


def test_dataframe_input_loads_every_light_curve_without_reading_files(
    no_parquet_reads: None,
) -> None:
    """A DataFrame passed as lightcurve_path is loaded in memory, row for row."""
    assert loaded_snids(make_light_curves()) == SNIDS


def test_parquet_path_input_still_loads(tmp_path) -> None:
    """A parquet path keeps working alongside the DataFrame route."""
    path = tmp_path / "light_curves.parquet"
    make_light_curves().to_parquet(path)

    assert loaded_snids(str(path)) == SNIDS
