"""This process's model: where it comes from, and the one cached load.

The model loads once per process, on first use, under a lock. Before it
loads, torch's thread pool is pinned to ``SELDON_TORCH_THREADS`` (left at
torch's default, the pool is sized to the host's cores and a CPU quota then
makes forecasts far slower), and sncosmo is pointed at the filter curves
shipped in this package, so building the model's band embeddings makes no
network call.
"""

import contextlib
import hashlib
import io
import logging
import os
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = PACKAGE_DIR / "checkpoints" / "modular-seldon-v1.3.0"
SNCOSMO_DATA_DIR = PACKAGE_DIR / "sncosmo_data"
CHECKPOINT_SHA256 = "5ca2e5dc4e87cbb266ae23cee34d25d81051674a15bc66d4bb3441fde2c9054e"

_LOAD_LOCK = threading.Lock()


class IncompatibleCheckpointError(RuntimeError):
    """The configured checkpoint is not the one this package was built for."""


@dataclass(frozen=True)
class Settings:
    """Where the checkpoint is and how many threads torch may use.

    Attributes:
        checkpoint_path: The Lightning checkpoint file
            (``SELDON_CHECKPOINT_PATH``).
        hparams_path: The ``hparams.yaml`` it was trained with
            (``SELDON_HPARAMS_PATH``).
        torch_threads: torch's intra-op thread count; set it to the
            container's CPU limit (``SELDON_TORCH_THREADS``).
    """

    checkpoint_path: Path
    hparams_path: Path
    torch_threads: int


@dataclass(frozen=True)
class LoadedModel:
    """The ready model and the vocabulary it was built with.

    Attributes:
        model: The library's ``ModularSELDONModel``, on CPU, in eval mode.
        band_index: Every band name the model knows, aliases included, to
            its band index.
        untrained_bands: The primary band names no training light curve
            had a point in.
        library_version: The installed ``seldon_core`` version.
    """

    model: Any
    band_index: dict[str, int]
    untrained_bands: frozenset[str]
    library_version: str


def get_settings() -> Settings:
    """Read the settings from the environment, with the shipped defaults.

    Returns:
        The settings. An empty variable counts as unset.

    Raises:
        ValueError: When ``SELDON_TORCH_THREADS`` is not a positive integer.
    """
    checkpoint = os.environ.get("SELDON_CHECKPOINT_PATH") or str(
        CHECKPOINT_DIR / "best.ckpt"
    )
    hparams = os.environ.get("SELDON_HPARAMS_PATH") or str(
        CHECKPOINT_DIR / "hparams.yaml"
    )
    threads = int(os.environ.get("SELDON_TORCH_THREADS") or 1)
    if threads < 1:
        raise ValueError("SELDON_TORCH_THREADS must be at least 1")
    return Settings(Path(checkpoint), Path(hparams), threads)


@lru_cache(maxsize=1)
def _cached_model() -> LoadedModel:
    """Return this process's model, loading it on the first call."""
    return load_model(get_settings())


def loaded_model() -> LoadedModel:
    """Return this process's model, loading it once on the first call.

    Returns:
        The loaded model, the same object for every caller in the process.
    """
    with _LOAD_LOCK:
        return _cached_model()


loaded_model.cache_clear = _cached_model.cache_clear  # type: ignore[attr-defined]


def _sha256(path: Path) -> str:
    """Return the hex sha256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _use_shipped_filter_curves() -> None:
    """Point sncosmo at the filter curves shipped in this package.

    sncosmo resolves its data directory once and caches it; if anything in
    this process resolved it first, the shipped curves would be bypassed and
    missing ones fetched over the network, so that case is refused.

    Raises:
        RuntimeError: If sncosmo already resolved a different data directory.
    """
    os.environ["SNCOSMO_DATA_DIR"] = str(SNCOSMO_DATA_DIR)
    import sncosmo.builtins

    resolved = sncosmo.builtins.DATADIR._checked_rootdir
    if resolved is not None and Path(resolved) != SNCOSMO_DATA_DIR:
        raise RuntimeError(
            f"sncosmo already reads filter curves from {resolved}; this "
            f"package needs {SNCOSMO_DATA_DIR}. Load the model before anything "
            "else in the process uses sncosmo data."
        )


def load_model(settings: Settings) -> LoadedModel:
    """Build the model the checkpoint describes and load its weights on CPU.

    Call it through ``loaded_model``; each call here builds a new model.

    Args:
        settings: Which checkpoint to load and how many threads torch may use.

    Returns:
        The ready model and its band vocabulary.

    Raises:
        IncompatibleCheckpointError: If the checkpoint's digest is not the
            shipped one, or its weights do not match the model exactly.
        RuntimeError: If torch compilation is enabled in this process.
    """
    started = time.perf_counter()
    if _sha256(settings.checkpoint_path) != CHECKPOINT_SHA256:
        raise IncompatibleCheckpointError(
            f"{settings.checkpoint_path} does not have the shipped checkpoint's "
            f"sha256 {CHECKPOINT_SHA256}; this package serves only that file."
        )

    import torch
    import torch._dynamo

    if not torch._dynamo.config.disable:
        raise RuntimeError(
            "torch compilation is enabled; set TORCH_COMPILE_DISABLE=1 before "
            "torch is first imported. Only the uncompiled mode is qualified."
        )
    torch.set_num_threads(settings.torch_threads)
    _use_shipped_filter_curves()

    from omegaconf import OmegaConf
    from seldon_core.models.factory import get_module

    config = OmegaConf.to_container(OmegaConf.load(settings.hparams_path))
    # The library prints progress to stdout while it builds the model.
    with contextlib.redirect_stdout(io.StringIO()):
        model = get_module(
            config["model_params"]["name"], config["model_params"]["config"]
        )

    checkpoint = torch.load(
        settings.checkpoint_path, map_location="cpu", weights_only=True
    )
    state = {
        key.removeprefix("model."): value
        for key, value in checkpoint["state_dict"].items()
    }
    keys = model.load_state_dict(state, strict=False)
    if keys.missing_keys or keys.unexpected_keys:
        raise IncompatibleCheckpointError(
            f"{settings.checkpoint_path} does not match the model built from "
            f"{settings.hparams_path}: missing keys {keys.missing_keys}, "
            f"unexpected keys {keys.unexpected_keys}."
        )
    model.eval()

    bandpass = model.embedder.band_embedding.bandpass
    band_index = {name: int(index) for name, index in bandpass.items()}
    weights = config["dataset"]["config"]["band_weights"]
    primary = {name: index for name, index in band_index.items() if len(name) > 1}
    untrained = frozenset(
        name
        for name, index in primary.items()
        if index not in weights or weights[index] == float("inf")
    )
    loaded = LoadedModel(
        model=model,
        band_index=band_index,
        untrained_bands=untrained,
        library_version=metadata.version("seldon_core"),
    )
    logger.info(
        "Loaded ModularSELDON checkpoint %s (seldon_core %s) in %.2f s",
        settings.checkpoint_path,
        loaded.library_version,
        time.perf_counter() - started,
    )
    return loaded
