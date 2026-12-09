"""The model's pass over prepared objects, and the three heads.

Each object runs on its own, in float64. Batched float32 kernels round
differently with batch shape and CPU, by more than the contract's 1e-4
batch-independence tolerance; one object at a time in float64 makes an
object's outputs independent of its batch and reproducible across machines,
and bounds peak memory by the largest object rather than the batch. The
encoder, classifier, and flux decoder run
without gradients. The redshift head needs one gradient: its uncertainty
carries the model's approximate latent posterior through the redshift
decoder to first order, so it runs with gradients enabled on its own.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from seldon_modular_model import runtime
from seldon_modular_model.bands import CLASS_NAMES, REDSHIFT_FLOOR
from seldon_modular_model.prepare import FluxRequest, PreparedObject

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class ObjectOutputs:
    """The three heads' raw outputs for one object.

    Attributes:
        class_probabilities: Class name to probability.
        redshift: The redshift estimate.
        redshift_uncertainty: Its one-sigma uncertainty.
        flux: Flux at each requested point, at the training zero point.
        flux_err: Flux uncertainty at each requested point.
    """

    class_probabilities: dict[str, float]
    redshift: float
    redshift_uncertainty: float
    flux: np.ndarray
    flux_err: np.ndarray


def run(
    objects: Sequence[PreparedObject], flux_requests: Sequence[FluxRequest | None]
) -> list[ObjectOutputs]:
    """Run the model over prepared objects, one object at a time.

    Args:
        objects: The prepared objects.
        flux_requests: Each object's flux request, or None when the flux head
            was not requested or was refused for it.

    Returns:
        One set of outputs per object, in order.
    """
    return [
        _run_together([obj], [request])[0]
        for obj, request in zip(objects, flux_requests, strict=True)
    ]


def _run_together(
    objects: Sequence[PreparedObject], flux_requests: Sequence[FluxRequest | None]
) -> list[ObjectOutputs]:
    """Run the model once over objects padded to a common length.

    Args:
        objects: The prepared objects, at least one.
        flux_requests: Each object's flux request, or None when the flux head
            was not requested or was refused for it.

    Returns:
        One set of outputs per object, in order.
    """
    import torch

    loaded = runtime.loaded_model()
    model, band_index = loaded.model, loaded.band_index
    size = len(objects)
    length = max(len(o.times) for o in objects)

    time = torch.zeros(size, length, dtype=torch.float64)
    flux = torch.zeros(size, length, dtype=torch.float64)
    flux_err = torch.zeros(size, length, dtype=torch.float64)
    band = torch.zeros(size, length, dtype=torch.long)
    detected = torch.zeros(size, length, dtype=torch.long)
    mask = torch.zeros(size, length, dtype=torch.bool)
    for row, obj in enumerate(objects):
        n = len(obj.times)
        time[row, :n] = torch.from_numpy(obj.times)
        flux[row, :n] = torch.from_numpy(obj.flux)
        flux_err[row, :n] = torch.from_numpy(obj.flux_err)
        band[row, :n] = torch.tensor([band_index[b] for b in obj.bands])
        detected[row, :n] = torch.from_numpy(obj.detected.astype(np.int64))
        mask[row, :n] = True

    requests = [
        r if r is not None and r.refusal is None else None for r in flux_requests
    ]
    points = max((len(r.times) for r in requests if r is not None), default=0)

    # The decoder is not class-conditional, so the class index the forward pass
    # requires is never used.
    unused_class_idx = torch.zeros(size, dtype=torch.long)
    with torch.no_grad():
        encoded = model(
            time,
            flux,
            flux_err,
            band,
            detected,
            mask=mask,
            class_idx=unused_class_idx,
        )
        z_mean, z_sigma = encoded["z_mean"], encoded["z_sigma"]
        probabilities = model.predict_class(encoded["memory"], probs=True).numpy()

        flux_pred = flux_err_pred = np.zeros((size, 0))
        if points:
            eval_time = torch.zeros(size, points, dtype=torch.float64)
            eval_band = torch.zeros(size, points, dtype=torch.long)
            for row, request in enumerate(requests):
                if request is not None and len(request.times):
                    n = len(request.times)
                    eval_time[row, :n] = torch.from_numpy(request.times)
                    eval_band[row, :n] = torch.tensor(
                        [band_index[b] for b in request.bands]
                    )
            decoded_flux, decoded_err, _ = model.decode(z_mean, eval_time, eval_band)
            flux_pred, flux_err_pred = decoded_flux.numpy(), decoded_err.numpy()

    redshift, uncertainty = _redshift(model, z_mean, z_sigma)

    outputs = []
    for row, request in enumerate(requests):
        n = len(request.times) if request is not None else 0
        outputs.append(
            ObjectOutputs(
                class_probabilities={
                    name: float(p)
                    for name, p in zip(CLASS_NAMES, probabilities[row], strict=True)
                },
                redshift=float(redshift[row]),
                redshift_uncertainty=float(uncertainty[row]),
                flux=flux_pred[row, :n].astype(np.float64),
                flux_err=flux_err_pred[row, :n].astype(np.float64),
            )
        )
    return outputs


def _redshift(
    model: Any, z_mean: "torch.Tensor", z_sigma: "torch.Tensor"
) -> tuple[np.ndarray, np.ndarray]:
    """Return each object's redshift and its one-sigma uncertainty.

    The model predicts one redshift per object from its latent mean. Its
    approximate posterior gives the latent a width; to first order that
    width moves the redshift by the decoder's gradient times the width. The
    training likelihood's floor, 0.05(1+z), is added in quadrature.

    Args:
        model: The loaded model.
        z_mean: The latent means, one row per object.
        z_sigma: The latent standard deviations, one row per object.

    Returns:
        The redshifts and their uncertainties.
    """
    import torch

    latent = z_mean.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        redshift = model.decoder.compute_parameters(latent)["redshift"]
        # Each redshift depends only on its own row, so the gradient of the
        # sum is each row's own gradient.
        (gradient,) = torch.autograd.grad(redshift.sum(), latent)
    propagated = torch.sqrt(torch.sum((gradient * z_sigma) ** 2, dim=-1))
    floor = REDSHIFT_FLOOR * (1.0 + redshift.detach())
    total = torch.sqrt(propagated**2 + floor**2)
    return redshift.detach().numpy(), total.numpy()
