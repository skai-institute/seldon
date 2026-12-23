"""The ``seldon-modular`` model package: the v1.3.0 ModularSELDON checkpoint.

``describe()`` states the package from constants and never loads the model.
``predict()`` prepares each packet on its own, runs every servable object in
one batched pass, and turns that pass into the three products. A problem with
one object becomes that object's refusal; the latent never leaves the package.
"""

from collections.abc import Sequence
from importlib import metadata

import numpy as np

from seldon_model_contract import (
    Declaration,
    HeadDeclaration,
    HeadRequest,
    InputKind,
    ObjectResult,
    Outcome,
    OutputKind,
    Packet,
    Product,
    Refusal,
    RefusalCode,
    TimeGrid,
    ValidatedRange,
)

from seldon_modular_model.bands import (
    ACCEPTED,
    CLASS_NAMES,
    LSST,
    LSST_BANDS,
    MAX_POINTS,
    MIN_POINTS,
    REDSHIFT_FLOOR,
    TRAINED_SPAN_DAYS,
    TRAINING_ZERO_POINT,
)
from seldon_modular_model.inference import ObjectOutputs
from seldon_modular_model.inference import run as run_batch
from seldon_modular_model.prepare import (
    FLUX_FORECAST,
    FluxRequest,
    PreparedObject,
    caveats,
    prepare_flux_request,
    prepare_packet,
)

DISTRIBUTION = "seldon-modular-model"
# Written out rather than read from the contract library, so installing a
# newer library never changes which contract this package claims to meet.
CONTRACT = "1.1"
CLASSIFICATION = "classification"
REDSHIFT = "redshift"
DEFAULT_GRID = TimeGrid(start_days=0.0, days_past_last=60.0, step_days=1.0)
TRAINED_RANGE = ValidatedRange(min_points=MIN_POINTS, max_points=MAX_POINTS)
TRAINED_FLUX_RANGE = ValidatedRange(
    min_points=MIN_POINTS, max_points=MAX_POINTS, max_eval_span_days=TRAINED_SPAN_DAYS
)

_CONDITIONING = (
    f"Conditions on at most {MAX_POINTS} points, the most it was trained on; a "
    f"longer light curve is cut to {MAX_POINTS} evenly spaced points in time "
    "order and draws a truncated_light_curve caveat. Fewer than "
    f"{MIN_POINTS} detections, the fewest a training light curve had, draws a "
    "sparse_light_curve caveat."
)
_FLUX_DESCRIPTION = (
    "Flux and its uncertainty at the requested times and bands, from the "
    f"model's spectral decoder, at AB zero point {TRAINING_ZERO_POINT}. Input "
    "fluxes are rescaled from each point's own zero point. Requested times "
    f"more than {TRAINED_SPAN_DAYS:g} days after the first point draw an "
    "eval_span_beyond_training caveat. A requested band outside the accepted "
    "pairs is refused with unsupported_request. " + _CONDITIONING
)
_CLASS_DESCRIPTION = (
    f"Probability of each of the checkpoint's {len(CLASS_NAMES)} transient "
    f"classes ({', '.join(CLASS_NAMES)}), from its energy-based classifier. "
    + _CONDITIONING
)
_REDSHIFT_DESCRIPTION = (
    "Redshift from the model's redshift decoder. The uncertainty combines, in "
    "quadrature, the model's approximate latent posterior carried through the "
    "redshift decoder to first order, and the training likelihood floor "
    f"{REDSHIFT_FLOOR:g}(1+z). The posterior width is weakly calibrated (it was trained with "
    "a small evidence-bound weight), so treat the uncertainty as indicative. "
    + _CONDITIONING
)


class ModularPackage:
    """The ``seldon-modular`` model package."""

    def describe(self) -> Declaration:
        """Return the package's accepted pairs and its three heads.

        Returns:
            The declaration, built from constants without loading the model.
        """
        return Declaration(
            package_name=DISTRIBUTION,
            package_version=metadata.version(DISTRIBUTION),
            contract_version=CONTRACT,
            accepted=ACCEPTED,
            heads=(
                HeadDeclaration(
                    FLUX_FORECAST,
                    OutputKind.FLUX_SERIES,
                    {
                        InputKind.TIMES: DEFAULT_GRID,
                        InputKind.BANDS: tuple((LSST, b) for b in LSST_BANDS),
                    },
                    _FLUX_DESCRIPTION,
                    validated_range=TRAINED_FLUX_RANGE,
                    producible=ACCEPTED,
                ),
                HeadDeclaration(
                    CLASSIFICATION,
                    OutputKind.CLASS_PROBABILITIES,
                    description=_CLASS_DESCRIPTION,
                    validated_range=TRAINED_RANGE,
                ),
                HeadDeclaration(
                    REDSHIFT,
                    OutputKind.SCALAR,
                    description=_REDSHIFT_DESCRIPTION,
                    validated_range=TRAINED_RANGE,
                    uncertainty_calibrated=False,
                ),
            ),
        )

    def predict(
        self, packets: Sequence[Packet], requests: Sequence[HeadRequest]
    ) -> list[ObjectResult]:
        """Run the requested heads for every packet.

        Args:
            packets: The objects, with unique ids.
            requests: The heads to run, with concrete inputs per object.

        Returns:
            One result per packet, in packet order, with one outcome per
            requested head.
        """
        prepared = [prepare_packet(packet) for packet in packets]
        flux_head = next((r for r in requests if r.head == FLUX_FORECAST), None)
        servable = [obj for obj in prepared if isinstance(obj, PreparedObject)]
        flux_requests = {
            obj.object_id: prepare_flux_request(
                obj, flux_head.for_object(obj.object_id)
            )
            for obj in servable
            if flux_head is not None
        }
        outputs = {}
        if servable:
            ran = run_batch(
                servable, [flux_requests.get(obj.object_id) for obj in servable]
            )
            outputs = {
                obj.object_id: out for obj, out in zip(servable, ran, strict=True)
            }

        results = []
        for packet, obj in zip(packets, prepared, strict=True):
            outcomes: dict[str, Outcome] = {}
            for request in requests:
                if isinstance(obj, Refusal):
                    outcomes[request.head] = obj
                else:
                    outcomes[request.head] = _outcome(
                        request.head,
                        obj,
                        outputs[obj.object_id],
                        flux_requests.get(obj.object_id),
                    )
            results.append(ObjectResult(packet.object_id, outcomes))
        return results


def _outcome(
    head: str, obj: PreparedObject, out: ObjectOutputs, flux: FluxRequest | None
) -> Outcome:
    """Return one head's outcome for one served object.

    Args:
        head: The requested head.
        obj: The prepared object.
        out: The model's outputs for the object.
        flux: The object's flux request, when the flux head was requested.

    Returns:
        The product, or the refusal that applies to this head alone.
    """
    if not _finite(head, out, flux):
        return Refusal(
            RefusalCode.INCOMPATIBLE_CHECKPOINT.value,
            "the model produced a non-finite value for this object",
            {},
        )
    if head == CLASSIFICATION:
        return Product(
            OutputKind.CLASS_PROBABILITIES,
            {"probabilities": dict(out.class_probabilities)},
            caveats(obj, head),
        )
    if head == REDSHIFT:
        return Product(
            OutputKind.SCALAR,
            {"value": out.redshift, "uncertainty": out.redshift_uncertainty},
            caveats(obj, head),
        )
    if head == FLUX_FORECAST and flux is not None:
        if flux.refusal is not None:
            return flux.refusal
        return Product(
            OutputKind.FLUX_SERIES,
            {
                "times": list(flux.mjd),
                "bands": [list(p) for p in flux.pairs],
                "flux": [float(f) for f in out.flux],
                "flux_err": [float(f) for f in out.flux_err],
                "zero_point": TRAINING_ZERO_POINT,
            },
            caveats(obj, head, flux),
        )
    return Refusal(
        RefusalCode.INCOMPATIBLE_CHECKPOINT.value,
        f"this package has no head named {head!r}",
        {},
    )


def _finite(head: str, out: ObjectOutputs, flux: FluxRequest | None) -> bool:
    """Say whether every value one head would return for an object is finite.

    Args:
        head: The requested head.
        out: The model's outputs for the object.
        flux: The object's flux request, when the flux head was requested.

    Returns:
        False when the head's product would carry a NaN or infinity.
    """
    if head == CLASSIFICATION:
        values = list(out.class_probabilities.values())
    elif head == REDSHIFT:
        values = [out.redshift, out.redshift_uncertainty]
    elif head == FLUX_FORECAST and flux is not None and flux.refusal is None:
        values = [*out.flux, *out.flux_err]
    else:
        return True
    return bool(np.all(np.isfinite(values)))
