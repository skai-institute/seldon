"""Turn one packet into a light curve the model can take, or a refusal.

Everything here is per object, so one object's problem never reaches
another's, and nothing here imports torch. The order of the steps matters:
points from pairs this package does not accept are set aside before zero
points are checked, so a bad point the package would never use cannot
refuse the object.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from seldon_model_contract import (
    Caveat,
    CaveatCode,
    InputKind,
    Packet,
    Refusal,
    RefusalCode,
)

from seldon_modular_model.bands import (
    CHECKPOINT_BAND,
    MAX_POINTS,
    MIN_POINTS,
    TRAINED_SPAN_DAYS,
    TRAINING_ZERO_POINT,
    UNTRAINED,
    Pair,
)

FLUX_FORECAST = "flux_forecast"


@dataclass
class PreparedObject:
    """One packet's light curve, ready to encode.

    Attributes:
        object_id: The packet's object id.
        times: Days since the first kept point, in float64.
        flux: Flux at the training zero point.
        flux_err: Flux uncertainty at the training zero point.
        detected: Whether each point is a detection.
        bands: The checkpoint's band name for each point.
        t0: MJD of the first kept point.
        n_usable: Usable points before any cut to the training maximum.
        n_detected: Usable detections before that cut; training required at
            least ``MIN_POINTS`` of them.
        observed_untrained: Untrained pairs among the kept points, sorted.
        excluded: Points left out, counted per unaccepted pair.
    """

    object_id: str
    times: np.ndarray
    flux: np.ndarray
    flux_err: np.ndarray
    detected: np.ndarray
    bands: tuple[str, ...]
    t0: float
    n_usable: int
    n_detected: int
    observed_untrained: tuple[Pair, ...]
    excluded: dict[Pair, int] = field(default_factory=dict)


@dataclass
class FluxRequest:
    """The flux head's evaluation points for one object.

    Attributes:
        times: Days since the object's first kept point, time-major: every
            requested band at the first time, then at the next.
        pairs: The requested pair at each evaluation point.
        bands: The checkpoint's band name at each evaluation point.
        mjd: The requested MJD at each evaluation point.
        refusal: Set when the flux head cannot serve the request.
    """

    times: np.ndarray
    pairs: list[Pair]
    bands: list[str]
    mjd: list[float]
    refusal: Refusal | None = None


def _sorted_pairs(pairs: Iterable[Pair]) -> list[list[str]]:
    """Return pairs as sorted ``[survey, band]`` lists."""
    return sorted([list(p) for p in pairs])


_FLOAT32_MAX = float(np.finfo(np.float32).max)


def _fits_float32(value: float) -> bool:
    """Say whether a value is finite and stays finite in float32."""
    return math.isfinite(value) and abs(value) <= _FLOAT32_MAX


def prepare_packet(packet: Packet) -> PreparedObject | Refusal:
    """Prepare one packet, or refuse it with the contract's reason.

    Args:
        packet: The object's points.

    Returns:
        The prepared light curve, or the refusal that applies to every head.
    """
    kept = []
    excluded: dict[Pair, int] = {}
    for point in packet.points:
        pair = (point.survey, point.band)
        if pair in CHECKPOINT_BAND:
            kept.append(point)
        else:
            excluded[pair] = excluded.get(pair, 0) + 1
    if not kept:
        return Refusal(
            RefusalCode.UNKNOWN_BAND.value,
            "no point is in a survey and band this package accepts",
            {"pairs": _sorted_pairs(excluded)},
        )
    if any(p.zero_point is None for p in kept):
        return Refusal(
            RefusalCode.MISSING_ZERO_POINT.value,
            "a point in an accepted band has no flux zero point",
            {},
        )

    with np.errstate(over="ignore", invalid="ignore"):
        scale = [10.0 ** (0.4 * (TRAINING_ZERO_POINT - p.zero_point)) for p in kept]
        rows = [
            (p.time, p.survey, p.band, p.flux * s, p.flux_err * s, p.detected)
            for p, s in zip(kept, scale, strict=True)
        ]
    # The model was trained in float32, so a value beyond float32's range is
    # outside anything it saw and as unusable as a NaN.
    usable = [r for r in rows if all(_fits_float32(v) for v in (r[0], r[3], r[4]))]
    if not usable:
        return Refusal(
            RefusalCode.NO_USABLE_OBSERVATIONS.value,
            "every point in an accepted band has a time, flux, uncertainty, or "
            "zero point that is non-finite or too large for the model",
            {},
        )

    # A total order, so the cut below and every tie depend only on the points,
    # never on the order they arrived in.
    usable.sort(key=lambda r: (r[0], r[1], r[2], r[3], r[4], r[5]))
    n_usable = len(usable)
    n_detected = sum(1 for r in usable if r[5])
    if n_usable > MAX_POINTS:
        index = np.round(np.linspace(0, n_usable - 1, MAX_POINTS)).astype(int)
        usable = [usable[i] for i in index]

    mjd = np.array([r[0] for r in usable], dtype=np.float64)
    t0 = float(mjd[0])
    observed = {(r[1], r[2]) for r in usable}
    return PreparedObject(
        object_id=packet.object_id,
        times=mjd - t0,
        flux=np.array([r[3] for r in usable], dtype=np.float64),
        flux_err=np.array([r[4] for r in usable], dtype=np.float64),
        detected=np.array([r[5] for r in usable], dtype=bool),
        bands=tuple(CHECKPOINT_BAND[(r[1], r[2])] for r in usable),
        t0=t0,
        n_usable=n_usable,
        n_detected=n_detected,
        observed_untrained=tuple(sorted(observed & UNTRAINED)),
        excluded=excluded,
    )


def prepare_flux_request(
    obj: PreparedObject, inputs: Mapping[InputKind, Sequence[Any]]
) -> FluxRequest:
    """Resolve the flux head's requested points for one prepared object.

    Args:
        obj: The prepared object.
        inputs: The object's concrete ``times`` (MJD) and ``bands`` (pairs).

    Returns:
        The evaluation points, or a request carrying the flux head's refusal
        when it names a pair this package cannot produce.
    """
    times = [float(t) for t in inputs.get(InputKind.TIMES, ())]
    pairs = [tuple(b) for b in inputs.get(InputKind.BANDS, ())]
    # Every accepted pair is producible, so a pair outside them is a request
    # the package cannot serve, whether or not the contract registers it.
    unproducible = sorted({p for p in pairs if p not in CHECKPOINT_BAND})
    if unproducible:
        return FluxRequest(
            np.zeros(0),
            [],
            [],
            [],
            Refusal(
                RefusalCode.UNSUPPORTED_REQUEST.value,
                "a requested band is not one this package can produce",
                {"pairs": [list(p) for p in unproducible]},
            ),
        )
    grid = [(t, p) for t in times for p in pairs]
    return FluxRequest(
        times=np.array([t for t, _ in grid], dtype=np.float64) - obj.t0,
        pairs=[p for _, p in grid],
        bands=[CHECKPOINT_BAND[p] for _, p in grid],
        mjd=[t for t, _ in grid],
    )


def caveats(
    obj: PreparedObject, head: str, flux: FluxRequest | None = None
) -> tuple[Caveat, ...]:
    """Return the caveats for one head's product for one object.

    Only the flux head evaluates at requested bands and times, so only it
    counts requested untrained bands and long evaluation spans.

    Args:
        obj: The prepared object.
        head: The head whose product the caveats go on.
        flux: The flux head's request, when ``head`` is the flux head.

    Returns:
        The caveats, in a fixed order.
    """
    found = []
    # Detections are a subset of the points, so this also covers a curve with
    # fewer than MIN_POINTS points. The detection count goes in the detail
    # because the contract's point count alone would not show why it fired.
    if obj.n_detected < MIN_POINTS:
        found.append(
            Caveat(
                CaveatCode.SPARSE_LIGHT_CURVE.value,
                {
                    "n_observations": obj.n_usable,
                    "n_detections": obj.n_detected,
                    "min_points": MIN_POINTS,
                },
            )
        )
    if obj.n_usable > MAX_POINTS:
        found.append(
            Caveat(
                CaveatCode.TRUNCATED_LIGHT_CURVE.value,
                {"n_observations": obj.n_usable, "max_points": MAX_POINTS},
            )
        )
    untrained = set(obj.observed_untrained)
    span = 0.0
    if head == FLUX_FORECAST and flux is not None:
        untrained |= {p for p in flux.pairs if p in UNTRAINED}
        span = float(flux.times.max()) if len(flux.times) else 0.0
    if untrained:
        found.append(
            Caveat(CaveatCode.UNTRAINED_BAND.value, {"bands": _sorted_pairs(untrained)})
        )
    if span > TRAINED_SPAN_DAYS:
        found.append(
            Caveat(CaveatCode.EVAL_SPAN_BEYOND_TRAINING.value, {"eval_span_days": span})
        )
    if obj.excluded:
        found.append(
            Caveat(
                CaveatCode.EXCLUDED_POINTS.value,
                {
                    "pairs": _sorted_pairs(obj.excluded),
                    "n_points": sum(obj.excluded.values()),
                },
            )
        )
    return tuple(found)
