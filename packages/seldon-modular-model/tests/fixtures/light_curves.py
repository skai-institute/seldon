"""Three fixed light curves that pin the package's outputs.

They are synthetic and deterministic, with peak fluxes typical of the
ELAsTiCC training set at zero point 27.5: a Bazin-shaped transient sampled on a
fixed cadence with fixed noise, so the same packets come back on every run.
One is LSST only, one mixes LSST with Roman, and one is ZTF only, which the
checkpoint has no training data for.
"""

import math

from seldon_model_contract import HeadRequest, InputKind, Packet, Point

PEAK_MJD = 61030.0
ZERO_POINT = 27.5


def _bazin(t: float, amplitude: float, rise: float, fall: float) -> float:
    """Return a Bazin transient's flux at time ``t``."""
    x = t - PEAK_MJD
    return amplitude * math.exp(-x / fall) / (1.0 + math.exp(-x / rise))


def _points(survey: str, bands: dict[str, float], start: float, cadence: float):
    """Sample each band on its own offset cadence across 80 days."""
    points = []
    for k, (band, amplitude) in enumerate(bands.items()):
        t = start + 0.37 * k
        i = 0
        while t < start + 80.0:
            flux = _bazin(t, amplitude, rise=4.0, fall=22.0)
            error = 0.05 * amplitude + 2.0
            # A fixed, bounded perturbation stands in for noise.
            flux += error * math.sin(1.7 * i + k)
            points.append(Point(survey, band, t, flux, error, ZERO_POINT, True))
            t += cadence
            i += 1
    return points


def packets() -> list[Packet]:
    """Return the three fixed packets, in a fixed order."""
    return [
        Packet(
            "lsst-only",
            tuple(_points("lsst", {"g": 150.0, "r": 200.0, "i": 170.0}, 61010.0, 3.0)),
        ),
        Packet(
            "lsst-roman",
            tuple(
                _points("lsst", {"r": 120.0, "i": 110.0}, 61012.0, 4.0)
                + _points("roman", {"F062": 130.0, "F106": 90.0}, 61011.0, 5.0)
            ),
        ),
        Packet(
            "ztf-only",
            tuple(_points("ztf", {"g": 160.0, "r": 180.0}, 61008.0, 2.5)),
        ),
    ]


def requests(objects: list[Packet]) -> list[HeadRequest]:
    """Request all three heads, with flux at four times in two LSST bands."""
    flux_inputs = {
        p.object_id: {
            InputKind.TIMES: (61020.0, 61030.0, 61045.0, 61090.0),
            InputKind.BANDS: (("lsst", "g"), ("lsst", "r")),
        }
        for p in objects
    }
    return [
        HeadRequest("flux_forecast", flux_inputs),
        HeadRequest("classification", {p.object_id: {} for p in objects}),
        HeadRequest("redshift", {p.object_id: {} for p in objects}),
    ]
