"""The package end to end, through ``predict`` with the three heads."""

import dataclasses
import math

import numpy as np
import pytest
from seldon_model_contract import (
    CaveatCode,
    HeadRequest,
    InputKind,
    OutputKind,
    Packet,
    Point,
    Product,
    Refusal,
    RefusalCode,
)

from seldon_modular_model.bands import REDSHIFT_FLOOR
from seldon_modular_model.package import ModularPackage
from tests.fixtures.light_curves import packets, requests

PACKAGE = ModularPackage()


def _neighbours(n: int) -> list[Packet]:
    """Return n other objects: the fixtures shifted in time and scaled."""
    found = []
    for k in range(n):
        base = packets()[k % 3]
        points = tuple(
            dataclasses.replace(p, time=p.time + 3.1 * k, flux=p.flux * (1 + 0.05 * k))
            for p in base.points
        )
        found.append(Packet(f"neighbour-{k}", points))
    return found


def _by_id(results):
    return {r.object_id: r.outcomes for r in results}


def test_each_object_agrees_in_batches_of_one_and_thirty_two():
    golden = packets()
    alone = {}
    for packet in golden:
        alone.update(_by_id(PACKAGE.predict([packet], requests([packet]))))
    crowd = _neighbours(29)[:14] + golden + _neighbours(29)[14:]
    together = _by_id(PACKAGE.predict(crowd, requests(crowd)))
    for packet in golden:
        a, b = alone[packet.object_id], together[packet.object_id]
        np.testing.assert_allclose(
            b["flux_forecast"].payload["flux"],
            a["flux_forecast"].payload["flux"],
            rtol=1e-4,
        )
        for name, p in a["classification"].payload["probabilities"].items():
            assert b["classification"].payload["probabilities"][name] == pytest.approx(
                p, abs=1e-4
            )
        for key in ("value", "uncertainty"):
            assert b["redshift"].payload[key] == pytest.approx(
                a["redshift"].payload[key], abs=1e-4
            )


def test_the_same_batch_twice_gives_identical_results():
    golden = packets()
    first = PACKAGE.predict(golden, requests(golden))
    second = PACKAGE.predict(golden, requests(golden))
    assert [r.to_dict() for r in first] == [r.to_dict() for r in second]


def test_classification_covers_the_twelve_classes():
    golden = packets()
    for result in PACKAGE.predict(golden, requests(golden)):
        product = result.outcomes["classification"]
        assert product.kind == OutputKind.CLASS_PROBABILITIES
        probabilities = product.payload["probabilities"]
        assert len(probabilities) == 12
        assert "Unknown" not in probabilities
        assert sum(probabilities.values()) == pytest.approx(1.0, abs=1e-6)


def test_redshift_uncertainty_is_at_least_the_training_floor():
    golden = packets()
    excess = []
    for result in PACKAGE.predict(golden, requests(golden)):
        payload = result.outcomes["redshift"].payload
        z, sigma = payload["value"], payload["uncertainty"]
        assert math.isfinite(z) and z >= 0.0
        floor = REDSHIFT_FLOOR * (1.0 + z)
        assert sigma >= floor
        excess.append(math.sqrt(sigma**2 - floor**2))
    # The part carried from the latent posterior is real and object-specific.
    assert all(e > 0.0 for e in excess)
    assert len({round(e, 9) for e in excess}) == 3


def test_flux_series_is_time_major_at_the_training_zero_point():
    golden = packets()[:1]
    (result,) = PACKAGE.predict(golden, requests(golden))
    product = result.outcomes["flux_forecast"]
    payload = product.payload
    assert payload["zero_point"] == 27.5
    assert list(payload["times"]) == [
        61020.0,
        61020.0,
        61030.0,
        61030.0,
        61045.0,
        61045.0,
        61090.0,
        61090.0,
    ]
    assert [list(b) for b in payload["bands"]] == [["lsst", "g"], ["lsst", "r"]] * 4
    assert len(payload["flux"]) == len(payload["flux_err"]) == 8


def test_a_refused_object_and_a_served_one_keep_packet_order():
    bad = Packet("bad", (Point("atlas", "o", 61000.0, 1.0, 1.0, 27.5, True),))
    batch = [bad] + packets()[:1]
    results = PACKAGE.predict(batch, requests(batch))
    assert [r.object_id for r in results] == ["bad", "lsst-only"]
    assert results[0].outcomes["redshift"].code == RefusalCode.UNKNOWN_BAND.value
    assert isinstance(results[1].outcomes["redshift"], Product)


def test_only_the_requested_heads_are_answered():
    golden = packets()
    only = [HeadRequest("classification", {p.object_id: {} for p in golden})]
    for result in PACKAGE.predict(golden, only):
        assert set(result.outcomes) == {"classification"}


def test_an_empty_band_list_gives_an_empty_flux_series():
    golden = packets()[:1]
    request = HeadRequest(
        "flux_forecast",
        {golden[0].object_id: {InputKind.TIMES: (61020.0,), InputKind.BANDS: ()}},
    )
    (result,) = PACKAGE.predict(golden, [request])
    payload = result.outcomes["flux_forecast"].payload
    assert list(payload["flux"]) == [] and list(payload["times"]) == []


@pytest.mark.parametrize("pair", [("atlas", "o"), ("jwst", "F070W")])
def test_an_unproducible_requested_band_refuses_only_the_flux_head(pair):
    golden = packets()[:1]
    request = HeadRequest(
        "flux_forecast",
        {golden[0].object_id: {InputKind.TIMES: (61020.0,), InputKind.BANDS: (pair,)}},
    )
    classify = HeadRequest("classification", {golden[0].object_id: {}})
    redshift = HeadRequest("redshift", {golden[0].object_id: {}})
    (result,) = PACKAGE.predict(golden, [request, classify, redshift])
    assert isinstance(result.outcomes["redshift"], Product)
    assert isinstance(result.outcomes["flux_forecast"], Refusal)
    assert (
        result.outcomes["flux_forecast"].code == RefusalCode.UNSUPPORTED_REQUEST.value
    )
    assert isinstance(result.outcomes["classification"], Product)


def test_every_head_reports_a_truncated_curve_in_either_order():
    points = tuple(
        Point("lsst", "gri"[i % 3], 61000.0 + 1.5 * i, 120.0 + i % 7, 5.0, 27.5, True)
        for i in range(300)
    )
    forward = Packet("long", points)
    backward = Packet("long", points[::-1])
    flux = HeadRequest(
        "flux_forecast",
        {"long": {InputKind.TIMES: (61200.0,), InputKind.BANDS: (("lsst", "g"),)}},
    )
    others = [HeadRequest(h, {"long": {}}) for h in ("classification", "redshift")]
    (a,) = PACKAGE.predict([forward], [flux, *others])
    (b,) = PACKAGE.predict([backward], [flux, *others])
    for head in ("flux_forecast", "classification", "redshift"):
        details = {c.code: c.to_dict()["detail"] for c in a.outcomes[head].caveats}
        assert details[CaveatCode.TRUNCATED_LIGHT_CURVE.value] == {
            "n_observations": 300,
            "max_points": 256,
        }
        assert a.outcomes[head].caveats == b.outcomes[head].caveats
        assert a.outcomes[head].payload == b.outcomes[head].payload


def test_a_data_problem_outranks_an_unproducible_band():
    points = [
        Point("lsst", "g", 61000.0 + 3.0 * i, 100.0, 5.0, 27.5, True) for i in range(9)
    ] + [Point("lsst", "r", 61030.0, 100.0, 5.0, None, True)]
    packet = Packet("no-zp", tuple(points))
    request = HeadRequest(
        "flux_forecast",
        {"no-zp": {InputKind.TIMES: (61020.0,), InputKind.BANDS: (("jwst", "F070W"),)}},
    )
    classify = HeadRequest("classification", {"no-zp": {}})
    (result,) = PACKAGE.predict([packet], [request, classify])
    for head in ("flux_forecast", "classification"):
        assert result.outcomes[head].code == RefusalCode.MISSING_ZERO_POINT.value


def test_an_object_too_bright_for_the_model_is_refused_alone():
    huge = Packet(
        "huge",
        tuple(
            Point("lsst", "g", 61000.0 + i, 1e39, 1.0, 27.5, True) for i in range(10)
        ),
    )
    batch = [huge] + packets()[:1]
    results = PACKAGE.predict(batch, requests(batch))
    assert (
        results[0].outcomes["redshift"].code == RefusalCode.NO_USABLE_OBSERVATIONS.value
    )
    assert isinstance(results[1].outcomes["redshift"], Product)


def test_a_non_finite_model_output_refuses_only_that_object(monkeypatch):
    from seldon_modular_model import package

    real = package.run_batch

    def poisoned(objects, flux_requests):
        outputs = real(objects, flux_requests)
        outputs[0] = dataclasses.replace(outputs[0], redshift=float("nan"))
        return outputs

    monkeypatch.setattr(package, "run_batch", poisoned)
    batch = packets()[:2]
    first, second = PACKAGE.predict(batch, requests(batch))
    assert first.outcomes["redshift"].code == RefusalCode.INCOMPATIBLE_CHECKPOINT.value
    assert isinstance(first.outcomes["classification"], Product)
    assert isinstance(second.outcomes["redshift"], Product)


def test_batch_composition_does_not_change_outputs_at_all():
    # The contract allows 1e-4, but float32 batched kernels round differently
    # per CPU and per batch shape and crossed that bound on CI hardware; the
    # package must not depend on batch shape at all.
    golden = packets()
    alone = {}
    for packet in golden:
        alone.update(_by_id(PACKAGE.predict([packet], requests([packet]))))
    crowd = _neighbours(5) + golden
    together = _by_id(PACKAGE.predict(crowd, requests(crowd)))
    for packet in golden:
        a, b = alone[packet.object_id], together[packet.object_id]
        np.testing.assert_allclose(
            b["flux_forecast"].payload["flux"],
            a["flux_forecast"].payload["flux"],
            rtol=1e-9,
        )
        assert b["redshift"].payload["value"] == pytest.approx(
            a["redshift"].payload["value"], rel=1e-9
        )
