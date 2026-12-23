"""Turning one packet into a light curve the model can take, or a refusal."""

import numpy as np
import pytest
from seldon_model_contract import (
    CaveatCode,
    InputKind,
    Packet,
    Point,
    Refusal,
    RefusalCode,
)

from seldon_modular_model.prepare import caveats, prepare_flux_request, prepare_packet


def _points(survey: str, band: str, n: int, t0: float = 61000.0, zp=27.5):
    return [
        Point(survey, band, t0 + 3.0 * i, 100.0 + i, 5.0, zp, True) for i in range(n)
    ]


def _packet(points, object_id: str = "obj") -> Packet:
    return Packet(object_id, tuple(points))


def _codes(found) -> list[str]:
    return [c.code for c in found]


def test_unaccepted_points_are_left_out_and_named():
    packet = _packet(
        _points("lsst", "g", 6) + _points("lsst", "r", 6) + _points("atlas", "o", 3)
    )
    obj = prepare_packet(packet)
    assert not isinstance(obj, Refusal)
    assert len(obj.times) == 12
    (excluded,) = [
        c
        for c in caveats(obj, "classification")
        if c.code == CaveatCode.EXCLUDED_POINTS.value
    ]
    assert excluded.to_dict()["detail"]["pairs"] == [["atlas", "o"]]
    assert excluded.to_dict()["detail"]["n_points"] == 3


def test_a_packet_with_no_accepted_point_is_refused_as_unknown_band():
    refusal = prepare_packet(_packet(_points("atlas", "o", 9)))
    assert isinstance(refusal, Refusal)
    assert refusal.code == RefusalCode.UNKNOWN_BAND.value
    assert refusal.to_dict()["detail"]["pairs"] == [["atlas", "o"]]


def test_a_missing_zero_point_on_an_excluded_point_is_not_a_refusal():
    points = _points("lsst", "g", 10) + _points("atlas", "o", 2, zp=None)
    assert not isinstance(prepare_packet(_packet(points)), Refusal)


def test_a_missing_zero_point_on_a_kept_point_is_refused():
    points = _points("lsst", "g", 10)
    points[4] = Point("lsst", "g", points[4].time, 1.0, 1.0, None, True)
    refusal = prepare_packet(_packet(points))
    assert isinstance(refusal, Refusal)
    assert refusal.code == RefusalCode.MISSING_ZERO_POINT.value


def test_a_packet_whose_kept_points_are_all_unusable_is_refused():
    points = [
        Point("lsst", "g", 61000.0 + i, float("nan"), 1.0, 27.5, True) for i in range(9)
    ]
    refusal = prepare_packet(_packet(points))
    assert isinstance(refusal, Refusal)
    assert refusal.code == RefusalCode.NO_USABLE_OBSERVATIONS.value


def test_flux_is_rescaled_to_the_training_zero_point():
    obj = prepare_packet(_packet(_points("lsst", "g", 9, zp=30.0)))
    assert obj.flux[0] == pytest.approx(100.0 * 10 ** (0.4 * (27.5 - 30.0)))
    assert obj.flux_err[0] == pytest.approx(5.0 * 10 ** (0.4 * (27.5 - 30.0)))


@pytest.mark.parametrize("n, sparse", [(7, True), (8, False)])
def test_fewer_than_eight_usable_points_is_sparse(n, sparse):
    obj = prepare_packet(_packet(_points("lsst", "g", n)))
    found = [
        c
        for c in caveats(obj, "classification")
        if c.code == CaveatCode.SPARSE_LIGHT_CURVE.value
    ]
    assert bool(found) is sparse
    if sparse:
        assert found[0].to_dict()["detail"] == {
            "n_observations": 7,
            "n_detections": 7,
            "min_points": 8,
        }


def test_a_ztf_only_packet_is_served_with_untrained_band():
    obj = prepare_packet(_packet(_points("ztf", "g", 10) + _points("ztf", "r", 10)))
    assert not isinstance(obj, Refusal)
    (untrained,) = [
        c for c in caveats(obj, "redshift") if c.code == CaveatCode.UNTRAINED_BAND.value
    ]
    assert untrained.to_dict()["detail"]["bands"] == [["ztf", "g"], ["ztf", "r"]]


def test_a_trained_only_packet_has_no_untrained_band():
    obj = prepare_packet(
        _packet(_points("lsst", "g", 10) + _points("roman", "F062", 10))
    )
    assert CaveatCode.UNTRAINED_BAND.value not in _codes(caveats(obj, "classification"))


def test_a_long_curve_keeps_the_same_256_points_in_any_arrival_order():
    points = _points("lsst", "g", 200) + _points("lsst", "r", 200, t0=61000.5)
    first = prepare_packet(_packet(points))
    shuffled = list(points)
    np.random.default_rng(0).shuffle(shuffled)
    second = prepare_packet(_packet(shuffled))
    assert len(first.times) == 256
    np.testing.assert_array_equal(first.times, second.times)
    np.testing.assert_array_equal(first.flux, second.flux)
    assert first.bands == second.bands


def test_times_keep_their_precision_after_anchoring():
    points = [
        Point("lsst", "g", 61000.12, 1.0, 1.0, 27.5, True),
        Point("lsst", "g", 61000.13, 1.0, 1.0, 27.5, True),
    ] + _points("lsst", "r", 8, t0=61001.0)
    obj = prepare_packet(_packet(points))
    assert obj.times[0] == 0.0
    assert obj.times[1] == pytest.approx(0.01, abs=1e-9)


def test_requested_flux_points_run_time_major_relative_to_the_first_point():
    obj = prepare_packet(_packet(_points("lsst", "g", 10)))
    request = prepare_flux_request(
        obj,
        {
            InputKind.TIMES: (61000.0, 61001.0),
            InputKind.BANDS: (("lsst", "g"), ("roman", "F062")),
        },
    )
    assert request.refusal is None
    assert list(request.times) == [0.0, 0.0, 1.0, 1.0]
    assert request.pairs == [("lsst", "g"), ("roman", "F062")] * 2
    assert request.bands == ["lsstg", "f062"] * 2


@pytest.mark.parametrize("pair", [("atlas", "o"), ("jwst", "F070W")])
def test_a_requested_band_the_package_cannot_produce_is_an_unsupported_request(pair):
    obj = prepare_packet(_packet(_points("lsst", "g", 10)))
    request = prepare_flux_request(
        obj, {InputKind.TIMES: (61000.0,), InputKind.BANDS: (pair,)}
    )
    assert request.refusal.code == RefusalCode.UNSUPPORTED_REQUEST.value
    assert request.refusal.to_dict()["detail"]["pairs"] == [list(pair)]


def test_a_request_mixing_producible_and_unproducible_bands_names_only_the_latter():
    obj = prepare_packet(_packet(_points("lsst", "g", 10)))
    request = prepare_flux_request(
        obj,
        {
            InputKind.TIMES: (61000.0,),
            InputKind.BANDS: (("lsst", "g"), ("jwst", "F070W")),
        },
    )
    assert request.refusal.code == RefusalCode.UNSUPPORTED_REQUEST.value
    assert request.refusal.to_dict()["detail"]["pairs"] == [["jwst", "F070W"]]


def test_an_empty_time_list_is_a_valid_request():
    obj = prepare_packet(_packet(_points("lsst", "g", 10)))
    request = prepare_flux_request(
        obj, {InputKind.TIMES: (), InputKind.BANDS: (("lsst", "g"),)}
    )
    assert request.refusal is None
    assert len(request.times) == 0


def test_flux_caveats_count_requested_untrained_bands_and_long_spans():
    obj = prepare_packet(_packet(_points("lsst", "g", 10)))
    request = prepare_flux_request(
        obj, {InputKind.TIMES: (61000.0, 62200.0), InputKind.BANDS: (("ztf", "g"),)}
    )
    found = {
        c.code: c.to_dict()["detail"] for c in caveats(obj, "flux_forecast", request)
    }
    assert found[CaveatCode.UNTRAINED_BAND.value] == {"bands": [["ztf", "g"]]}
    assert found[CaveatCode.EVAL_SPAN_BEYOND_TRAINING.value] == {
        "eval_span_days": 1200.0
    }
    assert CaveatCode.UNTRAINED_BAND.value not in _codes(caveats(obj, "classification"))


def test_every_code_is_in_the_contract_vocabulary():
    obj = prepare_packet(_packet(_points("ztf", "g", 5) + _points("atlas", "o", 1)))
    request = prepare_flux_request(
        obj, {InputKind.TIMES: (63000.0,), InputKind.BANDS: (("des", "g"),)}
    )
    for caveat in caveats(obj, "flux_forecast", request):
        assert caveat.is_known


def test_points_too_large_for_the_model_are_unusable():
    points = [Point("lsst", "g", 61000.0 + i, 1e39, 1.0, 27.5, True) for i in range(9)]
    refusal = prepare_packet(_packet(points))
    assert isinstance(refusal, Refusal)
    assert refusal.code == RefusalCode.NO_USABLE_OBSERVATIONS.value


def test_sparse_counts_detections_not_all_points():
    points = _points("lsst", "g", 2) + [
        Point("lsst", "r", 61010.0 + i, 0.0, 5.0, 27.5, False) for i in range(10)
    ]
    obj = prepare_packet(_packet(points))
    found = [
        c
        for c in caveats(obj, "classification")
        if c.code == CaveatCode.SPARSE_LIGHT_CURVE.value
    ]
    assert found[0].to_dict()["detail"] == {
        "n_observations": 12,
        "n_detections": 2,
        "min_points": 8,
    }


def _with_detections(n: int, detections: int) -> list[Point]:
    """Return ``n`` lsst g points of which the first ``detections`` are detected."""
    return [
        Point("lsst", "g", 61000.0 + 3.0 * i, 100.0, 5.0, 27.5, i < detections)
        for i in range(n)
    ]


def _sparse(obj) -> dict | None:
    found = [
        c.to_dict()["detail"]
        for c in caveats(obj, "redshift")
        if c.code == CaveatCode.SPARSE_LIGHT_CURVE.value
    ]
    return found[0] if found else None


def test_a_curve_of_mostly_non_detections_is_sparse_and_says_why():
    obj = prepare_packet(_packet(_with_detections(30, 5)))
    assert _sparse(obj) == {"n_observations": 30, "n_detections": 5, "min_points": 8}


@pytest.mark.parametrize("n, detections, sparse", [(6, 6, True), (20, 10, False)])
def test_sparse_needs_eight_detections(n, detections, sparse):
    obj = prepare_packet(_packet(_with_detections(n, detections)))
    assert (_sparse(obj) is not None) is sparse


def _truncated(obj, head: str = "classification") -> dict | None:
    found = [
        c.to_dict()["detail"]
        for c in caveats(obj, head)
        if c.code == CaveatCode.TRUNCATED_LIGHT_CURVE.value
    ]
    return found[0] if found else None


@pytest.mark.parametrize("n, truncated", [(256, False), (257, True)])
def test_only_a_curve_past_256_points_is_truncated(n, truncated):
    obj = prepare_packet(_packet(_points("lsst", "g", n)))
    assert (_truncated(obj) is not None) is truncated


def test_a_truncated_curve_reports_its_full_count_in_either_order():
    points = _points("lsst", "g", 150) + _points("lsst", "r", 150, t0=61000.5)
    forward = prepare_packet(_packet(points))
    backward = prepare_packet(_packet(points[::-1]))
    for obj in (forward, backward):
        for head in ("flux_forecast", "classification", "redshift"):
            assert _truncated(obj, head) == {"n_observations": 300, "max_points": 256}
    np.testing.assert_array_equal(forward.times, backward.times)


def test_truncation_counts_only_well_formed_points():
    bad = [
        Point("lsst", "g", 62000.0 + i, float("nan"), 5.0, 27.5, True) for i in range(3)
    ]
    obj = prepare_packet(_packet(_points("lsst", "g", 300) + bad))
    assert _truncated(obj) == {"n_observations": 300, "max_points": 256}


def test_sparse_counts_only_well_formed_points_and_usable_detections():
    bad = [
        Point("lsst", "g", 62000.0 + i, float("inf"), 5.0, 27.5, True) for i in range(4)
    ]
    obj = prepare_packet(_packet(_with_detections(20, 5) + bad))
    assert _sparse(obj) == {"n_observations": 20, "n_detections": 5, "min_points": 8}
