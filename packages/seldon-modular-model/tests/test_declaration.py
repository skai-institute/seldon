"""The package's declaration, read through its installed entry point."""

import importlib
import json
import subprocess
import sys
from importlib import metadata

from seldon_model_contract import Declaration, OutputKind

ENTRY_POINT = "seldon-modular"


def _package():
    """Load the package the way the service does: by entry-point name."""
    (entry,) = metadata.entry_points(group="seldon.model_packages", name=ENTRY_POINT)
    loaded = entry.load()
    return loaded() if isinstance(loaded, type) else loaded


def test_declaration_names_the_package_and_its_three_heads():
    declaration = _package().describe()
    assert declaration.package_name == "seldon-modular-model"
    assert declaration.package_version == metadata.version("seldon-modular-model")
    assert declaration.contract_version == "1.1"
    kinds = {head.name: head.output_kind for head in declaration.heads}
    assert kinds == {
        "flux_forecast": OutputKind.FLUX_SERIES,
        "classification": OutputKind.CLASS_PROBABILITIES,
        "redshift": OutputKind.SCALAR,
    }


def test_accepted_pairs_use_each_surveys_own_spelling():
    accepted = _package().describe().accepted
    assert len(accepted) == 28
    for pair in [("lsst", "g"), ("ztf", "i"), ("ps1", "g"), ("des", "u")]:
        assert pair in accepted
    assert ("roman", "F062") in accepted
    assert ("roman", "f062") not in accepted
    assert ("lsst", "Y") not in accepted
    assert not any(survey == "" for survey, _ in accepted)


def test_flux_head_defaults_to_lsst_bands_over_sixty_days():
    head = _package().describe().head("flux_forecast")
    grid = head.inputs["times"]
    assert (grid.start_days, grid.days_past_last, grid.step_days) == (0.0, 60.0, 1.0)
    assert tuple(head.inputs["bands"]) == tuple(("lsst", b) for b in "ugrizy")


def test_contract_version_does_not_follow_the_installed_library(monkeypatch):
    import seldon_model_contract

    from seldon_modular_model import package

    monkeypatch.setattr(seldon_model_contract, "CONTRACT_VERSION", "9.9")
    try:
        reloaded = importlib.reload(package)
        assert reloaded.ModularPackage().describe().contract_version == "1.1"
    finally:
        monkeypatch.undo()
        importlib.reload(package)


def test_every_head_declares_the_training_range():
    declaration = _package().describe()
    for head in declaration.heads:
        bounds = head.validated_range
        assert (bounds.min_points, bounds.max_points) == (8, 256)
    assert (
        declaration.head("flux_forecast").validated_range.max_eval_span_days == 1104.0
    )
    for name in ("classification", "redshift"):
        assert declaration.head(name).validated_range.max_eval_span_days is None


def test_flux_head_can_produce_every_accepted_pair():
    declaration = _package().describe()
    head = declaration.head("flux_forecast")
    assert head.producible == declaration.accepted
    assert set(head.inputs["bands"]) <= head.producible
    for name in ("classification", "redshift"):
        assert declaration.head(name).producible is None


def test_only_the_redshift_uncertainty_is_marked_uncalibrated():
    declaration = _package().describe()
    assert declaration.head("redshift").uncertainty_calibrated is False
    for name in ("flux_forecast", "classification"):
        assert declaration.head(name).uncertainty_calibrated is None


def test_describe_does_not_import_torch_or_the_model_library():
    code = (
        "import sys; from importlib import metadata;"
        f"(e,) = metadata.entry_points(group='seldon.model_packages', name={ENTRY_POINT!r});"
        "p = e.load(); p = p() if isinstance(p, type) else p; p.describe();"
        "print(sorted(m for m in ('torch', 'TAE', 'seldon_core') if m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"


def test_declaration_survives_a_json_round_trip():
    declaration = _package().describe()
    again = Declaration.from_dict(json.loads(json.dumps(declaration.to_dict())))
    assert again == declaration
