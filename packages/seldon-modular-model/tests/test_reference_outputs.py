"""The fixed light curves still produce their recorded outputs.

A dependency bump (torch, seldon_core, sncosmo's filter data) can move the
numbers without any change here; this test makes that visible. The
tolerances are the contract's: relative 1e-4 for flux, absolute 1e-4 for
probabilities and the redshift scalar.
"""

from importlib import metadata

import numpy as np
import pytest
import torch

from seldon_modular_model.package import ModularPackage
from tests.fixtures.light_curves import packets, requests
from tests.fixtures.reference_outputs import RECORDED_WITH, REFERENCE_OUTPUTS


def test_outputs_were_recorded_with_the_installed_versions():
    installed = {
        "seldon_core": metadata.version("seldon_core"),
        "sncosmo": metadata.version("sncosmo"),
        "torch": torch.__version__,
    }
    recorded = {k: RECORDED_WITH[k] for k in installed}
    assert installed == recorded, (
        f"outputs were recorded with {recorded} but {installed} is installed; "
        "a changed dependency is a new package version, not a re-recording"
    )


def test_fixed_light_curves_reproduce_their_recorded_outputs():
    objects = packets()
    for result in ModularPackage().predict(objects, requests(objects)):
        expected = REFERENCE_OUTPUTS[result.object_id]
        flux = result.outcomes["flux_forecast"].payload
        np.testing.assert_allclose(flux["flux"], expected["flux"], rtol=1e-4)
        np.testing.assert_allclose(flux["flux_err"], expected["flux_err"], rtol=1e-4)
        probabilities = result.outcomes["classification"].payload["probabilities"]
        assert set(probabilities) == set(expected["class_probabilities"])
        for name, p in expected["class_probabilities"].items():
            assert probabilities[name] == pytest.approx(p, abs=1e-4)
        redshift = result.outcomes["redshift"].payload
        assert redshift["value"] == pytest.approx(expected["redshift"], abs=1e-4)
        assert redshift["uncertainty"] == pytest.approx(
            expected["redshift_uncertainty"], abs=1e-4
        )
