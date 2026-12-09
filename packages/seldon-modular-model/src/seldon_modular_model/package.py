"""The ``seldon-modular`` model package: the v1.3.0 ModularSELDON checkpoint.

``describe()`` states the package from constants and never loads the model.
``predict()`` prepares each packet on its own, runs every servable object in
one batched pass, and turns that pass into the three products. A problem with
one object becomes that object's refusal; the latent never leaves the package.
"""

from collections.abc import Sequence
from importlib import metadata

from seldon_model_contract import (
    CONTRACT_VERSION,
    Declaration,
    HeadDeclaration,
    HeadRequest,
    InputKind,
    ObjectResult,
    OutputKind,
    Packet,
    TimeGrid,
)

from seldon_modular_model.bands import (
    ACCEPTED,
    LSST,
    MAX_POINTS,
    MIN_POINTS,
    TRAINED_SPAN_DAYS,
    TRAINING_ZERO_POINT,
)

DISTRIBUTION = "seldon-modular-model"
FLUX_FORECAST = "flux_forecast"
CLASSIFICATION = "classification"
REDSHIFT = "redshift"
DEFAULT_GRID = TimeGrid(start_days=0.0, days_past_last=60.0, step_days=1.0)

_CONDITIONING = (
    f"Conditions on at most {MAX_POINTS} points, the most it was trained on; a "
    f"longer light curve is cut to {MAX_POINTS} evenly spaced points in time "
    f"order. Fewer than {MIN_POINTS} usable points draws a sparse_light_curve "
    "caveat."
)
_FLUX_DESCRIPTION = (
    "Flux and its uncertainty at the requested times and bands, from the "
    f"model's spectral decoder, at AB zero point {TRAINING_ZERO_POINT}. Input "
    "fluxes are rescaled from each point's own zero point. Requested times "
    f"more than {TRAINED_SPAN_DAYS:g} days after the first point draw an "
    "eval_span_beyond_training caveat. " + _CONDITIONING
)
_CLASS_DESCRIPTION = (
    "Probability of each of the checkpoint's 12 transient classes (CART, ILOT, "
    "KN, PISN, SLSN, SNII, SNIIb, SNIIn, SNIa, SNIax, SNIb/c, TDE), from its "
    "energy-based classifier. " + _CONDITIONING
)
_REDSHIFT_DESCRIPTION = (
    "Redshift from the model's redshift decoder. The uncertainty combines, in "
    "quadrature, the model's approximate latent posterior carried through the "
    "redshift decoder to first order, and the training likelihood floor "
    "0.05(1+z). The posterior width is weakly calibrated (it was trained with "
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
            contract_version=CONTRACT_VERSION,
            accepted=ACCEPTED,
            heads=(
                HeadDeclaration(
                    FLUX_FORECAST,
                    OutputKind.FLUX_SERIES,
                    {
                        InputKind.TIMES: DEFAULT_GRID,
                        InputKind.BANDS: tuple((LSST, b) for b in "ugrizy"),
                    },
                    _FLUX_DESCRIPTION,
                ),
                HeadDeclaration(
                    CLASSIFICATION,
                    OutputKind.CLASS_PROBABILITIES,
                    description=_CLASS_DESCRIPTION,
                ),
                HeadDeclaration(
                    REDSHIFT, OutputKind.SCALAR, description=_REDSHIFT_DESCRIPTION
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
        raise NotImplementedError
