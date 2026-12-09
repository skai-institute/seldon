"""The checkpoint's vocabulary, stated without loading the model.

The service names a filter by ``(survey, band)`` in the survey's own spelling;
the checkpoint names it by an sncosmo bandpass name. This module holds the one
table between them, the bands the checkpoint saw no training data for, its
class names, and the training limits the package checks inputs against. It
imports neither torch nor the model library, so ``describe()`` stays cheap.
"""

Pair = tuple[str, str]

LSST = "lsst"
ZTF = "ztf"
PS1 = "ps1"
DES = "des"
ROMAN = "roman"

# The contract spells LSST bands as single lower-case letters and Roman WFI
# filters in upper case (``F062``); PS1 and DES are named here by the same
# lower-case convention, since the contract does not name them.
LSST_BANDS = ("u", "g", "r", "i", "z", "y")
_ZTF_BANDS = ("g", "r", "i")
_PS1_BANDS = ("g", "r", "i", "z", "y")
_DES_BANDS = ("u", "g", "r", "i", "z", "y")
_ROMAN_BANDS = ("F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213")

CHECKPOINT_BAND: dict[Pair, str] = {
    **{(LSST, b): f"lsst{b}" for b in LSST_BANDS},
    **{(ZTF, b): f"ztf{b}" for b in _ZTF_BANDS},
    **{(PS1, b): f"ps1::{b}" for b in _PS1_BANDS},
    **{(DES, b): f"des{b}" for b in _DES_BANDS},
    **{(ROMAN, b): b.lower() for b in _ROMAN_BANDS},
}
"""Every accepted pair and the checkpoint's bandpass name for it."""

ACCEPTED: frozenset[Pair] = frozenset(CHECKPOINT_BAND)

# The checkpoint's band weights are infinite for these bands, or absent, which
# means no training light curve had a point in them.
UNTRAINED_CHECKPOINT_BANDS: frozenset[str] = frozenset(
    [f"des{b}" for b in _DES_BANDS]
    + ["f146", "f213"]
    + [f"ps1::{b}" for b in _PS1_BANDS]
    + [f"ztf{b}" for b in _ZTF_BANDS]
)

UNTRAINED: frozenset[Pair] = frozenset(
    pair for pair, name in CHECKPOINT_BAND.items() if name in UNTRAINED_CHECKPOINT_BANDS
)

CLASS_NAMES: tuple[str, ...] = (
    "CART",
    "ILOT",
    "KN",
    "PISN",
    "SLSN",
    "SNII",
    "SNIIb",
    "SNIIn",
    "SNIa",
    "SNIax",
    "SNIb/c",
    "TDE",
)
"""The checkpoint's classes, in the order of its class indices 0 to 11."""

TRAINING_ZERO_POINT = 27.5
"""AB zero point of the training fluxes (ELAsTiCC FLUXCAL), and of every
flux this package returns."""

MIN_POINTS = 8
"""Fewest detections a training light curve had."""

MAX_POINTS = 256
"""Most points the model was ever conditioned on during training."""

TRAINED_SPAN_DAYS = 1104.0
"""Longest time span of an ELAsTiCC training light curve, first to last point."""

REDSHIFT_FLOOR = 0.05
"""Width of the training redshift likelihood, as a fraction of ``1 + z``."""
