# Hand-off: seldon-modular-model 1.1.0

This note is everything the seldon-service team needs to take this release
through section 6 of `docs/guides/plugging-in-a-model.md`. It was written by
a team working outside the service, from the guide and the contract alone.

## What changed since 1.0.0

1.1.0 adopts contract 1.1 and needs seldon-service 0.4.0 or later, the first
release that runs 1.1 packages. For an older service, keep
`seldon-modular-model-v1.0.0`. The model, checkpoint, filter curves, and
numbers are unchanged; what a consumer sees changes as follows:

- A flux request for a band the package cannot produce is now refused with
  `unsupported_request`, not `incompatible_checkpoint`.
- A light curve cut to 256 points now carries `truncated_light_curve`.
- In `sparse_light_curve`, `n_observations` is now the contract's point count
  (detections and non-detections). It was the detection count in 1.0.0; that
  count moved to the new `n_detections` key, and it is still what triggers
  the caveat.
- The declaration states each head's validated range, the flux head's
  producible pairs, and that the redshift uncertainty is not calibrated.

## The release

| | |
|---|---|
| Tag | `seldon-modular-model-v1.1.0` in `skai-institute/seldon` |
| Source | `packages/seldon-modular-model/` at that tag; copy it to `packages/seldon-modular-model/` in seldon-service |
| Package name (`describe()`, `model_heads`) | `seldon-modular-model` |
| Package version | `1.1.0` |
| Entry-point name (`SELDON_WORKER_PACKAGE`, conformance kit) | `seldon-modular` |
| Contract version | `1.1` (requires `seldon-model-contract>=1.1,<2`) |
| Minimum seldon-service | `0.4.0` |
| Wheel | builds with `pip wheel --no-deps` from the package directory; with `SOURCE_DATE_EPOCH=315532800` the wheel's sha256 is reproducible |

## What it serves

The ModularSELDON checkpoint published for `seldon_core` v1.3.0 (Hugging Face
`jackobrien/seldon`, revision `7740deeef1750e2a54484cfa3caf2b6df9ed580c`,
MIT), shipped inside the package. The package refuses to load a checkpoint
whose sha256 differs from the shipped one.

| Head | Output kind | Default inputs |
|---|---|---|
| `flux_forecast` | `flux_series`, at AB zero point 27.5 | times from the first point to 60 days past the last, 1-day steps; bands LSST `u g r i z y` |
| `classification` | `class_probabilities` over 12 classes: CART, ILOT, KN, PISN, SLSN, SNII, SNIIb, SNIIn, SNIa, SNIax, SNIb/c, TDE | none |
| `redshift` | `scalar` (`value`, `uncertainty`) | none |

The flux payload is flattened time-major, in the same order as
`seldon-reference-model` 2.0.1: every requested band at the first time, then
at the next.

### Accepted pairs (28), spelled exactly

- `lsst`: `u g r i z y`
- `ztf`: `g r i`
- `ps1`: `g r i z y`
- `des`: `u g r i z y`
- `roman`: `F062 F087 F106 F129 F146 F158 F184 F213` (upper case; `f062`
  is not accepted and is excluded with an `excluded_points` caveat)

Every pair is in the contract 1.1 survey and band registry.

### Declared ranges

Each head declares a validated range of 8 to 256 points, the training
minimum and maximum. `flux_forecast` also declares a maximum evaluation span
of 1104 days, the longest ELAsTiCC training light curve, and declares all 28
accepted pairs as producible, untrained ones included. `redshift` declares
its uncertainty as not calibrated.

### Refusals and caveats

- `unknown_band`: no point is in an accepted pair.
- `missing_zero_point`: a point in an accepted pair has no zero point.
  Points in unaccepted pairs are set aside first and never cause it.
- `no_usable_observations`: every accepted point has a value that is
  non-finite or too large for the model's float32 arithmetic.
- `unsupported_request`: a flux request names a pair the package cannot
  produce, registered or not (only `flux_forecast` is refused; the other heads
  still answer). A problem with the object's own data takes precedence.
- `incompatible_checkpoint`: the model produced a non-finite value for one
  head of one object (only that object's head is refused), or a request named
  a head the package does not have.
- `untrained_band`: DES, PS1, ZTF, and Roman `F146` and `F213` had no
  training data. A ZTF-only object is served, with this caveat on every head.
  `flux_forecast` also counts requested bands.
- `sparse_light_curve`: fewer than 8 usable detections (the training
  minimum; non-detections do not count toward it). Detail: `n_observations`
  (usable points), `n_detections`, `min_points`.
- `truncated_light_curve`: more than 256 usable points, the most the model
  was conditioned on in training. The product is computed from 256 points
  evenly spaced in time order, whatever order the points arrived in. Detail:
  `n_observations` (usable points before the cut), `max_points`.
- `eval_span_beyond_training`: a requested flux time is more than 1104 days
  after the first kept point, the longest ELAsTiCC training light curve.
- `excluded_points`: points from unaccepted pairs were left out.

Usable points are the well-formed points in accepted pairs: finite, and
within the model's float32 range. Counts in caveat details cover only those.

### Zero points matter

The model is not flux-scale invariant: brightness carries distance, so
multiplying every input flux by 10 moves the predicted redshift from 0.70
to 0.25 on a test curve. Inputs are rescaled from each point's own
`zero_point` to 27.5, the ELAsTiCC FLUXCAL convention the model was trained
on. Wrong zero points in packets give wrong products.

## Building the worker image

Build with these settings. The defaults in `app/Dockerfile` are for the
reference package and will not work:

| Setting | Value | Why |
|---|---|---|
| `MODEL_PACKAGE` | `seldon-modular-model` | the directory under `packages/` |
| `SELDON_CORE_REF` | `v1.3.0` | the package requires `seldon_core==1.3.0`; with the default `v1.2.0` the wheel install fails resolving it |
| `TORCH_VERSION` | `2.9.0+cpu` | tested version; torch is not declared by the package |
| `LIGHTNING_VERSION` | `2.5.2` | tested version; lightning is not declared by the package |
| `TORCH_COMPILE_DISABLE` | `1` (already set in the image) | the package refuses to load with torch compilation on |
| `SELDON_TORCH_THREADS` | the container's CPU limit | honoured before the first model load |

`seldon_core` v1.3.0 is published from the public `skai-institute/seldon`
repository at tag `v1.3.0`. The image currently installs it from the private
TFM repository at the same tag name. The two trees hold the same library code
(the public repository is a filtered mirror kept in step by its sync tool),
but this assumes their `v1.3.0` tags agree.

Install `seldon_core` from git before this package, as the image does. PyPI
hosts an unrelated `seldon-core` 1.3.0 (SeldonIO's serving client) that pip
would otherwise pick for the `seldon_core==1.3.0` requirement.

The package also pins `sncosmo==2.13.2`. The model builds its band
embeddings from sncosmo filter curves; the package ships those curves and
points sncosmo at them, so model load makes no network call. Load the model
before anything else in the process uses sncosmo data; otherwise the package
refuses to load rather than read other curves.

## Memory and threads

Measured with `SELDON_TORCH_THREADS=1`, 400-day light curves of 256 points,
all three heads, and the default flux grid (2,766 points per object):

| Batch size | Peak RSS | predict() time |
|---|---|---|
| model loaded, no batch | 0.77 GiB | |
| 1 | 1.9 GiB | 0.5 s |
| 8 | 1.9 GiB | 3.8 s |
| 32 | 1.9 GiB | 15.1 s |

The package runs each object on its own in float64, so peak memory does not
grow with `SELDON_WORKER_BATCH_SIZE`, and time grows linearly with it (about
0.47 s per object at one thread). Batched float32 inference was faster but
broke the contract's 1e-4 batch-independence tolerance on some CPUs (see the
friction log). Multiply memory by `SELDON_FORECASTER_REPLICAS`.

## Verification for this tag

- The contract conformance kit (`seldon-service` commit
  `5da0d419def5f98d7b8b657ae2c85e578337d1e0`, contract 1.1) passes all ten
  checks with `--max-batch 32`, including `registry`, `producible`, and
  `ranges`.
- The package's own tests, including golden outputs for three fixed light
  curves at the contract's tolerances, pass against the installed wheel.
- Both run in `.github/workflows/seldon-modular-model.yaml` on every pull
  request and push to `main`.
- The package's tests ship in `tests/`; run them from the package directory
  with `TORCH_COMPILE_DISABLE=1 python -m pytest tests`.

## Known limits

- The redshift uncertainty is the training floor 0.05(1+z) plus the model's
  latent posterior carried through the redshift decoder. The posterior is
  narrow, so the floor dominates; the declaration marks it as not
  calibrated.
- Redshift is `softplus(...) - ln 2` in the model, so it can come out
  slightly negative. That was seen only for fluxes far above the training
  range (around 1e30 at zero point 27.5); the package does not caveat it.
- Whether the shipped filter curves are byte-identical to those used in
  training cannot be checked: the checkpoint stores none and the training
  sncosmo version is not recorded.
- The filter curves carry no explicit license; they are published instrument
  curves that sncosmo redistributes. See `sncosmo_data/SOURCE.md`.
