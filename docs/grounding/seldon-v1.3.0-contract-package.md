# Grounding: plugging seldon_core v1.3.0 into seldon-service as a contract package

Gathered 2026-12-09 for a ce-brainstorm run. Extraction only; quotes and pointers.

## The prescription (scimma/seldon-service, main)

- Guide: `docs/guides/plugging-in-a-model.md`. Path: build package with
  `describe`/`predict` -> run conformance kit in CI -> hand over tagged,
  pip-installable release -> service team builds worker image, registers,
  replays, compares, enables heads.
- Contract: `packages/seldon-model-contract/SPEC.md` (contract 1.0). Survey and
  band are one identity (s3); output kinds `flux_series`,
  `class_probabilities`, `scalar`, `named_values` (s6); batch independence
  and determinism within 1e-4 (s7); refusal codes `missing_zero_point`,
  `unknown_band`, `no_usable_observations`, `incompatible_checkpoint` (s8);
  caveats `sparse_light_curve`, `untrained_band`, `eval_span_beyond_training`,
  `excluded_points` (s9); unknown codes fail conformance (s11).
- Hand-off (guide s5): wheel builds with `pip wheel --no-deps`; model files
  in package or stated way to get them; heavy deps named in hand-off note;
  passing conformance + own tests for the tag; version immutable (wheel
  sha256 recorded at first registration).
- Conformance install in guide s4:
  `pip install /path/to/seldon-service/packages/seldon-model-contract` --
  `seldon-model-contract` is not on PyPI (`pip index versions` finds none).
- Memory/threads (guide s7): measure peak at full batch with 400-day light
  curves; honour `SELDON_TORCH_THREADS`.

## Today's deployment

- `packages/seldon-reference-model/pyproject.toml`: name
  `seldon-reference-model`, version `2.0.1`, entry point
  `seldon-reference = "seldon_reference_model.package:ReferencePackage"`,
  serves checkpoint `seldon-2.0-roman-elasticc` shipped as package data.
- `app/Dockerfile` worker-deps: `TORCH_VERSION=2.9.0+cpu`,
  `LIGHTNING_VERSION=2.5.2`, `SELDON_CORE_REF=v1.2.0`, installs
  `seldon_core` from the private TFM repository at `${SELDON_CORE_REF}`
  (via BuildKit gh_token secret); Python 3.13.
- Reference loader (`src/seldon_reference_model/ml/loader.py`) imports
  `seldon_core.datasets.dataset_factory`, `seldon_core.experiments.factory`,
  `seldon_core.models.factory`; comments pin behaviour "at seldon_core v1.2.0".
- scimma/seldon-service and skai-institute/seldon are both public.

## This repository (skai-institute/seldon)

- `pyproject.toml`: distribution `seldon_core` 1.3.0, hatchling, ships
  `TAE` and `seldon_core` alias; torch/lightning/CUDA deliberately not
  declared (conda precondition); requires-python >=3.12.
- `RELEASING.md`: tags `vX.Y.Z` must match `seldon_core` version; "Only the
  SkAI lead creates tags"; each public tag matches a private TFM tag.
- `tools/tfm_sync/sync.py:37` `PUBLIC_OWNED` = README.md, LICENSE,
  SELDONI.pdf, SELDON.png, RELEASING.md, tools/tfm_sync/,
  tests/test_tfm_sync.py. README: "On every other path, TFM wins"; files
  "neither public-owned nor in TFM" are deleted by the sync merge.
- `.github/workflows/pytest.yaml` is TFM-owned (not in PUBLIC_OWNED).
- v1.2.0..v1.3.0: 34 files, +5557/-1049 in TAE models (ModelNN, seldon.py,
  encoders, parametric/spectral decoders, energy/sampler, `vae_label.py`
  removed). TFM `upstream/main` == `v1.3.0` as of 2026-12-09.

## The v1.3.0 checkpoint

- Source: Hugging Face `jackobrien/seldon`, revision
  `7740deeef1750e2a54484cfa3caf2b6df9ed580c` (2026-12-08), license MIT.
  Announced by Jack O'Brien in Slack as v1.3.0-compatible, "trained on
  elasticc and hourglass".
- Files: `ModularSELDON_l6_b256_e256_o256_d256_elasticc_version_5_seldon_v1.3.0/`
  `checkpoints/best.ckpt` (15,025,567 bytes) and `hparams.yaml` (11,408 bytes).
- hparams: model `ModularSELDONModel`; experiment `ModularSELDONExperiment`;
  decoder `ModularSpectrumDecoder` (time, wavelength, redshift, amplitude,
  offset components); classifier `EnergyBasedModel` with
  `MarginalizedCategoricalLangevinSampler`, `num_classes: 12`; class_map
  CART, ILOT, KN, PISN, SLSN, SNII, SNIIb, SNIIn, SNIa, SNIax, SNIb/c, TDE
  (Unknown: -1).
- Bands (sncosmo, legacy names): generic u g r i z y; lsstu..lssty; ztfg
  ztfr ztfi; ps1::g..y; desu..desy; Roman f062 f087 f106 f129 f146 f158
  f184 f213. `band_weights` is `.inf` for indices 0-5, 10 (lsstz), 13 (ztfr).
- Training data paths: ELAsTiCC complete.parquet, roman.parquet,
  sassafrass_phot_seldon.parquet.
