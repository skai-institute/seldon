# seldon-modular-model

A SELDON model contract 1.1 package that serves the ModularSELDON checkpoint
published for `seldon_core` v1.3.0. The SELDON service loads it by its
entry-point name, `seldon-modular`, and runs three heads:

- `flux_forecast`: flux and uncertainty at requested times and bands;
- `classification`: probabilities over 12 transient classes;
- `redshift`: a redshift estimate and its uncertainty.

See `HANDOFF.md` for the accepted bands, refusals and caveats, the worker
build settings, and the measured memory.

## Install

The package needs CPU torch, lightning and `seldon_core`, which it does not
declare so that the SELDON worker image keeps its own builds:

```console
$ pip install "torch==2.9.0" --index-url https://download.pytorch.org/whl/cpu
$ pip install "lightning==2.5.2"
$ pip install "seldon_core @ git+https://github.com/skai-institute/seldon@v1.3.0"
$ pip install "seldon-model-contract @ git+https://github.com/scimma/seldon-service@5da0d419def5f98d7b8b657ae2c85e578337d1e0#subdirectory=packages/seldon-model-contract"
$ pip install .
```

## Test

From this directory, with torch compilation disabled as in the worker image:

```console
$ TORCH_COMPILE_DISABLE=1 python -m pytest tests
$ TORCH_COMPILE_DISABLE=1 python -m seldon_model_contract.conformance seldon-modular --max-batch 32
```

## Licenses

- Code: BSD-3-Clause, as the rest of this repository.
- Checkpoint (`src/seldon_modular_model/checkpoints/`): MIT, from Hugging Face
  `jackobrien/seldon`; see its `SOURCE.md`.
- Filter curves (`src/seldon_modular_model/sncosmo_data/`): published
  instrument curves redistributed from sncosmo's data mirror; see its
  `SOURCE.md`.
