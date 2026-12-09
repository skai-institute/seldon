# Regenerating the seldon-modular-model reference outputs

`packages/seldon-modular-model/tests/test_reference_outputs.py` checks three
fixed light curves against the outputs recorded in
`tests/fixtures/reference_outputs.py`. That file also records the
`seldon_core`, `sncosmo` and `torch` versions the outputs came from. The test
fails when the installed versions differ, or when any output moves by more
than the contract's tolerance (relative 1e-4 for flux, absolute 1e-4 for
probabilities and redshift).

## When to regenerate

Only when you are cutting a new package version on purpose: a new checkpoint,
a dependency bump, or a deliberate change to how the package prepares inputs.
Bump `version` in `packages/seldon-modular-model/pyproject.toml` in the same
change.

Never regenerate to make a failing test pass. A released version must keep
producing the same outputs; the service refuses a rebuilt wheel under a
version it has already registered.

## How

From `packages/seldon-modular-model/`, with the package installed in an
environment that matches the worker image (Python 3.13, CPU torch, the
pinned `seldon_core` and `sncosmo`):

```console
$ TORCH_COMPILE_DISABLE=1 SELDON_TORCH_THREADS=1 \
    python -c "from tests.fixtures.light_curves import record; record()"
$ black tests/fixtures/reference_outputs.py
$ TORCH_COMPILE_DISABLE=1 python -m pytest tests/test_reference_outputs.py
```

All three light curves are recorded in one batch. Review the diff of
`reference_outputs.py` before committing it, and say in the commit message
why the outputs moved.
