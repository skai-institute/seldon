# Friction log: plugging in a model from outside the service team

This log records each place where `scimma/seldon-service`'s
`docs/guides/plugging-in-a-model.md` (the guide) or
`packages/seldon-model-contract/SPEC.md` (the contract, version 1.0) fell
short for a team building a package from outside the service team. It was
kept while building `seldon-modular-model` 1.0.0 in this repository against
seldon-service commit `d1544a67808a3d231e96a1f2f809f799569600e8`. Each entry
is written so it can be filed as a seldon-service issue.

## 1. The conformance kit can only be installed from a seldon-service checkout

- **Where:** guide section 4.
- **Expected:** an outside team installs the contract package and its kit
  from a published location.
- **What happened:** the guide's command is
  `pip install /path/to/seldon-service/packages/seldon-model-contract`, and
  `seldon-model-contract` is not on PyPI. The contract has no tags of its
  own, so CI has to pin an arbitrary seldon-service commit:
  `pip install "seldon-model-contract @ git+https://github.com/scimma/seldon-service@<sha>#subdirectory=packages/seldon-model-contract"`.
- **Suggested fix:** publish `seldon-model-contract` (PyPI or tagged
  releases such as `contract-v1.0.0`) and give that install command in the
  guide.

## 2. Running the kit as the guide shows fails for a torch package

- **Where:** guide section 4; contract section 12.
- **Expected:** the guide's conformance command runs as written.
- **What happened:** the worker image sets `TORCH_COMPILE_DISABLE=1`, and a
  package that, like the reference, refuses to load with torch compilation
  on fails six of the seven checks when the kit is run as the guide shows.
  Nothing in the guide or the contract says the worker runs with compilation
  disabled.
- **Suggested fix:** state the worker's environment (`TORCH_COMPILE_DISABLE`,
  `OMP_NUM_THREADS`, `SELDON_TORCH_THREADS`, `MPLBACKEND`) in the guide, and
  show it in the conformance command.

## 3. The worker image installs seldon_core from a private repository

- **Where:** guide section 6; `app/Dockerfile` worker stage.
- **Expected:** an outside team's package can be built into a worker image
  with public sources.
- **What happened:** the Dockerfile always installs `seldon_core` from the
  private TFM repository at `SELDON_CORE_REF` through a required BuildKit
  secret, even though `skai-institute/seldon` publishes the same library at
  the same tags.
- **Suggested fix:** install `seldon_core` from the public repository, make
  the `gh_token` secret optional, and move the `seldon_core` install out of
  the generic worker stage so a package that needs no `seldon_core` does not
  pay for it.

## 4. "List every dependency" conflicts with how the image installs packages

- **Where:** guide section 5; the reference package's `pyproject.toml`;
  `app/Dockerfile`.
- **Expected:** declaring every dependency in `pyproject.toml`, as section 5
  asks, is safe.
- **What happened:** the image installs torch, lightning and `seldon_core`
  first, then the package's wheel with its dependencies. Declaring torch
  risks pip resolving a CUDA build over the CPU one, so the reference package
  leaves torch and `seldon_core` undeclared, against section 5. This package
  declares `seldon_core==1.3.0`, which installs only if `SELDON_CORE_REF` is
  set to match; with the default the build fails resolving it.
- **Suggested fix:** say in section 5 which dependencies the image owns
  (torch, lightning, `seldon_core`) and must stay undeclared or exactly
  pinned, and make `SELDON_CORE_REF` part of the hand-off the guide asks for.

## 5. The guide's example shows a stale reference version

- **Where:** guide section 1.
- **Expected:** the example `pyproject.toml` matches the reference package.
- **What happened:** the guide shows `version = "2.0.0"`; the reference
  package is at `2.0.1`.
- **Suggested fix:** update the example, or drop the version line from it.

## 6. Survey names other than lsst, ztf and roman are undefined

- **Where:** contract section 3.
- **Expected:** a list of survey names, so two packages spell PS1 or DES the
  same way.
- **What happened:** section 3 gives only `lsst`, `ztf` and `roman` as
  examples. This package chose `ps1` and `des`; the reference package chose
  `jwst` for JWST NIRCam. Packages and brokers can drift apart silently.
- **Suggested fix:** add a registry of survey names and band spellings to
  the contract, starting with `lsst`, `ztf`, `roman`, `ps1`, `des`, `jwst`.

## 7. No refusal code fits a requested band the package does not accept

- **Where:** contract sections 5 and 8.
- **Expected:** a code for "an operator requested a band this package cannot
  produce".
- **What happened:** `unknown_band` is defined as "no point is in a survey
  and band pair the package accepts", which is about observed points. The
  reference package uses it for requested bands anyway; this package uses
  `incompatible_checkpoint`. The same situation gets different codes.
- **Suggested fix:** define a code for unaccepted requested inputs, or widen
  `unknown_band`'s definition to cover them, in a minor contract version.

## 8. No caveat fits a light curve longer than the model was trained on

- **Where:** contract section 9.
- **Expected:** a caveat for "more points than the validated range".
- **What happened:** this model was conditioned on at most 256 points in
  training. The package cuts longer curves to 256 points, which keeps the
  model inside its range but changes what it sees. Section 9 forbids hiding
  that, yet `sparse_light_curve` covers only the opposite case, and an
  invented code would fail the kit.
- **Suggested fix:** add a caveat such as `truncated_light_curve` with
  `n_observations` and `max_points`.

## 9. No caveat fits an unvalidated or weakly calibrated scalar

- **Where:** contract sections 6 and 9.
- **Expected:** a way to say a scalar's uncertainty is indicative.
- **What happened:** the redshift head's uncertainty is dominated by the
  training noise floor; the model's own posterior is narrow and weakly
  calibrated. The only place to say so is the head's free-text description.
- **Suggested fix:** add a caveat for an uncalibrated uncertainty, or an
  optional `uncertainty_kind` field in the `scalar` payload.

## 10. The reference package's describe() loads the model

- **Where:** guide section 1 ("so that describe() stays cheap"); the
  reference package's `package.py`.
- **Expected:** the reference package follows the guide's advice.
- **What happened:** the reference package's `describe()` calls the runtime's
  model description, which loads the model. An outside team copying the
  reference gets a `describe()` that takes seconds and a gigabyte.
- **Suggested fix:** build the reference's declaration from static data, or
  note in the guide that the reference does not follow this advice.

## 11. The contract has no place for a package's training range

- **Where:** contract section 9; guide section 3.
- **Expected:** guidance on how a package determines the thresholds behind
  `sparse_light_curve` and `eval_span_beyond_training`.
- **What happened:** the reference never emits `eval_span_beyond_training`.
  To set a threshold, this package measured the training data itself (the
  longest ELAsTiCC light curve spans 1104 days); a team without the training
  data could not.
- **Suggested fix:** say in the guide where a model team should state its
  validated ranges (for example in the hand-off note or the head
  description), and show the reference doing it.

## 12. The batch-independence tolerance is tighter than float32 batching

- **Where:** contract section 7; the reference package's batched inference.
- **Expected:** a package that batches objects through a float32 model meets
  the 1e-4 batch-independence tolerance.
- **What happened:** this package first ran each batch through the model in
  float32. On the developer's machine an object's flux varied by 4e-6 with
  batch size, but on a GitHub-hosted runner it varied by 1.3e-4, failing the
  tolerance. The float32 outputs themselves differ from float64 by about
  1e-4, so float32 rounding alone is the size of the tolerance and moves with
  CPU model and batch shape. The package now runs each object on its own in
  float64, which agrees across batch sizes to about 1e-14 and across machines.
  `seldon-reference-model` batches in float32 and may hit the same limit on
  other hardware.
- **Suggested fix:** state in the guide that batch independence must hold on
  the worker's CPUs, not only where the package was developed, and either
  run the reference package's conformance check on more than one CPU type or
  move it to per-object or float64 inference.

