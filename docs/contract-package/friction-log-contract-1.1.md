# Friction log: moving seldon-modular-model to contract 1.1

This log follows up the [contract 1.0 friction log](friction-log.md) and records new friction met while moving `seldon-modular-model` from 1.0.0 to 1.1.0 by following `scimma/seldon-service`'s `docs/guides/plugging-in-a-model.md` (the guide) and `packages/seldon-model-contract/SPEC.md` (the contract, version 1.1) at seldon-service commit `5da0d419def5f98d7b8b657ae2c85e578337d1e0`. Entries are numbered from 13 so that a number names one entry across both logs. Each entry is written so it can be filed as a seldon-service issue.

## Status of the contract 1.0 entries

Each status comes from doing the 1.1 work, not only from reading the release notes. Entries 2, 3, and 4 concern the worker image; this work exercised them through the CI job that mirrors the image (`.github/workflows/seldon-modular-model.yaml`), not through a real image build.

| Entry | Status | Evidence from the 1.1 work |
|---|---|---|
| [1. Kit installable only from a checkout](friction-log.md#1-the-conformance-kit-can-only-be-installed-from-a-seldon-service-checkout) | Still open | The guide still installs the kit with `pip install /path/to/seldon-service/packages/seldon-model-contract`. The contract has no tags of its own, so this package and its CI pin a seldon-service commit. |
| [2. Kit fails for a torch package](friction-log.md#2-running-the-kit-as-the-guide-shows-fails-for-a-torch-package) | Still open, worked around | The guide still does not mention `TORCH_COMPILE_DISABLE`. The CI job and the README set it, as for 1.0.0. |
| [3. Image installs seldon_core from a private repository](friction-log.md#3-the-worker-image-installs-seldon_core-from-a-private-repository) | Still open | The guide still requires the `gh_token` build secret, and `app/Dockerfile` still installs `seldon_core` with `required=true` on that secret. |
| [4. "List every dependency" vs image-owned dependencies](friction-log.md#4-list-every-dependency-conflicts-with-how-the-image-installs-packages) | Still open, worked around | Section 5 of the guide is unchanged. The hand-off note again names `SELDON_CORE_REF`, torch, and lightning by hand. |
| [5. Stale reference version in the guide](friction-log.md#5-the-guides-example-shows-a-stale-reference-version) | Still open, wider gap | The section 1 example and the check in "First switch to the contract" still show `2.0.0`; the reference package is now `2.1.0`. |
| [6. Survey names undefined](friction-log.md#6-survey-names-other-than-lsst-ztf-and-roman-are-undefined) | Addressed | All 28 of this package's pairs are in the 1.1 registry with exactly the spellings it already used, and the kit's `registry` check passes. |
| [7. No code for an unaccepted requested band](friction-log.md#7-no-refusal-code-fits-a-requested-band-the-package-does-not-accept) | Addressed | The flux head now refuses with `unsupported_request`, and the kit's `producible` check passes (it requests `jwst F070W`). |
| [8. No caveat for an over-long curve](friction-log.md#8-no-caveat-fits-a-light-curve-longer-than-the-model-was-trained-on) | Addressed | The cut to 256 points now carries `truncated_light_curve`, and the kit's `ranges` check passes with its forward-and-reversed 276-point curve. |
| [9. No way to mark a weakly calibrated scalar](friction-log.md#9-no-caveat-fits-an-unvalidated-or-weakly-calibrated-scalar) | Addressed, differently | The redshift head declares `uncertainty_calibrated` false. That is a declaration field rather than the suggested caveat or payload field, so a consumer reading only products does not see it. |
| [10. Reference describe() loads the model](friction-log.md#10-the-reference-packages-describe-loads-the-model) | Still open | The reference package's `describe()` still calls `runtime.model_description()`, while the guide advises building the declaration without loading the model. |
| [11. No place for a training range](friction-log.md#11-the-contract-has-no-place-for-a-packages-training-range) | Addressed, with a gap | Each head now declares `validated_range` (8 to 256 points, and 1104 days on the flux head), and the `ranges` check passes. The range cannot say that the minimum counts detections; see entry 13. |
| [12. Batch tolerance vs float32 batching](friction-log.md#12-the-batch-independence-tolerance-is-tighter-than-float32-batching) | Still open, worked around | The tolerance is still 1e-4 and the guide still says nothing about worker CPUs. The package keeps its 1.0.0 workaround, one object at a time in float64. |

Five entries are addressed (6, 7, 8, 9, 11) and seven are still open (1, 2, 3, 4, 5, 10, 12).

## 13. A validated range cannot state a minimum number of detections

- **Where:** contract sections 4 (`validated_range`) and 9 (counting rules, `sparse_light_curve` detail).
- **Expected:** a way to declare the training minimum as this model has it: every ELAsTiCC training curve had at least 8 detections.
- **What happened:** `min_points` counts detections and non-detections alike, so a curve of 30 non-detections and 2 detections is inside the declared range though it is far from anything the model saw. The package declares `min_points` 8, and also raises `sparse_light_curve` below 8 detections, which the contract allows because the package decides which caveats apply. The spec's detail for that caveat, `n_observations` and `min_points`, would then read "30 points, minimum 8" on a sparse warning, so the package adds an `n_detections` key the contract does not define. The kit's synthetic packets near `min_points` copy their detection flags from a sample, so a package with a detection rule can draw the caveat on packets the kit treats as in range. The kit allows that, but nothing in the contract says it may.
- **Suggested fix:** add an optional `min_detections` to `validated_range` and an `n_detections` key to `sparse_light_curve`, in a minor contract version.

## 14. The kit counts points the contract calls malformed

- **Where:** contract sections 2 and 9; `seldon_model_contract/conformance/checks.py`, `accepted_points`.
- **Expected:** the kit counts points the way the contract does. Section 9 counts "the well-formed points in accepted pairs", and section 2 calls a point with a non-finite number malformed.
- **What happened:** `accepted_points` keeps every point in an accepted pair, malformed ones included. The kit then expects that count in `truncated_light_curve`'s `n_observations` and uses those points' earliest time as the start of the evaluation span. The package counts well-formed points, so the two would disagree on any packet with a malformed point. The kit's bundled samples have none, so the package passes today. The package also drops points whose values are finite but too large for the model's float32 arithmetic. The contract has no word for a point that is well-formed but unusable by the model.
- **Suggested fix:** have `accepted_points` drop malformed points, and add a malformed point to one bundled sample so the `ranges` check covers the rule. Optionally let a package count only points it can use, and say so in its declaration.

## 15. The guide does not name the service version a 1.1 package needs

- **Where:** guide section 2 (the contract version note).
- **Expected:** the seldon-service release a package declaring 1.1 needs, so the hand-off note can state it.
- **What happened:** the guide says an older service refuses to install a package that requires contract library 1.1, but not which release is new enough. The answer, 0.4.0, was found only in seldon-service's `CHANGELOG.md`.
- **Suggested fix:** state in the guide that contract 1.1 packages need seldon-service 0.4.0 or later, and keep a small table of contract version to minimum service release.

## 16. The narrowed `incompatible_checkpoint` leaves non-finite model output without a clear code

- **Where:** contract section 8.
- **Expected:** a code for "the model ran but produced NaN or infinity for this object", which the package refuses per head rather than return.
- **What happened:** 1.1 defines `incompatible_checkpoint` as a reason other than a requested input, followed by two examples: an unknown head, and an object outside the validated range. It is unclear whether those two are the whole definition. The package still uses `incompatible_checkpoint` for non-finite output, which fits the first clause but neither example.
- **Suggested fix:** mark the two cases as examples ("such as"), or name non-finite output as a third case.

## 17. `seldon_core` shares its name with an unrelated PyPI package

- **Where:** guide section 5 (what to hand over) and `app/Dockerfile`; this package's `pyproject.toml`.
- **Expected:** a package that depends on `seldon_core` installs the SELDON library, or fails to install.
- **What happened:** PyPI hosts `seldon-core`, SeldonIO's ML-serving client, and it has a 1.3.0 release. Package names normalize, so a requirement `seldon_core==1.3.0` resolves to it whenever SELDON's `seldon_core` has not been installed from `skai-institute/seldon` first. `uv` did exactly that while reviewing this change. Here the install then fails, because that release needs `PyYAML<5.4` and sncosmo needs 6.0.1 or later, but a package without such a conflict would install the wrong library silently. This was already true of 1.0.0; the image avoids it only because it installs `seldon_core` from git before the model package.
- **Suggested fix:** say in the guide that `seldon_core` must be installed from `skai-institute/seldon` before a package that requires it, and consider having the image install the model package with `--no-deps` for that one requirement, or renaming the distribution.

## What worked

The guide's upgrade section described exactly what happened to this package: its `CONTRACT_VERSION` declaration would have claimed 1.1 silently once the 1.1 library was installed. The kit's failure messages named the failing pair and the missing caveat precisely ("a request for unproducible jwst F070W got refusal incompatible_checkpoint, expected unsupported_request"), so each fix was a one-step change.
