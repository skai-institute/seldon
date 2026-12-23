---
title: seldon-modular-model on Contract 1.1 - Plan
type: feat
date: 2026-12-23
topic: seldon-modular-model-contract-1.1
artifact_contract: ce-unified-plan/v1
product_contract_source: ce-brainstorm
execution: code
---

# seldon-modular-model on Contract 1.1 - Plan

## Goal Capsule

- **Objective:** The SELDON service team learns, from an outside team actually using it, whether contract 1.1 fixed what the first friction log reported and what still gets in the way, and the service can run a modular-SELDON package that uses 1.1 on purpose.
- **Means:** release `seldon-modular-model` 1.1.0 built to contract 1.1 by following the updated guide, and keep a second friction log while doing it.
- **Product authority:** this plan's Product Contract. The SELDON model contract 1.1 (`seldon-service:packages/seldon-model-contract/SPEC.md` at seldon-service main) governs package behavior wherever this plan is silent.
- **Open blockers:** none.
- **Execution profile:** one PR on skai-institute/seldon from the `bot` remote, branch `feat/seldon-modular-model-contract-1.1`, units U1-U7 in order (R21).
- **Stop conditions:** stop and report if the 1.1 conformance kit fails a check that a change inside the package cannot fix, or if the kit rejects a decision this plan treats as settled.
- **Who finishes:** the agent opens the PR and reads CI; the user merges and creates the `seldon-modular-model-v1.1.0` tag (R12, R21).

---

## Product Contract

### Summary

`seldon-modular-model` 1.1.0 adopts contract 1.1 fully: a literal "1.1" declaration, a validated range and producible bands on its heads, a non-calibrated redshift uncertainty, and the new `truncated_light_curve` caveat and `unsupported_request` refusal, passing the 1.1 conformance kit.
A second friction log, `docs/contract-package/friction-log-contract-1.1.md`, reports what happened to each of the twelve original entries in practice and what new friction the 1.1 work met.
A small index in `docs/contract-package/` versions the logs by contract version; the first log stays untouched.

### Problem Frame

The first friction log (`docs/contract-package/friction-log.md`) recorded twelve places where plugging in a model from outside the service team was harder than it should be.
The service team answered five of them (entries 6, 7, 8, 9, 11) with contract 1.1, released as seldon-service 0.4.0 in scimma/seldon-service#44, and deferred the other seven to plans that do not yet exist.
Nobody outside the service team has tried 1.1, so whether those five fixes work in practice is untested.

The released package also has a latent fault the 1.1 migration notes warn about: it declares its contract version through the library's `CONTRACT_VERSION` constant (`packages/seldon-modular-model/src/seldon_modular_model/package.py:97`).
Rebuilt against the 1.1 library, it would claim 1.1 while using none of it.

### Key Decisions

- **Adopt every 1.1 feature the package already has a behavior for.** Each new 1.1 feature maps to something the package already does: the 256-point cut, the 8-point minimum, the 1104-day training span, untrained bands, and an indicative redshift uncertainty. Full adoption exercises all three new kit checks and gives the service team the most useful evidence. Governs R1-R10. (session-settled: user-directed — chosen over a required-minimum adoption and over staying on 1.0: the minimum would leave the producible and ranges checks with nothing to test.)
- **Keep the detection-based sparse warning alongside the spec's point count.** Training required 8 detections, and the 1.1 count of detections and non-detections alike cannot express that; the kit allows an extra sparse caveat. Governs R7, R9, R19. (session-settled: user-directed — chosen over following the spec count only and over leaving `min_points` undeclared: the spec count alone would stop warning on curves that are mostly non-detections.)
- **Release as 1.1.0.** This follows the seldon-service reference package, which went from 2.0.0 to 2.1.0 for the same move. Governs R12. (session-settled: user-directed — chosen over 2.0.0: stricter semver for the refusal-code change, but out of step with the service team's own precedent.)
- **The second log follows up the first, then adds new entries.** One document answers "what is still painful". Governs R15, R16. (session-settled: user-directed — chosen over new-items-only and over a self-contained restatement of every open issue.)
- **Version friction logs by contract version, with an index.** A log's name says which contract the reader was working against; `friction-log.md` keeps its name and is identified as the contract 1.0 log by the index. Governs R15, R20. (session-settled: user-directed — chosen over sequential numbers and over dated names.)
- **Share through the repository only.** The log lands in this repo's PR, written so each entry can be filed as a seldon-service issue; filing is the user's call afterwards. Governs R21. (session-settled: user-directed — chosen over drafted issue texts and over filing issues from the machine account.)
- **Number new entries from 13.** Entry numbers stay unique across both logs, so "entry 13" needs no log qualifier in issues or conversation. Governs R17.

### Requirements

**Contract 1.1 adoption**

- R1. The package declares contract version "1.1" as a literal string and requires contract library `>=1.1,<2`.
- R2. Each head declares a `validated_range` of `min_points` 8 and `max_points` 256; the `flux_forecast` head also declares `max_eval_span_days` 1104.
- R3. Each head with a bands input declares as producible every accepted pair, untrained bands included; untrained bands keep their `untrained_band` caveat.
- R4. The `redshift` head declares `uncertainty_calibrated` false.
- R5. A request for a band outside a head's producible pairs is refused for that head with `unsupported_request`, and a problem with the object's own data takes precedence per the 1.1 refusal order.
- R6. An object with more than 256 points yields a product computed from at most 256 points that carries `truncated_light_curve`, with a cut that does not depend on the order points arrive in.
- R7. A product carries `sparse_light_curve` when the object has fewer than 8 points by the 1.1 count or fewer than 8 detections.
- R8. Requested times past 1104 days from the earliest point still produce a forecast, carrying `eval_span_beyond_training`.
- R9. Point counts in caveat details follow the 1.1 counting rules (SPEC section 9), counted before truncation; the `sparse_light_curve` detail also carries `n_detections`, so a warning triggered by few detections shows why.
- R10. The package passes the 1.1 conformance kit, including the `registry`, `producible`, and `ranges` checks, at the existing batch-independence tolerance.
- R11. Model outputs other than caveats and refusals are unchanged from 1.0.0: same checkpoint, same filter curves, same numerics.

**Release and hand-off**

- R12. The package version is 1.1.0, set in its own `chore:` commit within the PR and released under the `seldon-modular-model-v1.1.0` tag on the PR's merge commit per `RELEASING.md`; the `seldon-modular-model-v1.0.0` tag stays the release for services older than 0.4.0.
- R13. The hand-off note states the minimum seldon-service version (0.4.0), the contract version, and every consumer-visible change from 1.0.0, including the refusal-code change for unproducible bands and the change of `n_observations` in `sparse_light_curve` from a detection count to the 1.1 point count.
- R14. CI builds and checks the package against the contract library at a pinned seldon-service commit that carries contract 1.1.

**Friction log**

- R15. The second log is a new file, `docs/contract-package/friction-log-contract-1.1.md`; `docs/contract-package/friction-log.md` is left byte-for-byte unchanged.
- R16. The second log opens with a status table covering all twelve original entries: each marked addressed, partly addressed, still open, or worked around, with the evidence from the 1.1 work and a link to the original entry.
- R17. New entries use the first log's format (Where, Expected, What happened, Suggested fix), are numbered from 13, and are each written so they can be filed as a seldon-service issue.
- R18. The log is kept during the work, recording friction when it is met rather than reconstructing it afterwards.
- R19. The log includes an entry for each of these if the 1.1 work confirms it: the contract cannot express a minimum count of detections, citing the extra `n_detections` detail R9 needed as evidence; the kit counts every point in an accepted pair, malformed values included, while the spec counts well-formed points.
- R20. An index in `docs/contract-package/` lists each friction log with the contract version, package version, and seldon-service commit it covers, and states the rule: one log per contract version, and earlier logs are not edited.

**Delivery**

- R21. The work lands as one ready PR on skai-institute/seldon from the `bot` remote; nothing is posted to seldon-service, and merge and tagging stay with the user.
- R22. The grounding dossier (`docs/grounding/seldon-contract-1.1-package.md`) and this plan are committed in that PR as their own `docs:` commit.

### Acceptance Examples

- AE1. **Covers R7, R9.** Given an object with 30 points of which 5 are detections, the products carry `sparse_light_curve` with `n_observations` 30, `n_detections` 5, and `min_points` 8. Given 6 points that are all detections, they also carry it. Given 20 points of which 10 are detections, they do not.
- AE2. **Covers R5.** Given a flux request that includes a registered JWST filter, the flux head is refused with `unsupported_request` while classification and redshift are still produced. Given the same request for an object whose packet has a point with no zero point, the flux head gets the data refusal the 1.0 package gave instead.
- AE3. **Covers R6, R9.** Given 300 well-formed points in accepted pairs, the products carry `truncated_light_curve` with `n_observations` 300 and `max_points` 256, and the same products result when the points arrive reversed.
- AE4. **Covers R8.** Given a request for a time 1200 days after the earliest point, the flux head still returns a forecast and carries `eval_span_beyond_training`.
- AE5. **Covers R3.** Given a request for `ztf` g, which the checkpoint never trained on, the forecast is produced and carries `untrained_band`.

### Scope Boundaries

- Changes to seldon-service, its guide, its contract, or its kit.
- Filing or drafting seldon-service issues.
- Retraining, replacing, or re-hosting the checkpoint, and adding bands or surveys.
- Any edit to `docs/contract-package/friction-log.md`.
- Refusing over-span requests or over-long curves instead of caveating them.
- Deploying the package to a running service.

### Dependencies / Assumptions

- seldon-service main carries contract library 1.1.0 (`seldon-service:packages/seldon-model-contract/pyproject.toml:7`); the contract still has no tags of its own, so CI pins a commit (original entry 1).
- The kit fails only a missing `sparse_light_curve`, never an extra one (`seldon-service:packages/seldon-model-contract/src/seldon_model_contract/conformance/checks.py:233-238`); R7 depends on this.
- The 28 accepted pairs are spelled exactly as in the 1.1 registry (`packages/seldon-modular-model/src/seldon_modular_model/bands.py:21-24`, `seldon-service:packages/seldon-model-contract/src/seldon_model_contract/registry.py:25-30`).
- `tools/tfm_sync/sync.py` already preserves `docs/contract-package/`, `docs/grounding/`, and `docs/plans/` across syncs.

### Outstanding Questions

All four questions deferred to planning are resolved: malformed-point counting by KTD1, the heads R3 applies to by KTD3, the CI pin by KTD5, and the evidence for original entries 2, 3, and 4 in U5.

### Sources / Research

- `docs/grounding/seldon-contract-1.1-package.md`: what changed from contract 1.0 to 1.1, a per-entry status of the first log, and where the package touches each new rule.
- `seldon-service:docs/plans/2026-12-16-0719-feat-model-contract-1-1-plan.md`: the service team's 1.1 plan, which cites the first friction log and defers entries 1, 2, 3, 4, 5, 10, and 12.
- `seldon-service:docs/guides/plugging-in-a-model.md`: the updated guide this work follows, including its section on upgrading a 1.0 package.
- `docs/plans/2026-12-09-1200-feat-seldon-v1.3.0-contract-package-plan.md`: the plan for the 1.0.0 package.

---

## Planning Contract

Product Contract preservation: Product Contract unchanged.

### Key Technical Decisions

- KTD1. **Count only well-formed points, as the spec says.** The truncation and sparse details, and the start of the trained span, keep using the points the package already treats as usable (finite, within float32 range). The kit counts every point in an accepted pair, malformed values included (`seldon-service:packages/seldon-model-contract/src/seldon_model_contract/conformance/checks.py:189`), but its bundled samples are all well-formed, so both counts agree in every kit check. Matching the kit would mean reporting points the model never saw. The disagreement becomes a friction entry (R19). Serves R6, R8, R9.
- KTD2. **Refuse any requested pair outside the producible set with `unsupported_request`, registered or not.** SPEC section 8 calls a band outside the producible pairs a request the package cannot serve, and an unregistered pair such as `("atlas", "o")` is outside them too. One rule replaces today's `incompatible_checkpoint` branch in the flux request step. The refusal stays on the flux head only, and object-level data refusals still come first, because they are decided before any head runs. Serves R5.
- KTD3. **Producible pairs are the accepted set, declared once.** The flux head is the only head with a bands input (`packages/seldon-modular-model/src/seldon_modular_model/package.py`), so R3 applies to it alone. Declaring `producible` as the existing `ACCEPTED` set keeps one source of band truth in `bands.py`. Serves R3.
- KTD4. **Validated ranges come from the constants already in `bands.py`.** `MIN_POINTS`, `MAX_POINTS`, and `TRAINED_SPAN_DAYS` already hold 8, 256, and 1104, so the declaration reads them rather than restating numbers. The span bound goes only on the flux head, the one head with a times input. Serves R2.
- KTD5. **Pin the contract library to seldon-service main at `5da0d419def5f98d7b8b657ae2c85e578337d1e0`.** That commit carries contract library 1.1.0 (`seldon-service:packages/seldon-model-contract/pyproject.toml:7`), and the contract has no tags of its own. The pin moves in the same commit that declares 1.1, because the package cannot import `ValidatedRange` from the 1.0 library. Serves R1, R14.
- KTD6. **Reference outputs stay as recorded.** `packages/seldon-modular-model/tests/fixtures/reference_outputs.py` holds payload numbers only, with no caveats or refusals, and nothing in this work changes the numerics. Serves R11.

### Assumptions

- The bundled kit samples (`seldon-service:packages/seldon-model-contract/src/seldon_model_contract/conformance/samples/`) contain no malformed values, so KTD1 passes the `ranges` check.
- An extra key in a caveat's detail is allowed: SPEC section 9 lists the required keys, and the kit reads only those (`checks.py:233-262`).

### Sequencing

U1 first, because every later code unit builds against the 1.1 library and the declaration. U2 and U3 are independent of each other. U4 documents what U1-U3 built. U5 and U6 can be written alongside the code, with U5 updated as friction appears (R18). U7 goes last so the version bump is its own commit (R12).

---

## Implementation Units

### U1. Declare contract 1.1 and its head fields

- **Goal:** the package declares "1.1" as a literal and states each head's validated range, the flux head's producible pairs, and the redshift head's uncalibrated uncertainty.
- **Requirements:** R1, R2, R3, R4, R14; KTD3, KTD4, KTD5.
- **Dependencies:** none.
- **Files:**
  - `packages/seldon-modular-model/src/seldon_modular_model/package.py`
  - `packages/seldon-modular-model/pyproject.toml`
  - `.github/workflows/seldon-modular-model.yaml`
  - `packages/seldon-modular-model/tests/test_declaration.py`
- **Approach:**
  1. Replace the `CONTRACT_VERSION` import and use with the literal "1.1".
  2. Give every head a validated range with min 8 and max 256 points, adding the 1104-day span bound on the flux head only.
  3. Declare the flux head's producible pairs as `ACCEPTED`, and `uncertainty_calibrated` false on redshift.
  4. Update the head description strings so they describe truncation, the sparse rule, the unsupported-request refusal, and the uncalibrated redshift uncertainty.
  5. Raise the contract requirement to `>=1.1,<2` and move the CI `CONTRACT_REF` to the KTD5 commit.
- **Patterns to follow:** the seldon-service guide's example declaration (`seldon-service:docs/guides/plugging-in-a-model.md`, the example that sets `validated_range` and `producible`).
- **Test scenarios:**
  - The declaration's contract version is the string "1.1" even when the installed library constant differs. This test catches a regression to the constant, and it misses nothing the kit's `declaration` check would see.
  - Each of the three heads declares min_points 8 and max_points 256. Only `flux_forecast` declares max_eval_span_days 1104.
  - `flux_forecast` declares as producible exactly the 28 accepted pairs, and its default LSST bands are among them.
  - `redshift` declares `uncertainty_calibrated` false, and the other heads leave it unset.
  - `describe()` still builds without loading the model.
- **Verification:** the declaration tests pass, and the 1.1 kit's `declaration` and `registry` checks pass.

### U2. Refuse unproducible requested bands with `unsupported_request`

- **Goal:** a flux request naming a pair outside the producible set gets `unsupported_request` on the flux head alone.
- **Requirements:** R5; KTD2.
- **Dependencies:** U1.
- **Files:**
  - `packages/seldon-modular-model/src/seldon_modular_model/prepare.py`
  - `packages/seldon-modular-model/tests/test_prepare.py`
  - `packages/seldon-modular-model/tests/test_package.py`
- **Approach:** change the refusal code and message in the flux request step. Keep naming the offending pairs in the detail. The test and the code also drop the phrase "this package's checkpoint can forecast" in favor of producible pairs.
- **Test scenarios:**
  - Covers AE2. A flux request for a JWST filter on a well-formed object returns `unsupported_request` for the flux head, naming that pair, while classification and redshift return products.
  - Covers AE2. The same request for an object with a point missing its zero point returns `missing_zero_point` for every head.
  - A request for an unregistered pair such as `("atlas", "o")` returns `unsupported_request` (this updates the existing test in `test_package.py`).
  - A request mixing a producible and an unproducible pair is refused as a whole, naming only the unproducible pair.
  - Covers AE5. A request for `ztf` g returns a forecast carrying `untrained_band`.
- **Verification:** the prepare and package tests pass, and the 1.1 kit's `producible` and `vocabulary` checks pass.

### U3. Report truncation and explain sparse warnings

- **Goal:** over-long curves carry `truncated_light_curve`, and the sparse warning's detail shows both the point count and the detection count.
- **Requirements:** R6, R7, R8, R9; KTD1.
- **Dependencies:** U1.
- **Files:**
  - `packages/seldon-modular-model/src/seldon_modular_model/prepare.py`
  - `packages/seldon-modular-model/tests/test_prepare.py`
  - `packages/seldon-modular-model/tests/test_package.py`
- **Approach:**
  1. Add a `truncated_light_curve` caveat when the usable point count is above 256. Its detail is `n_observations` (the usable count before the cut) and `max_points`.
  2. Keep the sparse trigger at fewer than 8 detections, which also covers fewer than 8 points (R7). Its detail becomes `n_observations` (usable points), `n_detections`, and `min_points`.
  3. Leave the span caveat's trigger and its earliest-point origin as they are (R8, KTD1).
  4. Keep the existing order-independent cut, and keep caveats in a fixed order.
- **Patterns to follow:** the existing `caveats()` construction and its fixed ordering.
- **Test scenarios:**
  - Covers AE3. 300 well-formed points give `truncated_light_curve` with `n_observations` 300 and `max_points` 256, and the same products when the points arrive reversed.
  - 256 points give no truncation caveat, and 257 give one.
  - Covers AE1. 30 points with 5 detections give `sparse_light_curve` with detail `n_observations` 30, `n_detections` 5, `min_points` 8.
  - Covers AE1. 6 points, all detections, give the sparse caveat. 20 points with 10 detections give none.
  - A curve with 300 points and a few malformed ones reports only the well-formed points in `n_observations` (KTD1).
  - Covers AE4. A flux request 1200 days after the earliest point still returns a forecast with `eval_span_beyond_training`.
  - The existing sparse tests are updated to the new detail shape.
- **Verification:** the prepare and package tests pass, and the 1.1 kit's `ranges` check passes, including its forward-and-reversed over-maximum packet.

### U4. Update the hand-off note and README for 1.1.0

- **Goal:** the service team can deploy 1.1.0 from the hand-off note alone.
- **Requirements:** R12, R13.
- **Dependencies:** U1, U2, U3.
- **Files:**
  - `packages/seldon-modular-model/HANDOFF.md`
  - `packages/seldon-modular-model/README.md`
- **Approach:**
  1. Restate the hand-off note for 1.1.0: contract 1.1, minimum seldon-service 0.4.0, the new head fields, `unsupported_request`, `truncated_light_curve`, and the changed `n_observations` meaning in the sparse caveat.
  2. Say that `seldon-modular-model-v1.0.0` remains for older services.
  3. Replace the note that `ps1` and `des` are names this package chose with a pointer to the 1.1 registry.
  4. Move the README's install pin to the KTD5 commit.
- **Test expectation:** none -- documentation only.
- **Verification:** every consumer-visible change from U1-U3 appears in the hand-off note, and the README's commands use the new pin.

### U5. Write the contract 1.1 friction log

- **Goal:** the service team gets a follow-up on the twelve original entries and the new friction from the 1.1 work.
- **Requirements:** R15, R16, R17, R18, R19.
- **Dependencies:** none to start. It is finished after U1-U4 and the CI run.
- **Files:** `docs/contract-package/friction-log-contract-1.1.md` (new).
- **Approach:**
  1. Open with what the log covers: contract 1.1, package 1.1.0, and the seldon-service commit from KTD5.
  2. Add the status table for entries 1-12, each with its evidence from this work and a link to the entry in `friction-log.md`. Entries 2, 3, and 4 are judged from the CI image mirror and say so.
  3. Add new entries from 13 in the four-field format, recorded as they happen, including the R19 candidates when the work confirms them.
  4. Leave `docs/contract-package/friction-log.md` untouched.
- **Patterns to follow:** `docs/contract-package/friction-log.md` entry structure.
- **Test expectation:** none -- documentation only.
- **Verification:** `git diff` shows no change to `friction-log.md`, and every status row cites evidence.

### U6. Add the friction-log index

- **Goal:** a reader can find each friction log and the contract version it covers.
- **Requirements:** R20.
- **Dependencies:** U5.
- **Files:** `docs/contract-package/README.md` (new).
- **Approach:**
  1. List both logs with their contract version, package version, and seldon-service commit (`d1544a67` for 1.0, the KTD5 commit for 1.1).
  2. State the rule: one log per contract version, and earlier logs are not edited.
  3. Mention `regenerating-reference-outputs.md` as the other document in the directory.
- **Test expectation:** none -- documentation only.
- **Verification:** the index links resolve.

### U7. Bump the package to 1.1.0

- **Goal:** the package reports version 1.1.0.
- **Requirements:** R12.
- **Dependencies:** U1-U6.
- **Files:** `packages/seldon-modular-model/pyproject.toml`.
- **Approach:** change `version` alone, in its own `chore:` commit.
- **Test expectation:** none -- the declaration test reads the version from installed metadata, so a reinstall picks it up.
- **Verification:** an editable reinstall makes `describe()` report 1.1.0.

---

## Verification Contract

| Gate | Command (from the repo root, in the package's virtualenv with contract library 1.1 installed at the KTD5 commit) | Proves |
|---|---|---|
| Package tests | `TORCH_COMPILE_DISABLE=1 python -m pytest packages/seldon-modular-model/tests` | U1-U3 behavior, reference outputs unchanged (R11) |
| Conformance | `TORCH_COMPILE_DISABLE=1 python -m seldon_model_contract.conformance seldon-modular --max-batch 32` | R10, including `registry`, `producible`, `ranges` |
| Repo tests | `python -m pytest tests` | The sync tool still preserves `docs/contract-package/` |
| Format | `black --check packages/seldon-modular-model` | Python formatting |
| CI | the `package` and `test` jobs on the PR | The same gates on the GitHub runner, from a wheel build |
| Hand-off note | read `packages/seldon-modular-model/HANDOFF.md` against U1-U3 | Every consumer-visible change is listed (R13) |
| Friction-log index | follow each link in `docs/contract-package/README.md` | Both logs are listed and reachable (R20) |

Reinstall the package (editable) after U7 and before the final run, so installed metadata carries 1.1.0.

---

## Definition of Done

- Every gate in the Verification Contract passes locally, and both CI jobs pass on the PR. "No checks reported" counts as a failure.
- `docs/contract-package/friction-log.md` is byte-for-byte unchanged.
- The hand-off note lists every consumer-visible change from 1.0.0 and the minimum service version (R13).
- The index lists both friction logs with contract version, package version, and seldon-service commit (R20).
- After the U7 reinstall, `describe()` reports package version 1.1.0 (R12).
- The friction log status table covers entries 1-12, and new entries start at 13.
- This plan and `docs/grounding/seldon-contract-1.1-package.md` are committed in their own `docs:` commit (R22), with no machine-local paths or personal data.
- No dead-end code from abandoned attempts remains in the diff.
- The PR is open on skai-institute/seldon from the `bot` remote's `feat/seldon-modular-model-contract-1.1` branch, and its merge is pending with the user.
