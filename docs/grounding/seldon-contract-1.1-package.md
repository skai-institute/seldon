# Grounding: updating seldon-modular-model to SELDON model contract 1.1

Extraction only. Sources: this repository at `main` (4dbe73c), and `scimma/seldon-service`
at `main` 5da0d419def5f98d7b8b657ae2c85e578337d1e0, compared with the 1.0 base
d1544a67808a3d231e96a1f2f809f799569600e8. seldon-service paths are prefixed `seldon-service:`;
`SPEC` = `seldon-service:packages/seldon-model-contract/SPEC.md`, `GUIDE` =
`seldon-service:docs/guides/plugging-in-a-model.md`, `CHECKS` =
`seldon-service:packages/seldon-model-contract/src/seldon_model_contract/conformance/checks.py`.

## 1. What changed, d1544a67 -> main

Commits on the contract and guide paths (`git log d1544a67..main`):
a71bbe4 "feat(contract): add contract 1.1 vocabulary and survey registry"; 9e50150 "feat(contract):
let heads declare validated range, calibration, producible bands"; adbff8e "feat(contract): judge
packages by declared version and check 1.1 rules"; fb6ed48 "docs: explain contract 1.1 to model teams
and record it in the changelog"; a9e9b4d, 34713ea (kit refactor, tests); fac8301 "docs: warn 1.0
packages that copied CONTRACT_VERSION before upgrading". All landed as scimma/seldon-service#44
("feat: model contract 1.1 for outside model teams", merged 2026-12-16), released in service 0.4.0
(`seldon-service:CHANGELOG.md:188`). Contract distribution `seldon-model-contract` 1.0.0 -> 1.1.0
(`seldon-service:packages/seldon-model-contract/pyproject.toml:7`). No contract-specific git tags exist
(tags are service tags `v0.x.y` only).

### Versioning and compatibility (a 1.0 package still loads)
- SPEC:12 "The service runs a package only when the major versions match and the package's minor version is not newer than the service's." (unchanged rule)
- SPEC:13 "A package states its contract version as a literal string, not by copying a library constant, so its declared version does not change when a newer contract library is installed. A package that uses anything a minor version added must declare that minor version or later."
- SPEC:14 "1.1 added the `unsupported_request` refusal, the `truncated_light_curve` caveat, the head fields `validated_range`, `uncertainty_calibrated`, and `producible` (section 4), and the survey and band registry (section 13)."
- SPEC:194 "The kit judges a package by the contract version it declares: a 1.0 package is checked against 1.0's rules, and fails if it uses anything 1.1 added."
- `seldon-service:CHANGELOG.md:198-200` "a package that declares a literal `\"1.0\"` keeps passing ... The service runs 1.0 and 1.1 packages side by side; no database migration (#44)."
- `seldon-service:CHANGELOG.md:204-209` (Migration) "A package written to the 1.0 guide sets `contract_version=CONTRACT_VERSION`, which now reads `\"1.1\"`. Rebuilt against contract library 1.1 unchanged, it would claim 1.1 and be checked against the survey registry. Before installing library 1.1, either change it to the literal `\"1.0\"`, or adopt 1.1 deliberately by declaring `\"1.1\"` and requiring `seldon-model-contract>=1.1,<2`."
- version.py: `CONTRACT_VERSION = "1.1"`, new `CONTRACT_1_0`, `CONTRACT_1_1`, and `at_least(version, minimum)`; `is_supported` now `return at_least(service_version, package_version)` (`seldon-service:packages/seldon-model-contract/src/seldon_model_contract/version.py`).

### Head fields (heads.py, SPEC section 4)
- SPEC:82-85 "From 1.1 a head may also declare, each optional and omitted when not set:" `validated_range` ("any of `min_points`, `max_points` (positive integers, `min_points` not above `max_points`), and `max_eval_span_days` (a positive number of days) ... Declare only a bound you can measure."); `uncertainty_calibrated` ("`true` or `false`, on a `scalar` head only"); `producible` ("on a head with a `bands` input only. Every producible pair is also in `accepted`, and the head's default bands are among them. A band the head can produce without training data is still producible; its products carry `untrained_band`.")
- SPEC:86 "In a 1.1 declaration every `accepted`, default-band, and producible pair is registered (section 13)."
- heads.py: new `ValidatedRange(min_points, max_points, max_eval_span_days)` dataclass, raises "must set at least one bound"; `HeadDeclaration` gains `validated_range`, `uncertainty_calibrated`, `producible: frozenset[tuple[str, str]] | None`; `__post_init__` raises "uncertainty_calibrated is allowed only on a scalar head" and "producible is allowed only on a head with a bands input"; `fields_added_in_1_1()`; `to_dict` emits 1.1 fields "only when it is set, so a 1.0 head serializes exactly as it did under contract 1.0." (`seldon-service:packages/seldon-model-contract/src/seldon_model_contract/heads.py`)
- `__init__.py` now exports `ValidatedRange`, `REGISTRY`, `is_registered`, `registered_bands`, `registered_surveys`, `caveat_known_at`, `refusal_known_at`.

### Vocabulary (vocabulary.py, SPEC sections 8, 9, 11)
- SPEC:148 `incompatible_checkpoint` narrowed: "for a reason other than a requested input: an unknown head, or an object outside the head's validated range that the package will not serve."
- SPEC:149 new `unsupported_request`: "A requested input is one the package cannot serve, such as a band outside the head's producible pairs or times past its validated span. Added in 1.1."
- SPEC:153 "When more than one refusal applies, a problem with the object's own data (`unknown_band`, `missing_zero_point`, `no_usable_observations`) takes precedence over a problem with the request (`unsupported_request`)."
- SPEC:165 new caveat `truncated_light_curve`: "computed from fewer points than the object has, because it had more than the head's validated maximum." Detail `n_observations`, `max_points`.
- SPEC:171-177 counting rules: "**Points** are the well-formed points in accepted pairs, detections and non-detections alike, counted before any truncation." / "**Evaluation span** is the time from the earliest of those points to the latest requested time. It applies only to a head with a `times` input." / fewer than `min_points` -> `sparse_light_curve`; more than `max_points` -> "a product computed from at most `max_points` points that carries `truncated_light_curve`"; span past `max_eval_span_days` -> `eval_span_beyond_training`. "A package that refuses instead uses `incompatible_checkpoint` for too many points and `unsupported_request` for times past the span."
- vocabulary.py: each code records its introducing version; `refusal_known_at(code, version)`, `caveat_known_at(code, version)`.
- SPEC section 11 now: "The conformance kit fails a package that emits a code outside the vocabulary of the contract version the package declares".

### Registry (new registry.py, SPEC section 13)
- SPEC:198 "A 1.1 package names a filter only by a registered survey and one of its registered bands. Spellings are exact and case-sensitive. Adding a survey or a band is a minor contract version; ask the service team for one."
- `seldon-service:packages/seldon-model-contract/src/seldon_model_contract/registry.py:25-32`: `lsst` u g r i z y; `ztf` g r i; `ps1` g r i z y; `des` u g r i z y; `roman` F062 F087 F106 F129 F146 F158 F184 F213; `jwst` 29 NIRCam filters. Line 9: "The registry starts in contract 1.1 and applies only to packages that declare 1.1 or later."

### New conformance checks (CHECKS)
Run order, CHECKS:798-809: declaration, completeness, vocabulary, exclusion, **registry, producible, ranges**, batch_independence, json_round_trip, determinism. Tolerance unchanged: CHECKS:49-50 `REL_TOL = 1e-4`, `ABS_TOL = 1e-4`.
- declaration (changed), CHECKS:376-387: a package declaring < 1.1 fails if any head "sets {fields}, added in contract 1.1, but the package declares {version}".
- vocabulary (changed), CHECKS:415: codes judged by `refusal_known_at` / `caveat_known_at` at the declared version.
- For a < 1.1 package, each new check passes as "not applicable: the package declares contract {version}" (`_not_applicable`).
- registry, CHECKS:522: every `accepted`, default-band and `producible` pair must satisfy `is_registered(survey, band, version)`.
- producible, CHECKS:555: for heads with `producible`: default bands must be among producible; producible must be a subset of `accepted`; for the first registered pair not in producible, a request for it must return `unsupported_request` (or the same data refusal the default request earns).
- ranges, CHECKS:607 with `range_problem` CHECKS:201: for heads with `validated_range`, tests samples plus synthetic packets of n-1, n, n+1 points at each bound; checks `sparse_light_curve` presence, `truncated_light_curve` with detail exactly `{"n_observations": n, "max_points": max}`, and `eval_span_beyond_training`. `_over_maximum_problem` (CHECKS:684) sends max+20 points with every fifth a non-detection plus 3 foreign-pair points, forward and reversed; outcomes must agree. `_span_problem` (CHECKS:714) appends a time `min(accepted) + max_eval_span_days + 1.0`. "A refusal always satisfies the range."

### Guide changes (GUIDE)
- GUIDE:53 example now `"seldon-model-contract>=1.1,<2"`; example `version = "2.0.0"` unchanged (GUIDE:51).
- GUIDE:88-95 "Write the contract version as a literal string, such as `\"1.1\"`, not the library's `CONTRACT_VERSION` constant ... Require at least that contract library in your `pyproject.toml` (`seldon-model-contract>=1.1,<2`), so an older service image refuses to install your package instead of failing when it loads".
- GUIDE:105-111 registry usage; "If your model needs a survey or band the registry lacks, ask the service team to add it in a minor contract version rather than inventing a spelling".
- GUIDE example declaration adds `validated_range=ValidatedRange(min_points=8, max_points=256, max_eval_span_days=1104.0)`, `producible=ACCEPTED`, and a `redshift` scalar head with `uncertainty_calibrated=False` (description "Photometric redshift; its uncertainty is indicative.").
- GUIDE:216-223 "**Where the validated range comes from.** Measure it from your training set ... The modular package, for example, measured its longest ELAsTiCC training curve at 1104 days. Declare only a bound you can measure. The reference package declares its checkpoint's 32-point training minimum and leaves maximum points and span undeclared".
- GUIDE:232-233 truncation: "chosen so that the result does not depend on the order points arrive in (evenly spaced in time works), and add `truncated_light_curve`."
- GUIDE:240-244 "**Asking for new vocabulary.** ... open an issue on `scimma/seldon-service` naming the code, survey, or band you need".
- GUIDE:286-291 "If your package was written to the 1.0 version of this guide, it sets `contract_version=CONTRACT_VERSION`, which reads `\"1.1\"` once the contract library is 1.1: change it to the literal `\"1.0\"` before upgrading the library, or adopt 1.1 on purpose." GUIDE:293-303 list `registry`, `producible`, `ranges`; ranges "can see the caveat and its detail, not how many points your model actually used."
- Reference package is now 2.1.0 (`seldon-service:packages/seldon-reference-model/pyproject.toml:9`) and uses `RefusalCode.UNSUPPORTED_REQUEST` (`seldon-service:packages/seldon-reference-model/src/seldon_reference_model/package.py:228`).

## 2. Friction-log entries vs 1.1

Scope statement, `seldon-service:docs/plans/2026-12-16-0719-feat-model-contract-1-1-plan.md:16`: "This plan covers the contract-vocabulary area of the outside-team friction log (items 6, 7, 8, 9, 11)". Line 102: "Friction-log items 1 (distribution), 3 and 4 (public build path), and 2, 5, 10 and 12 (guide and reference accuracy, including the batch-independence tolerance) belong to other plans." Lines 109-121 list those as "current understanding, not a committed roadmap". No plan for them exists in `seldon-service:docs/plans/` at main.

| # | Entry | Status | Evidence |
|---|---|---|---|
| 1 | Kit installable only from a checkout | Open | GUIDE:262 still `pip install /path/to/seldon-service/packages/seldon-model-contract`; no contract tags. Plan:102 defers it. |
| 2 | Worker env (`TORCH_COMPILE_DISABLE`) not stated | Open | `TORCH_COMPILE_DISABLE` absent from GUIDE; section 7 (GUIDE:460-466) names only `OMP_NUM_THREADS`, `SELDON_TORCH_THREADS` (pre-existing text). |
| 3 | Image installs seldon_core from private repo | Open | GUIDE:350 `--secret id=gh_token,...`; GUIDE:356-357 "(The `gh_token` secret is for the private `seldon_core` repository ... the build requires it today.)" `app/Dockerfile` unchanged since d1544a67. |
| 4 | "List every dependency" vs image-owned deps | Open | GUIDE:322-324 unchanged: "every dependency your package needs listed in `pyproject.toml`, with the heavy ones (torch and the like) named in your hand-off note". No mention of `SELDON_CORE_REF`. |
| 5 | Stale reference version in example | Open (gap widened) | GUIDE:51 `version = "2.0.0"`; reference is now 2.1.0. |
| 6 | Survey names undefined | Addressed | SPEC:198-207, registry includes `ps1`, `des`, `jwst` with exactly this package's spellings. |
| 7 | No code for an unaccepted requested band | Addressed | SPEC:149 `unsupported_request`; GUIDE: "An operator who enables a head with such a band gets this refusal, not `unknown_band`". |
| 8 | No caveat for over-long curves | Addressed | SPEC:165 `truncated_light_curve` with `n_observations`, `max_points` (the suggested name and detail). |
| 9 | No way to say a scalar's uncertainty is indicative | Addressed (as a head field, not a caveat or payload field) | SPEC:84 `uncertainty_calibrated` on scalar heads. |
| 10 | Reference describe() loads the model | Open | Reference `describe()` still calls `capabilities, _ = runtime.model_description()` (`seldon-service:packages/seldon-reference-model/src/seldon_reference_model/package.py:113`); GUIDE:68-70 advice unchanged. |
| 11 | No place for training range | Addressed (reference shows only a minimum) | SPEC:83 `validated_range`; GUIDE:216-223 says where the numbers come from, citing this package's 1104 days; reference declares only `min_points`. |
| 12 | Batch tolerance tighter than float32 batching | Open | CHECKS:49-50 tolerance unchanged at 1e-4; no guide text on worker CPUs; plan:102 defers it. |

Totals: 5 addressed (6, 7, 8, 9, 11), 0 partial, 7 open (1, 2, 3, 4, 5, 10, 12). Items 9 and 11 are addressed by a different mechanism or less fully than suggested; see notes in the table.

Citations of the friction log or this package in seldon-service:
- `seldon-service:docs/plans/2026-12-16-0719-feat-model-contract-1-1-plan.md:34` "The first package built from outside the service team, `seldon-modular-model` 1.0.0, kept a friction log against contract 1.0 (`docs/contract-package/friction-log.md` in the seldon-modular-model repository). Five of its twelve items share one cause". Also lines 36, 55, 93 ("Each of friction-log items 6, 7, 8, 9 and 11 maps to a requirement that closes it."), 123, 151.
- scimma/seldon-service#44 body: "answers the contract-vocabulary items (6, 7, 8, 9, 11) of the friction log the seldon-modular-model team kept".
- GUIDE:218 cites "The modular package" 1104-day span.
- `gh issue list --state all --limit 50`: no issue cites the friction log or this package (17 issues, all operational). `gh pr list --limit 80`: only #44. Nothing in `seldon-service:docs/solutions/` mentions it.

## 3. Would the unchanged package pass the 1.1 kit? (reasoning from code, not a run)

Declaration source, `packages/seldon-modular-model/src/seldon_modular_model/package.py:97`: `contract_version=CONTRACT_VERSION,` (imported from `seldon_model_contract`, package.py:15). So the declared version follows the installed library: 1.0 under the CI pin, "1.1" under library 1.1 - the case CHANGELOG:204-209 warns about.

Heads declare no 1.1 fields (package.py:99-116: flux_forecast with times and LSST bands, classification, redshift).

Reasoned outcome with library 1.1 installed and the package unchanged (declares "1.1" implicitly):
- registry: accepted pairs come from `bands.py:21-33` (lsst u-y, ztf g r i, ps1 g r i z y, des u-y, roman F062..F213); every pair appears in registry.py:25-30. Default bands are lsst. Likely passes.
- producible: no head sets `producible`, so the loop has nothing to test. Likely passes.
- ranges: no head sets `validated_range`, so `body()` returns None. Likely passes.
- vocabulary: package emits only 1.0 codes (prepare.py:122,128,144,200,234,245,249,254; package.py:185,216). Likely passes.
- Other checks unchanged; batch independence already met by per-object float64 (commit f0f8218).
Conclusion of the reasoning: probably passes unchanged, but only by accident of the constant, and it uses none of 1.1. With the literal "1.0" it would pass as a 1.0 package with the new checks "not applicable".

Code that would meet 1.1 rules if the package adopted the new fields:
- Truncation exists without a caveat: prepare.py:152 `usable.sort(...)` (total order), prepare.py:155-156 `if n_usable > MAX_POINTS: index = np.round(np.linspace(0, n_usable - 1, MAX_POINTS))`. The kit expects `truncated_light_curve` detail `n_observations` equal to its own count of accepted points before truncation; the package's `n_usable` excludes non-finite / over-float32 points (prepare.py:140-141).
- Sparse caveat counts detections: prepare.py:231 `if obj.n_detected < MIN_POINTS:`; SPEC:171 counts "detections and non-detections alike". The kit checks only for a missing caveat, so an extra caveat is not a failure, but the definitions differ.
- Span: prepare.py:242 `span = float(flux.times.max())` relative to `t0` = earliest usable point; prepare.py:247 `if span > TRAINED_SPAN_DAYS:` (1104.0, bands.py:77). SPEC:172 measures from the earliest accepted point.
- Requested unaccepted band: prepare.py:192-202 refuses with `INCOMPATIBLE_CHECKPOINT`, "a requested band is not one this package's checkpoint can forecast". Under 1.1 with `producible` declared, the producible check (CHECKS:555) would require `unsupported_request` for a registered unproducible pair (e.g. a `jwst` band).
- Limits already as constants: bands.py:71 `MIN_POINTS = 8` ("Fewest detections a training light curve had."), bands.py:74 `MAX_POINTS = 256`, bands.py:77 `TRAINED_SPAN_DAYS = 1104.0`. Untrained bands (des, ps1, ztf, roman f146/f213) at bands.py:40-49, relevant to SPEC:85's "still producible".
- Redshift uncertainty already described as indicative in free text: package.py:80 "so treat the uncertainty as indicative."

## 4. How the package pins the contract today

- `packages/seldon-modular-model/pyproject.toml:9` `version = "1.0.0"`; :20 `"seldon-model-contract>=1.0,<2",`; :21 `"seldon_core==1.3.0",`; :14-18 comment: torch and lightning deliberately undeclared, seldon_core from public `skai-institute/seldon` at v1.3.0.
- `.github/workflows/seldon-modular-model.yaml:27` `CONTRACT_REF: "d1544a67808a3d231e96a1f2f809f799569600e8"`; :56 `pip install "seldon-model-contract @ git+https://github.com/scimma/seldon-service@${CONTRACT_REF}#subdirectory=packages/seldon-model-contract"`; :28-32 sets `TORCH_COMPILE_DISABLE: "1"`, `MPLBACKEND: Agg`, `OMP_NUM_THREADS: "1"`, `SELDON_TORCH_THREADS: "1"`; :84 `python -m seldon_model_contract.conformance seldon-modular --max-batch 32`.
- Declared version: package.py:97 `contract_version=CONTRACT_VERSION` (library constant, not a literal).

## 5. Structure of the current friction log

`docs/contract-package/friction-log.md`:
- H1 (line 1): `# Friction log: plugging in a model from outside the service team`
- Intro paragraph (lines 3-9) naming the guide, SPEC.md "(the contract, version 1.0)", the package version, the seldon-service commit, and "Each entry is written so it can be filed as a seldon-service issue."
- Entries as H2 `## N. <one-line finding>` (lines 11, 25, 38, 52, 68, 76, 87, 99, 111, 121, 132, 145), each with four bullets in fixed order:
  `- **Where:**` (guide/contract section or file), `- **Expected:**`, `- **What happened:**`, `- **Suggested fix:**`.
- No status, severity, or date fields; no closing section.
