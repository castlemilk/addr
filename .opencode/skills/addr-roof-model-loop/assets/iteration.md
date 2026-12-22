# Roof model experiment · [run ID]

Record decisions beside the experiment report. Keep this record with the coordinator and judge. Send the blind reader only the anonymised inputs and their brief.

## Before looking at results

- **Reach** — misses by first failed stage, largest missing areas, recoveries possible at this stage, reason for choosing it over an earlier one.
- **Storage and extent** — resolved repo links, raw tile availability, verified parent, full context and original review bounds, repeated views of one roof.

- **Purpose and owner** — intended user, recurring error, original request or evidence path, decision this run should change.
- **Parent** — active version, previous decision and report, inference entry point, code and model hashes, data and cache signatures. Mark any unavailable history.
- **Target and control** — case IDs, revision, image and wider crop hashes, resolution, expected behaviour, falsifier, one protected negative and one uncertain case.
- **Diagnosis** — first wrong stage, small reproduction, competing explanation, cheapest useful comparison.
- **Data** — input regime, authority and eligibility, train / validation / untouched / replay manifests, excluded overlaps by roof, tile and photo. Include any prior exposure.
- **Decision rule** — primary metric, match definition and denominator, minimum useful gain, tolerable losses, absolute vetoes, review budget, time or trial limit.
- **Planned change** — one component, parameters and allowed bounds, expected direction on probes, frozen components, negative controls and fallback. Specify the rollback command or selector.

## Evidence log

| Stage | Command or source, digest and observed result |
| --- | --- |
| Guard and parent reproduction | |
| Blind packet, reader independence and sealed response | |
| Missing area inside the photo and beyond the frame, units sharing one roof | |
| Geometry alone, image alone, complete pipeline and noisy paired replay | |
| Long-edge negatives reaching the check, changes to intact inputs | |
| Fit and validation, seed and competing variants | |
| Candidate, changed parameters and clean reload | |
| Parent and candidate prediction lock before labels | |
| Scoring and final output parity | |
| Missing inputs, negative control, rollback and final guard | |

| Challenge and case | Strongest objection | Test and evidence | Judge verdict and action |
| --- | --- | --- | --- |
| | | | |

For a disputed lower section, record one line per seam. Use unknown where evidence runs out.

| Case / reader exposure | Cover evidence | Near end / centre / far end | Outer lip and returns in pixels | Wall / outside drop in m | Survey scope and conflicting evidence |
| --- | --- | --- | --- | --- | --- |
| | | | | | |

## Paired results

Record your visual pass even when a second reader supplied a trace. Link the unmarked view, the final comparison and the independent evidence separately.

| Roof and capture | Both ends and opposite edge | Neighbour or cropped side | Unused landmark error before → after | Residual shape error | Automatic result, draft and next test |
| --- | --- | --- | --- | --- | --- |
| | | | | | |

For an outline change, record the original capture and resolution, source registration and any fallback. Compare the full footprint and the affected level separately. Include one high-overlap disagreement and one genuinely aligned control when available.

| Roof / level | Survey overlap | Aerial evidence at both ends and opposite eave | Proposed shift or edge change | Largest gap before → after and trace source | Keep, review or correct |
| --- | --- | --- | --- | --- | --- |
| | | | | | |

Record one row per cohort, source and output type. Use before → after and units. Replace columns for line, face or identity tasks. State the uncertainty and number of changed cases.

| Cohort and input | Buildings / trials | Misses | False additions | IoU | Missing / excess m² | Joins | New questions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| | | | | | | | |

- [ ] Count unique roofs behind rare positives and perturbations. List hard negatives and excluded neighbours. Does calibration depend on a single success?
- [ ] Split omissions with no proposals from those with only wrong shapes. For viable proposals name the first blocking check and how many reach the learned score.
- [ ] Compare automatic geometry, drafts and unanswered questions. Count new false additions on intact controls separately from actual intersections with mapped buildings.
- [ ] Check missing and invalid registration before any height lookup. Compare the fallback against the same unassisted parent.
- [ ] Separate warnings from real repairs. Test whole-building shifts, inward cuts, outward extensions and unchanged traces. Report false moves, unresolved cases and the worst loss on unaltered images. Keep the reference fixed.
- [ ] Pair successes lost and gained by roof and direction. Keep the previous alternative when a new check abstains. Flag different roof levels or adjoining records and report both the full comparison and the same-footprint subset.
- [ ] Record the number of measured originals, unscored moves and drawings the learned model actually changed relative to a simple rule. Keep a separate list of high-overlap outlines with large corner gaps and any missed whole-roof shifts. Record how many previously correct inputs moved, even if better estimates replaced them elsewhere.
- [ ] Confirm the rejection path on a known harmful example and the success path on a supported one. Preserve both after reload.

- **Inspect** — target, unchanged control, worst loss, new harm hidden by aggregate gains, disputed reference, original and overlay paths.
- **Explain** — no matching candidate, wrong rank, veto, postprocessing loss, review-only. Account for each residual miss once. State which component earned the gain.
- **Decide** — invalid, reject, hold or ready for review. State what stayed active, what was verified and what remains uncertain.
- **Resume** — next falsifiable change, exact files and command, new training examples needed, protected replays, next untouched cohort, stop condition. Preserve any outlier as a regression test without copying the answer into inference.
