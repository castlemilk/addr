# Evidence before adoption

## Measure the limits of a corner repair

Start with the visible eave replay (local `docs/roof-model-loops/2026-12-16-visible-eaves.md`) and review gallery (local `docs/roof-model-loops/visible-eaves/index.html`). Check the offline bundle with `scripts/ml/training/.venv/bin/python -B -m scripts.ml.training.audit_visible_eaves`. Keep the live parent separate from review drafts.

1. Before training, count gaps and excess area separately, beyond the fixed boundary tolerance. Split misses into gap only, excess only, and both. A repair that only adds material cannot remove an existing overrun. For mixed errors first check the camera transform, image date and roof level. Never translate the human marks to improve the score.
2. Read the full eave in the original photo. Compare one straight continuation, two incident sides meeting at a corner and an actual step. Verify an unobstructed shoulder and the direction of the opposite side. Trees are missing evidence. A curved shade sail, an open yard, a true setback or a different roof level can defeat the straight-line assumption.
3. Replay 220 with its neighbouring red roof, 223 beside the driveway, the curved covers at 74 and 75, Sweetland at 250, and the erroneous opposite returns at 0E3EA587. Check the whole footprint and the saved crop independently. A wider fit can improve overlap while losing an accurate corner. Record the largest gap, new excess and any cut as well as overlap.
4. Test intact and damaged copies together on separate geographic groups. Count every unchanged fallback and each invalid simulation. Distinguish score improvements on damaged outlines from evidence under actual canopy. Reserve new physical roofs for independent confirmation.

## Test a roof that runs out of frame

Use the whole roof replay (local `docs/roof-model-loops/2026-12-16-whole-eaves.md`) and interactive comparisons (local `docs/roof-model-loops/whole-eaves/index.html`). For the archived run on the review Mac, run `scripts/ml/training/.venv/bin/python -B -m scripts.ml.training.audit_whole_eaves`. Verify the last decision before starting another fit.

1. Project all four original frame corners to native pixels, including padding. Require an edge that actually runs along a side. An isolated point near a corner is insufficient. Examine an intact long eave against the crop as the negative. Count how many negatives reached the check.
2. Keep the saved outline and the wider proposal in separate layers. Measure additional area inside and outside the photographed frame. A reviewer who only saw a crop could not reject the area outside it. Preserve the original score. Reject any wider draft that consumes a known neighbour, fills a hole, or cuts an existing edge.
3. For repeated views, verify equal pixels in the shared world grid and common target identity. Record one physical roof group. Show the whole site and the separate levels. A high roof linked to a low wing can produce two plausible targets. Record scope before combining photo assessments. Never merge stored records from overlap alone.
4. Compare the unedited input, geometry alone, the image contour and the combined result. Report complete outlines, false additions and cuts, remaining area and overlap. Jitter surviving corners at native resolution, keeping intersections on the real crop line. Score the same valid pairs on clean and disturbed inputs and count invalid cases. Keep building, tile and image exclusions explicit.
5. Check inside corners, drives, shade sails, side wings, seasonal changes and tree shadows on every harmful projection. Turn overlays off, follow the visible eaves, then compare with survey. Keep disagreements in the score. Save the image digest, affected edge, confidence and reason for review. Do a second pass over the new traces themselves. Use 218 as a reminder to check the small upper hip.
6. Reserve fresh local examples for the decision. After all archive groups have been inspected, use them for replay only. Do not use the review traces or any held-out corrections as new training targets.

## Choose the comparison

Use one definition of a match for both sides and name its implementation. Pin the same building, raw photo hash, crop transform, starting geometry, neighbouring context, labels and eligibility. If an input intentionally differs, report that as a separate comparison. Preserve every attempted case, including abstentions and unchanged roofs.

- **Fit / validation / test.** Reserve geographic or building groups before looking at outcomes. Use training-only normalisation and augmentation. Calibrate on validation. Lock the inference code, input manifest, thresholds, model digests and predictions before the judge opens test labels. Exclude the same structures under other identifiers, shared roofs, address variants and overlapping imagery. Persist the split intersections and the signed-off exposure history. When a test informs a change it becomes replay. Reserve new groups for the next claim.
- **Evidence quality.** Keep reviewed human edits, surveys, simulated omissions, unaltered controls and agent hypotheses distinct. Only fully marked features support false-positive counts. Use unknown for unreviewed areas. In Mooroolbark use the approved Vicmap training imagery and keep Google imagery for review only. Human review and training eligibility follow the repository's export rules. A held-out edit stays out of training.
- **Input regimes.** Separate RGB only, RGB plus maps, and height-assisted runs. Split simulated errors from failures on unaltered aerials. A Swiss height-assisted result gives no measured Australian RGB improvement. If an input is unavailable, identify the missing comparison and retain any old score as archived.
- **Production equivalence.** Compare the final geometry after the same inference route used by the app. Score automatic output, draft suggestions and review questions separately. Report unique buildings and trial counts. Use paired uncertainty grouped by independent buildings or tiles when drawing population conclusions. State how many cases actually changed.

| Task | Paired measures | Inspect even if the average rises |
| --- | --- | --- |
| Footprint, corner or wing | Missed parts, new false cuts or additions, missing and excess m², footprint IoU, boundary error | Each lost corner, intact drift, holes, neighbouring area, correct roof level |
| Ridges, valleys, hips | By type, one-to-one matches, full spans, misses, false lines, union of covered reference metres / labelled metres, unsupported metres | Each endpoint gap and overshoot, duplicate or short parallel line, broken junction |
| Junctions and faces | Matched nodes and degree, endpoint errors, correctly closed faces, gaps, overlaps | Missing return, crossing or sliver, spurious division on a flat plane |
| Cover or unit attribution | Confusion by class, false joins, correct abstentions and human queue size | Wrong building or shop, conflicting lot, real canopy or open terrace mistaken for a roof |

For line coverage, project accepted spans onto the same reference and count a covered interval only once. For outlines use intersection area divided by union area in a shared frame. State whether the mean is per property, per trial or area weighted. Use `scripts/ml/paired_compare.py` for paired scene estimates and `scripts/ml/training/edit_diff.py` for same-revision local edit agreement when applicable.

## Check photo alignment separately from survey overlap

Before accepting a strong polygon score, compare the original RGB with both the prediction and the reference, including unchanged controls. An identical pair can share a displacement. Check the grid, opposite eaves, each return and any distinct roof levels. Record whole-roof shifts, one-sided errors, weak evidence and neighbour conflicts separately. Recheck uncertain registration fallbacks. Keep the scoring geometry fixed. Treat a disputed reference as a review case before any training reuse.

Reproduce DD972CD7 and the shadow counterexample (local `docs/roof-model-loops/2026-12-15-photo-alignment.md`) with `scripts.ml.training.check_photo_alignment` and `scripts.ml.training.validate_photo_alignment`. Show survey overlap and photo warnings together. Count flags, corrected gaps and unnecessary moves separately on shifted, single-edge and unmodified examples. Compare against independently traced corners on new buildings before adopting automatic corrections. Never score a suggested move against a reference shifted by that same move.

### Inspect the whole scene yourself

Do the visual pass even when an independent reader agreed. Record what you saw separately from their answer. Start with the unmarked aerial and wider context. Open the actual output at phone and desktop widths after scoring. For each reported roof inspect both ends of the affected side, an untouched opposite side and the closest roof across any dark strip. A crop that hides a corner cannot resolve it.

1. Project each ring back to the image on which the edit was made. Verify the photo hash, axis order, scale, crop origin, padding and pixel centres. Flag long runs on the frame boundary. Reopen a wider capture before calling one a real eave. An incomplete human edit can be an accurate record of a clipped view. Retain it for the fixed comparison and record the visible extent separately.
2. Check whether the earlier, proposed and human lines are all displaced together. Match fixed roof fittings or corners away from the questioned edge. Use at least three distributed features when available, then measure residuals at two unused points. Compare nearby roofs from the same capture. If these disagree, leave the alignment uncertain. Never transfer a shift across roof heights without checking. A translation for inspection moves only the background. Do not use review-only imagery to fit a model.
3. At each end, follow the fascia around the turn and check whether a dark stripe continues past it. Test both corresponding corners and the opposite eave at the **same** registration. When estimating the frame from the perimeter, exclude the proposed side and trim the affected returns. Reapply the registration quality checks to the new estimate. If it is unstable or the ends conflict, keep a draft. Protect genuine openings and separate roof levels.
4. Look for residual shape errors such as a diagonal across a driveway even if registration improved. Recheck new losses, old false cuts, held positives and an unchanged high-overlap control. A blind read may establish a visible edge without establishing roof ownership or height. Save an open trace when one end is hidden.
5. Name the first stage that failed for every remaining miss. Propose one change that can reach those cases, the lookalike it must preserve and a test that would reject it. If most never had a candidate, investigate proposals before lowering a confidence threshold.

Run the [frame preflight](../scripts/review_frames.py) against paired, locked review exports. The outline list needs `code`, raw photo `sha`, `g` in metres per pixel and `ring` in native pixels. Key the registration table by the same code. Include the matching `sha`, original photo digest `source`, source `size`, 2 × 3 source-to-native `transform`, estimated displacement `px` and fit `status`. The script checks pairing and identifies possible truncations, uncertain fits, large offsets and conflicting neighbours. Validate files against their digests during export. A warning prompts inspection and gives no automatic credit.

For the Cambridge review (local `docs/roof-model-loops/2026-12-16-eave-fascia.md`), the 35 cm threshold is the existing comparison tolerance. Use `--common-grid` only if every `origin` is the upper left of the native chip in one world pixel grid. This also finds overlapping exterior rings from different captures. Check the actual layers and holes before grouping them for evaluation. A spatial overlap alone does not establish ownership.

```sh
folder=docs/roof-model-loops/eave-fascia
scripts/ml/training/.venv/bin/python -B .opencode/skills/addr-roof-model-loop/scripts/review_frames.py \
  "$folder/outlines.json" "$folder/registration.json" --common-grid
```

Inspect 312 for a shared image offset, 224 for a shape error, 221 for a cropped source and 91 for a control. The comparison (local `docs/roof-model-loops/eave-fascia/index.html`) includes the protected original and an optional overlay. Keep reviewed drawings and automatic scores separate.

### Catch a good total hiding a broken roof

1. Compare the submitted outline, the earlier suggestion and the trial on the **same pixels**. Make a second pass along the far ends of a long roof. Test a single translation against sliding a side. Require support at the actual destination on opposing eaves. A dark parallel line across ground or a second level can look like a strong roof edge.
2. If a trace spans adjoining mapped roofs, report the amount on the other record. Retain the full score and show a separate same-footprint comparison. Inspect the shared edge before using either shape for training. Keep unresolved reads in the workload count. Count existing overlap even on a supported drawing. Union other records once. Check newly occupied mapped area before subtracting any area relinquished elsewhere. Missing neighbours leave this check unanswered.
3. Test unmodified traces, translations in four directions, and each side independently moved in and out. Pair by building **and perturbation**. Report earlier successes lost, any new damage to intact controls and changes in distance even within tolerance. For a held proposal score the unchanged drawing. Preserve the earlier alternative for review.

4. Key each drawing by cohort, building ID, layer and submission index. The same photo can contain an intact control and a damaged copy. Count both trials and report unique buildings too. Inspect several units that overlap one larger record together, preserving unit boundaries and holding linked imagery in the same split.

Replay the two rounds of eave checks (local `docs/roof-model-loops/2026-12-15-eave-evidence.md`) from the repository root. Use the ML training environment for the first three commands. The last command works offline with the saved reports.

```sh
python -B -m scripts.ml.training.score_eave_evidence
python -B -m scripts.ml.training.confirm_eave_evidence
python -B -m scripts.ml.training.show_eave_evidence
python3 -B .opencode/skills/addr-roof-model-loop/scripts/audit_eaves.py docs/roof-model-loops/eave-evidence/confirm/report.json
```

The [paired audit](../scripts/audit_eaves.py) uses this report's 35 cm tolerance. `--require-clear` exits nonzero for a worse source drawing, newly damaged intact control, lost whole-roof fix or more than 0.01 m² added over mapped neighbours. The saved trial deliberately returns **hold**. Review individual side losses too. A clean audit still needs an independent evaluation. Start a new successor in unused paths and check for name collisions, including untracked source files, before writing anything.

### Find errors hidden by a high overlap

1. Reserve a fixed sample before inspecting outputs. Separately reserve a challenge group from assessors that disagree, including the cases where only one offers a move. Ask for independent corners and the weakest edge. Preserve unresolved cases with explicit reasons. A shift is a proposal in photo space. Keep the original survey and photo transform.
2. Compare the input, earlier optical check, last trial, simple rule and learned selection. Count the unique **original photos** on which the last two produce different geometry. Give a trained layer credit only for a measured gain over the simple rule. Compare hidden alternatives with a fixed reference after locking. Separate proposals missing altogether from good ones blocked by selection.
3. Inspect high-overlap cases with a bad local gap, even when both assessors agree. In the small eave study (local `docs/roof-model-loops/2026-12-15-eave-alternatives.md`), the replay uses at least 90% overlap and over 35 cm maximum boundary distance. Keep the units, image resolution and per-edge uncertainty visible. A per-image tolerance must be decided ahead of scoring.
4. If one edge moves, inspect the opposite eave and the short returns at both ends. Opposite signed offsets and an unchanged width suggest a translation. Compare a full shift with stretching one side. For a competing large shift check search-window coverage, a repeated roof in a row of units and a mapped conflict. Several searches of one image are still one source. Treat a new diagnostic found after seeing the results as a separate hypothesis. Do not add it to frozen gains.
5. Check each direction and distance for intact inputs, cuts, extensions and translations. Review all newly changed low-confidence cases, including those without labels. Veto a disputed scope, crossing or new loss on a protected case. Keep failed proposals visible. Do not substitute a grade inferred from the selector.

The [offline check](../scripts/challenge_eaves.py) verifies the frozen report, drawings, weights, reader marks and complete trial matrix. Run from the repository root. Use the SHA from the recorded decision. Recomputing a pin from suspect files defeats the check.

```sh
python3 -B .opencode/skills/addr-roof-model-loop/scripts/challenge_eaves.py \
  docs/roof-model-loops/eave-alternatives \
  --report-sha 609d7659c4db3dcca5d22122d9629b613408309b10ed244c92ff510fd0f308d7
```

Expected decision is **hold**. Use `--require-clear` to fail a promotion check. The check flags lost validation controls and lost repairs in any direction, even when aggregate results improve. A missing file or bad signature invalidates the comparison. When replaying the image scorer use `scripts.ml.training.replay_eave_alternatives` to handle the older unresolved null geometry. Preserve its status as unresolved. Never interpret an empty trace as an accurate empty detection.

Open the local review (local `docs/roof-model-loops/eave-alternatives/index.html`). Inspect the raw aerial first. Filter by **New roofs · High overlap with a gap**, then use **Mark largest gap in yellow**. Locate the measured pair of points on both drawings. Verify that the mark spans the actual reported distance in source pixels and check which edge the reader was least sure about. Overlay the independent trace last. A disagreement locates a question, it does not identify which drawing is correct. Check B26 for a good skipped option, B11 for a shift with weak confirmation and 423A921D-11 for the cost of blocking a similar-looking shadow. Include the adverse example in the next visual review.

## Decide and hand off

1. **Invalid evidence** means stop scoring. Resolve stale sources, split overlap, changed labels, corrupt weights or mismatched case counts. Preserve the failed attempt.
2. **Reject** a change that violates a predeclared safety constraint, such as joining a neighbour or mutating a protected edit. Keep the parent. Preserve the smallest reproducer.
3. **Hold** if the gain appears only in ranking, replay, simulation or drafts, results are inconclusive, key cohorts are absent, or losses exceed the agreed review budget. State what observation would resolve it. Compare the simpler variant.
4. **Ready for review** requires the agreed outcome on untouched cases and the protected checks, with the expected input regime, reproducible reload and no unresolved veto. Record the scope. No result here publishes or authorises a release.

Prioritise the next change by how many independent roofs fail at the same first stage, the severity and whether evidence can resolve it. Sample both missed cases and high-confidence errors. Add new, independently reviewed examples from other roofs to development under a versioned manifest. Preserve known failures as tests. Amend the process when a reproducible failure exposes a missing check. Verify it on a case it must catch and one it must allow.

## Worked judge replay

From the repository root, with the local Swiss cache available, run the [read-only replay](../scripts/replay_edges.py). This example is for **after** the blind pass. It imports `scripts.ml.training.check_surface_edges` to locate the archive, verifies its chain of locks, rechecks split identities, rescores the locked drawings against surveys and compares the saved CSV and cohort metrics. It does not run new inference. If the archive is unavailable, use the small tests below and report the replay as unverified.

```sh
skill=.opencode/skills/addr-roof-model-loop
py=scripts/ml/training/.venv/bin/python
"$py" -B "$skill/scripts/replay_edges.py" \
  --improve 39D2EB5D --unchanged E4E996D0 --question BEB17CBA
"$py" -B -m unittest discover -s "$skill/scripts" -p 'test_*.py'
```

Compare the output with the original decision, three challenge images and next experiment (local `docs/roof-model-loops/2026-12-15-surface-edges.md`). In this archive `score_lower_sections.measure` requires at least 65% recall of the omitted area and 65% precision of the addition. False additions include both intact and omission trials. The mean overlap and excess area in the replay table cover omissions only. Each omission also has an intact trial. The historical `fresh` group is replay today.

For a successor, follow the separation in `scripts/ml/training/{reserve,baseline,collect,train,check,audit}_surface_edges.py` using a **new** version and output directory. Reuse its native scorer and compare its own lock, predictions and cohorts. Keep the historical driver pinned. Never rerun the archived freeze or edit an old lock to accept different code.

## Garage and patio replay

After blind review, use the attachment experiment (local `docs/roof-model-loops/2026-12-15-cover-contact.md`) to exercise a failed adoption check. With the original Swiss cache, run from the repository root.

```sh
py=scripts/ml/training/.venv/bin/python
"$py" -B -m scripts.ml.training.audit_cover_contact
"$py" -B -m scripts.ml.training.audit_cover_contact --require-improvement corroborated
```

The first command verifies the frozen inputs, scorer, predictions, split, per-case CSV and summaries. The second must exit nonzero **after** reporting no fresh gain and a new replay false addition. A missing cache or mismatched lock is an invalid replay. Neither command retrains. Use `preview_cover_contact.propose` for optional local previews. It validates the grid origin and spacing before entering the older height code. Explicitly pass the origin even for an aligned zero offset.

Count omitted sections with no proposal, only wrong shapes, a blocked match and a match that reached the score threshold separately. If no viable case reaches the learned choice, investigate geometry or the earlier check first. Include one unchanged false addition in visual review, especially when recorded neighbour intersections are zero. Treat all the roofs from this run as replay going forward.
