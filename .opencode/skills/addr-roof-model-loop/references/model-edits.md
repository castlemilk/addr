# Find the cause and choose the edit

## Locate one failure

Start with the inference caller, model card, input signature and the saved prediction that the user actually viewed. Check whether the UI is showing a human edit, a model layer, a review draft or stale cached geometry. Follow a stable case ID from source through the final exported drawing. Log the **first** divergence and any later vetoes. Change one mechanism at a time.

| First divergence | Test on development data | Intervention to try |
| --- | --- | --- |
| Whole building displaced | Compare several exposed corners and surrounding roads in the original and wider capture. Verify metres per pixel, orientation, tile y direction, crop origin, parallax and registration residuals. | Fix the transform at the producer. Remeasure every layer in the original frame. Never shift the reference to maximise a score. |
| Outline follows a tree or shadow | Look at both visible ends of the eave, material and colour changes, parallel returns, roof-level breaks and neighbouring gaps. | Predict the hidden continuation with an uncertainty flag. Compare a straight run, a supported notch and an angled eave. Keep a real patio step. |
| Correct line or part absent from the candidates | Measure the best available candidate against development labels. Count omissions with no match separately. | Repair proposal geometry, crop extent or routing first. A ranker cannot select a missing branch. |
| Good option loses or is rejected | Record rank, score margin, threshold, veto, merge, fallback and which component emitted the final drawing. | Compare a ranker edit with recalibration or a narrower decision change. Keep clearance, authorship and evidence checks. |
| Correct internal geometry lost | Recompute using the corrected footprint and the same imagery. Compare pre-merge and post-merge endpoints. | Fit shared junctions and both ends jointly. Recheck duplicate, crossing, dangling and overextended lines after simplification. Keep saved user lines bound to their original outline. |
| A visible section is assigned to the wrong building | Test contact along the full join, both short returns, a real gap, height continuity and adjacent buildings. | Separate footprint, roof level, cover type and ownership outputs. Use a review question when the section is credible and attachment is unresolved. |

### Geometry and image checks

- Inspect original RGB at native scale and a registered wider view. Lock the crop transform. A larger display or filter does not add an observation. Verify enhanced edges on the raw pixels.
- For OCR-style preprocessing, measure narrow strips perpendicular to each candidate edge in its own orientation. Compare unfiltered colour and texture with local log illumination, bright top-hat rims and dark black-hat channels. Sample multiple cross-sections including the ends. Compare a one-sided shadow with a persistent gap darker than both surfaces. Verify a proposed slope against independent height gradients where available. Keep transforms invertible back to source coordinates. Never train from generative sharpening.
- Start with auxiliary features. The project recorded a full-frame CLAHE detector regression in `scripts/ml/clahe_detector_experiment.py` and the `addr-3d` notes. Test raw, new cue, geometry-only and combined variants separately. Show which changed actual outputs.
- Route each surface as pitched, low-slope, mixed or uncertain. A flat square can be one face. On pitched wings intersect supported planes, use concave eave corners and shared junctions, and test short valley pairs. A raised step or two abutting gables may have no valley. Bridge obstructions only with coherent continuation. Preserve the true stop. Check face coverage, topology and line length together.

## Editing a model

1. **Identify the parameter.** Trace the live loader to the file, version, feature order, units, normalisation, score direction and selected class. Record the parent hash from its trusted card or earlier sealed manifest. Capture raw scores, alternatives and final actions for a positive, a hard negative and a missing-input case.
2. **Declare the intervention before fitting.** State the hypothesised direction on each probe, magnitude and scope limits, train groups, calibration procedure, negative examples, loss and rollback. Check a simpler alternative. Split features, sampling, scoring, threshold and postprocessing into independent comparisons. Use only training evidence for gradients and hard-negative mining.
3. **Write a new version.** Use a separate run directory, new model and separate registration. Keep parent code, arrays, normalisation and lock files intact. Keep an exact diff or deterministic fitting command, seed, source hashes, dependency versions and calibration table. Avoid address keys, per-test exceptions or copied human geometry.
4. **Exercise the real path.** Reload both versions in separate clean processes using the intended model loader. Check numeric parity with the fitted estimator, then compare candidates, scores and final geometry. Test stale signatures, missing auxiliary inputs and disabled-layer fallback. A changed score that never reaches the output gives no demonstrated drawing gain.
5. **Rollback rehearsal.** Select the pinned parent in isolation, invalidate only experiment-local caches by changing their signature, and reproduce its outputs. If parity fails, investigate before comparing models. No need to replace deployed files to run a trial.

### Choose the right kind of change

- **Neural or linear output.** Prefer a regularised refit of the responsible class on separate roofs with competing classes, other layers and scale frozen. The existing valley example `scripts/ml/training/edit_valley_weights.py` adjusts `w2[:, 1]` and `b2[1]` and fits photo and height terms. Inspect `scripts/ml/roof_valley_weights.py` and `scripts/ml/training/score_valley_weights.py` for feature order and calibration. Treat those versioned output paths as historical.
- **Small direct edit.** Edit a copy with explicit tensor name, index, old value, new value and rationale from training probes. Measure change against the parent and an unedited control. Test the reverse edit. Use the read-only check below before measuring behaviour.
- **Tree ensembles.** Refit the ensemble with a declared target, sample weights and seed. Recalibrate on validation. Use the export parity pattern in `scripts/ml/training/train_surface_edges.py`. Node indices depend on the fit. Editing a tree array in place risks silently changing the route for many roofs.
- **Decision logic.** A new threshold, filter, geometry prior, crop or fallback is a policy or pipeline change. Name it explicitly. If it produces all the improvement, keep it as a comparator and avoid claiming a benefit from new weights.

### Check an isolated numeric edit

For two same-schema numeric NPZ files, use [check_weights.py](../scripts/check_weights.py). Define `parent`, `candidate` and `registered_sha` from the experiment record. This example permits changes in output column 1 and its bias. The example limits are illustrative. Choose limits on development evidence **before** creating the candidate.

```sh
skill=.opencode/skills/addr-roof-model-loop
scripts/ml/training/.venv/bin/python "$skill/scripts/check_weights.py" \
  "$parent" "$candidate" --parent-sha "$registered_sha" \
  --allow 'w2@1:32:0.05' --allow 'b2@1:1:0.01'
```

Each budget is `array[@last-axis-index]:maximum-count:maximum-absolute-delta`. All unlisted arrays and all non-floating arrays stay fixed. The check rejects a changed parent, altered schema, non-finite values, changed protected outputs, excessive changes and numerical no-ops. It reports both file hashes and the largest movement per changed array. Inspect the full edit recipe for intended signs and indices. This check cannot establish feature meaning, training provenance or accuracy. For a new architecture or tree refit, use the model-specific exporter, schema and inference tests instead.
