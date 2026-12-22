---
name: addr-roof-model-loop
description: Improve or challenge addr roof models across properties. Use for aerial and survey disagreements, recurring outline, roof level, ridge, valley or attachment errors, weight edits, training, adversarial review and paired regression tests. Use addr-roof-tracing for a single polygon correction.
---

# Roof model improvement loop

Help the next reviewer decide whether a change generalises. A useful result can be a smaller fix, a disproof or a better labelled challenge. Preserve the working baseline throughout.

## Start or resume

Run `python3 -B -m scripts.ml.roof_storage --require data/training --require data/scenes` for a local training run. Bulk inputs and selected older runs use links to `/Volumes/gamma-systems-1/addr`. Keep repo-relative paths in the code. Check [active storage and optional tiles](../../../docs/data-and-models.md#roof-inputs) and verify the actual parent hashes after a move. If a link is dangling, restore access before using it. Keep working on verified subsets.

**Measure the ceiling before another pass.** Count all misses, the number the proposed change could reach and the largest missing areas. When the proposed fix can only move a few decisions, find the earlier stage that excluded the rest. Inspect a whole building and its neighbours beyond the original crop. Use a wider view to test whether the crop, a tree or a real setback explains the edge. Group repeat views by physical roof. Compare the original scoring window with the complete visible roof separately. A crop boundary cannot establish an eave. Report independent evidence, artificial damage tests and unchanged real roofs separately.

Work from the addr repository root. Read `AGENTS.md` and `.opencode/skills/addr-3d/SKILL.md`. Load `addr-roof-tracing` for boundary work and `addr-commercial-roof-review` for shared roofs and units. Follow the most recent user correction back to its original pixels and the actual inference entry point.

1. For “keep going”, open the latest relevant [run record](../../../docs/roof-model-loops/) and follow its links to the decision, unresolved cases and locked parent. Distinguish the last trial from the version actually in use. Check the recorded digests and what data is available. If history is missing, state which comparison can still be made. Run `task eyes:guard` before and after checkpoints. Investigate a failure without resetting the baseline.
2. Pick one recurring failure and a lookalike that should stay unchanged. State the expected geometry, harm to avoid and what would disprove the idea. For a new run copy [the template](assets/iteration.md) to a unique `docs/roof-model-loops/YYYY-MM-DD-<run-id>.md` and link the report. Keep scratch in `.run/roof-model-loop/<run-id>/`. Resume an existing unsealed run only if its signatures match. Link to the parent when starting a successor.
3. Identify the first wrong stage using [model diagnosis and editing](references/model-edits.md). Reproduce the small case before changing code. If the defect is a display transform, missing evidence or ambiguous reference, address that first. A new training run needs a learnable error.
4. For footprint and attachment work, [check the aerial independently of survey overlap](references/evaluation.md#check-photo-alignment-separately-from-survey-overlap). Include unchanged drawings and exact matches. A displaced input can survive a successful repair. Show the original, submitted drawing and proposal in the same frame. Keep disputed examples visible and out of automatic reuse.
5. For small gaps, [audit both ends and look for a missed whole-roof shift](references/evaluation.md#find-errors-hidden-by-a-high-overlap). Start with a clean sample and a separate disagreement sample. Give the blind reader [just the photo brief](references/eave-reader.md) and anonymous source crops. Inspect every changed but unscored case. Check what the learned layer added over the simplest rule on the same original photos.
6. For a visual outline complaint, [run the photo checks and inspect the results yourself](references/evaluation.md#inspect-the-whole-scene-yourself) before asking the user to find another example. Include each adjoining roof in the reported view, even when it scored well or never reached the model. Record one failure outside the highlighted crop or explain what you checked and found clear.

## Run one bounded experiment

For missing ends, [test the capture limit, side directions and control roofs](references/evaluation.md#test-a-roof-that-runs-out-of-frame). A large synthetic gain on clean corners needs the same comparison on noisy inputs and unchanged local photos. Count withheld changes separately.

- Reserve disjoint fit, calibration and untouched evaluation groups **before** looking at evaluation outcomes. Keep crops, neighbouring units on one roof, repeated flights, intact controls and perturbed versions together. Check building identity, location, tile and image hashes. Record exclusions. A named failure or inspected test is replay from then on.
- Use [the challenge protocol](references/challenge.md) to separate a blind read, an attempt to defeat the proposed change and a reference-based judgment. Keep references and earlier conclusions away from the blind reader. Record whether the review was independent.
- For garages and patios, [test coverage, contact and extent separately](references/challenge.md#garage-and-patio-checks). Before changing confidence weights, count how many missed examples have a usable shape and actually reach the decision being trained.
- Change the smallest responsible stage on separate development roofs. Keep a no-change baseline, a cheaper alternative and a way to turn the experiment off. Refit or edit a named weight only when the evidence reaches that decision. Compare components separately on validation.
- Lock both predictions, inputs, model and scoring rules before opening held-out labels. Evaluate the **final inference output** including fallback, suppression and review routing. Use [the evaluation guide](references/evaluation.md) for denominators, per-case vetoes and an executable archived replay.
- Inspect changed geometry and the worst losses at native scale. Record the outcome for each challenge. A skipped draft, unverified use label or agent suggestion earns no automatic recovery credit.
- Open the actual comparison you intend to share. Toggle the lines off and the final output on. If an image moved between columns, show the raw view too. List what the shift explains, what shape error survives, and which stage should change next.

## Close the loop

Report paired numbers by cohort and input type, the worst regression, an unchanged negative, remaining misses by stage and what would change the decision. Give the next agent one falsifiable experiment with a source path and an untouched evaluation plan. Preserve failed trials and turn confirmed failures into named replay tests. New annotations need source, revision, reviewer authority, uncertainty and split history. Keep evaluation cases out of fitting.

**Stop or hold** when a guard fails, labels leak, verification fails, evidence is too weak, the agreed budget runs out or the only next action is retuning on the test. A clean replay alone cannot justify adoption. A successful candidate is ready for review. Changing live weights, publishing, sending data elsewhere or altering Fieldwork needs its own authority. Keep human edits and statuses intact.

If the defect is in the **tracing agent**, use the existing Harness² process in [the challenge protocol](references/challenge.md). Never change the tracing skill through a model experiment.
