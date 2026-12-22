# Adversarial review for roof experiments

Use a reversible, local experiment. These are information boundaries for a review. They grant no permission to call a service, delegate, spend money or publish. If independent review is authorised and available, use fresh context and send only the inputs listed for that role. Otherwise do a deliberate second pass, disclose prior exposure and call it **self-review**. A new prompt in the same conversation does not erase the answers.

## Assemble the packet

- The coordinator keeps a private mapping of random case codes to original hashes, orientation, ground resolution, crop transforms, permitted inputs and split. Mix the target with a similar control, a difficult negative and an ambiguous case when available. Remove answer-bearing filenames, notes, model colours, survey layers and identifying paths from the reader's view. Retain untouched native pixels and a registered wider crop. Keep image rights and sharing restrictions intact.
- Keep benchmark labels, human edits, previous scores and future test imagery out of development. An already discussed example can test judgement. Use untouched cases to assess generalisation. An independent reader can review a frozen test prediction after lock. That feedback belongs to the next experiment.
- Freeze the initial read before showing alternatives. For the comparison, randomise A/B order per case, use the same scale and crop, allow “neither” and withhold which is newer. Give both sides the same evidence. If the intervention adds heights or maps, compare within each input regime.

## Reusable briefs

Give each reader **only their brief**. The linked run history and example verdicts belong to the judge.

### Blind reader

> Work from the clean image first, then its wider context. Trace the supported roof perimeter, each visible level and any gaps in source pixels. For a line task mark eave corners, junctions, both endpoints and line type. Identify the pixel evidence for each disputed span and where you interpolated. Mark each uncertain edge with a reason and an alternative. Record the observation that would make you change your mind. Return the geometry, source hash and confidence per feature. Do not look up the model or reference, or save an edit.

### Challenger

> Assume either drawing could be worse than leaving the original alone. Look for the strongest concrete counterexample. Name an edge, corner or node, the observable evidence, the harm, and a reproducible test that distinguishes the two explanations. Inspect unchanged sides too. Check an intact similar roof. Choose A, B, neither or unresolved. Give a reason the apparent winner might be wrong. Keep labels hidden.

### Model reviewer

> Follow one case through the actual inference call. Record candidate geometry, feature order, score and runner-up, all vetoes, fallback and final exported geometry. Find a simpler explanation for the gain. Remove only the proposed layer on validation, replay a hard negative and test missing optional inputs. Try to falsify the claim by checking split overlap, registration, changed labels, cached outputs, review-only changes and metric definitions. Report a concrete reproducible disagreement or the limits of the checks.

### Challenge a search that requires agreement

Before changing a confidence weight, count how many search windows can actually reach each possible destination. Sample the full range of angles and distances at the source resolution. Include diagonals and the outer limit. If a decision requires two starts, locate destinations with fewer than two reachable windows. Then test those directions on the original pixels. Check competing destinations, clipping, nearby similar buildings and whether both ends support the same displacement. Count repeated starts on one photo as a stability check. They provide no independent evidence of building identity or ownership.

Use the directional replay (local `docs/roof-model-loops/eave-alternatives/directions.json`) to exercise the difference. The new starts agree on B11. The original score must remain unchanged. For a successor choose the spacing from its search radius and resolution, then verify on new locations.

### Judge

> Verify the lock and input pairing before opening references. Separate the claims about geometry, roof use and property identity. For every challenge record upheld, refuted or unresolved with an evidence path and consequence. Check the final exported drawing and worst losses, including intact controls. Distinguish an uncertain annotation from a certain model error. Retain both competing explanations if the source cannot settle them. Return a decision, its scope and one next test.

## Challenges to rotate

| A desirable change | Try to make it fail |
| --- | --- |
| Continue an eave behind foliage | Pair a real recess or courtyard with the same visible sides. Trace both returns and check the wider capture. |
| Snap a side to a long colour edge | Try a parallel shadow, gutter or paving seam. Check whether roof material continues to both ends and whether the opposing eaves still give a plausible width. A supported eave on the far side should stay fixed during a local repair. |
| Treat mapped overlap as an incorrect attachment | Start with a correct terrace split, two floors over the same ground and a real bridge over a garden. Check overlap already present before the proposed change. A move can trade one neighbour for another without changing the total area. |
| Accept a perfect survey match | Hide the overlays and mark visible corners first. Check whether the survey and drawing inherited the same offset. Pair a translated roof with a correct roof that has one displaced side. Check the smaller level independently. |
| Add the lower part of a garage | Offer a detached neighbour across a dark gap, a shared driveway and an uncovered terrace. Examine the whole seam and both ends. |
| Follow a shadowed ridge through a chimney | Include a true stop at a gable or height step. Check the far side and measure unsupported length at **both** ends after merging. |
| Recover a small valley | Include abutting gables, a raised step, a skylight and a flat patio. Check the direction of both planes, facing eaves, crossing lines and closed faces. |
| Improve an average | Look for a lost correct line, a newly joined unit, misses traded for longer false lines, falling intact-control accuracy and extra review load. |
| Benefit from another image layer | Compare raw, derived channel only and combined in the same frame. Remove height/map input and verify the old fallback. |

A difference of opinion is a prompt to measure something. If evidence conflicts, retain the safe parent for that case, log the disputed feature and name the smallest useful new observation. Never convert agreement between agents into a human label.

## Garage and patio checks

Ask the reader to answer each question independently. Give each edge a confidence and a reason to disagree.

1. **Is it covered?** Trace a raised lip, fascia, frame or cast shadow. Check for paving texture continuing across the proposed edge, furniture on an open deck or a separate glass span. An open terrace may still sit above an enclosed storey.
2. **Does it meet this roof?** Follow a dark channel beyond both ends of the overlap. At each end record visible ground, a closing edge or hidden in shadow. Inspect the centre for a dip and rise between roofs. Record the drop at the wall separately from the drop beyond the outer edge. A clear map buffer alone proves no contact.
3. **How far does it run?** Locate both returns and the outer lip in source pixels. Check for a partial width, a change of material and overshoot onto paving or garden. Allow “attached, wrong extent” and redraw just the disputed edge. Leave a second span unassigned until checked.
4. **What does the label measure?** Score the surveyed footprint as supplied. Record disagreement about visible roofing, use or ownership separately. A good footprint score cannot establish the use of a shelter.

For **long spans**, sample the full depth from inside the main roof to beyond the proposed lip. Look for a sustained low interval before a second rise. Inspect shadows in the original image and check registration. A distant roof can be missing from the neighbour map. Challenge existing automatic additions too, even if neither version changed them.

Blindly challenge at least one unchanged case as well as proposed changes when possible. Save the original read and the shuffled A/B choices separately. Name which cases, if any, were common to both rounds. A reader given corner coordinates is testing a proposal, not tracing blind.

## If the agent's procedure failed

Use `scripts/ml/harnessing/` with the root `Taskfile.yml`. Run `task harness:demo` for a synthetic offline smoke test. `task harness:cases CLI_ARGS="list"` inspects case availability. `task harness:cycle CLI_ARGS="--domain roof-outline --dry-run"` previews the plan. Check the domain, actual split counts, executor, scope and cost before any authorised model calls.

Only training feedback proposes an instruction change. Compare it repeatedly against the parent on validation via `harness:gate` and inspect `harness:lineage`. Test the admitted version via `harness:confirm`. Only a confirmed and reviewed `harness:promote` patch may reach `addr-roof-tracing`. The offline case server cannot write scenes. A failed executor is an interrupted trial. Resume the same run without recording a model loss. Keep Harness² results distinct from model accuracy.

For Fieldwork, inspect original evidence and bind item, revision and image first. With authority, use `save_agent_review` / `SaveAgentReview` for agent assessments. Keep human status, geometry, overrides and training eligibility unchanged. Review projects refuse ordinary agent saves and deletes. `harness:fieldwork` posting stays a plan by default. Keep proposed corrections separate from reviewed labels.
