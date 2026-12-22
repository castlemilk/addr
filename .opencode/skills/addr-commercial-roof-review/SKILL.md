---
name: addr-commercial-roof-review
description: Review shared commercial roofs, match Mooroolbark shop and unit addresses to ground lots, correct flagged Fieldwork proposals using aerial photographs, measure before-and-after agreement, and return unresolved boundaries to a human reviewer. Use when the user questions a commercial roof outline, its image quality, a shared tenancy, or asks to extend the addr review loop.
---

# Shared commercial roof review

Work from the addr repository root. Use the project’s addr-3d and addr-roof-tracing instructions for frames, original imagery and boundary inspection. The correction command currently reads the Mooroolbark register. For another suburb, first provide its equivalent register and validate its source links, extents and address formatting.

## Identify the question and freeze the parent

Distinguish the visible outside roof, the roof-covered part of one registered ground lot and the occupied tenancy. A shop behind another shop may have its own address under the same continuous sheet. A line following a land parcel may stop inside a visible canopy. Record which object the user expects and which object the proposal represents.

Choose a fresh run directory. From the selected queue, fetch the latest overall assessment by the named reviewer. Retain the actual hosted item and all its annotations, target IDs, revision, crop digest, original image digest and model signature. Preserve human decisions. If the source image, review subject, property or human status changes, open the new evidence before creating a correction.

```sh
py=scripts/ml/.venv/bin/python
run=.run/my-mooroolbark-review
"$py" -m scripts.ml.commercial_outline_corrections snapshot --run "$run" --tag mooroolbark-commercial-roofs --reviewer codex
```

The command above selects the original commercial batch. For a later round, copy the new batch tag from its hosted items or manifest. Select the current successor as parent after it receives a flag.

## Prepare the registered photographs

Run `python3 -B -m scripts.ml.roof_storage` to check the repo links on `gamma-systems-1`. The [raw tile archive](../../../docs/data-and-models.md#roof-inputs) may be on a different drive. Record the root used or that the review was native only.

The local helper reconstructs the original PNG to the hosted checksum, writes every target ring in full-scene pixel coordinates and checks each available finer capture. Supply the site’s existing private tile archive when available. Snapshots live in `originals/<pfi>.png` and `originals/<pfi>.json`. `imagery-check.json` records coverage, registration and the byte digests. The files are review evidence. Keep any new training use within the imagery licence.

```sh
workflow=.opencode/skills/addr-commercial-roof-review/scripts
if archive=$("$py" -B -m scripts.ml.roof_storage --tile-root); then
  PYTHONPATH=. "$py" "$workflow/prepare_imagery.py" --run "$run" --archive "$archive"
else
  PYTHONPATH=. "$py" "$workflow/prepare_imagery.py" --run "$run" --original-only
fi
```

Use `--original-only` for a native-only comparison, `--pfi` for a single address, and `--out` for replaying a frozen run. To inspect a very thin detached component, crop the photograph and both overlays to that component at native-pixel scale. Inspect the retained perimeter as well. A corrected island can leave the main eave crossing a fascia.

## Inspect before scoring

1. Inspect the original photograph with all overlays hidden. Walk the perimeter, including the frontage, canopy, bevels, rear eaves, adjoining bays, holes and every separate piece. Inspect a wider context for parking, shadows, signs, equipment and the neighbouring roofs. Switch the ground lot and earlier proposal on separately.
2. For a pixelated image, compare a nearest-neighbour enlargement, an interpolated enlargement of the same pixels, and a genuinely finer acquired photograph. Record provider, native grid spacing, source hashes and capture date when known. Check alignment on stable features across a wider area around the shop using `scripts.ml.imagery_sources.check_registration`. Its local window count, held-out residual and accepted displacement field determine whether coordinates can be transferred. Inspect the target itself for building lean or changes between captures. Keep rejected sources as separate views. A smoothed or generated edge cannot serve as a new measured landmark.
3. Draw the supported physical roof in original full-scene pixel coordinates. The correction command intersects this supporting polygon with the named ground property. A useful alternative for a false island is retaining explicitly named original components. A physical roof spanning lots can be traced separately from this address allocation. An occluded extension or an invisible internal partition needs a human evidence note.
4. Record the change and its limit in `drafts.json`. Use an original-image landmark that another reviewer can identify. Inspect both the old and revised overlays, with the original and finer image wherever alignment is accepted. Keep the external scoring polygons out of the tracing view.

`drafts.json` has a distinct `batchTag` beginning with `mooroolbark-` and a `cases` array. Each case has numeric `pfi`, `parentId`, `parentRevision`, `assessmentId`, `imageSha256`, `modelSignature`, `cropSha256`, `reason` and `uncertainty`. Supply either `nativeRoofRing` (optionally `nativeRoofHoles`) or `retainTargetIds` (a non-empty subset of original target IDs). The run’s optional `imagery-check.json` and its checksum-verified finer crops carry the source and local registration information. See the worked example for complete inputs.

```sh
"$py" -m scripts.ml.commercial_outline_corrections stage --run "$run"
stage=$(cat "$run/stage/LATEST")
"$py" -m scripts.ml.commercial_outline_corrections preview --run "$run" --stage "$stage"
# With independently registered detail, add --detail "$run/imagery-check.json" to preview.
```

Open every image in `$run/preview/$stage` at a legible size. If a corner, gap, source or component changes, restage and inspect the new revision. Freeze the chosen stage and the reference extract before computing scores. Use the same set of addresses and the same definition of area overlap on both sides of the comparison. Record the previous round’s result so multiple correction rounds have a genuine baseline.

## Resolve the shop identity

Follow the official address identifier to the ground property, then the parcel relationship and the lot and plan number. Check that candidate geometry lies on that parcel. An exact unit, house number and suffix matter. Preserve variants such as 9/79B and 10/79A in evidence. Capture the public council drawing, registered plan, dated lease drawing, entrance evidence or the operator’s published address with the document page, date and scope. A business directory alone can suggest an identity. Explicitly record conflicting labels and historic occupancy. Ask a human for a dated entrance photograph or a relevant floor plan when the internal dividing wall or present shop remains unresolved.

## Publish, measure and learn

For an authorised Fieldwork update, publish the inspected stage to the existing Mooroolbark review project. This rechecks the parent, creates a separately linked proposal and reads its document, crop and model frame back. Retry the same stage after a partial push. A concurrent human decision requires reconciliation. Append tenancy evidence with `SaveAgentReview` against the current subject and revision. Keep the agent’s notes, human status and training eligibility separate.

```sh
FIELDWORK_PUSH_ALLOW_LIVE=1 "$py" -m scripts.ml.commercial_outline_corrections publish --run "$run" --stage "$stage"
```

Use `map --run "$run" --stage "$stage"` on the same correction command to expose the verified geometry and registered photograph in the local Mooroolbark viewer. An indexed successor retains a link through its parent to the original proposal.

Use `scripts.ml.experiments.mooroolbark_commercial_benchmark` with the frozen original proposals, cumulative alternatives, original assessments and independently sourced shop map. Report each signed result, exact-reference coverage and the unchanged control addresses. Report the exact denominator for site coverage, parcel containment, mean shop-map overlap and independently human-verified outlines. Explain any prior exposure to the reference. A smaller external score can coexist with a better photographic fit. Surface the case for human adjudication.

To reproduce the round table and per-address CSV, run `PYTHONPATH=. "$py" "$workflow/round_metrics.py" --previous previous-benchmark.json --current current-benchmark.json --corrections "$run/corrections.geojson" --receipts "$run/fieldwork-verification.json" --out "$run"`. Give it reports scored against an identical address cohort, reference extract and review snapshot. A change to a control address fails the comparison.

Pull human decisions via `task fieldwork:review:pull`. Keep dated ground truth, imagery rights and reviewer provenance with approved examples. Keep the entire shared building and its nearby overlapping imagery in one data split. Evaluate a new model on untouched buildings and a human-held-out set stratified by building use, canopy, imagery quality and ambiguous shop boundaries. Compare boundary distance, roof overlap, address-to-lot accuracy and abstention coverage. Feed systematic tracing mistakes through Harness² train, validation, test confirmation and reviewed promotion before changing the base tracing instructions.

Worked Mooroolbark review and evidence (local `docs/mooroolbark-commercial-corrections-2026-11-21.md`)

## Turn the next Fieldwork pull into a learning round

Pull the review project into a new local directory. Pass the returned cursor to the replay so the human decisions, AI history and commercial inventory describe the same point in time.

```sh
task fieldwork:review:pull -- --project mooroolbark-review --out .run/my-roof-round/pull
task fieldwork:review:learning -- --pull .run/my-roof-round/pull --cursor "$cursor" --next-sites --out .run/my-roof-round/results
```

Open the output directory printed by the replay. Give the reviewer `photo-first.md` before showing the blue overlays. The packet contains one original, checksum-matched photograph per current shared roof group. Its fixed draw ignores AI assessments. A separate `commercial-review.csv` links every current shop proposal, including the latest correction, to Fieldwork. The first pass covers one shop per shared roof. For an internal partition, record the dated lot or tenancy evidence and keep an unresolved boundary open.

A human can use the proposal component's decision bar to confirm the drawn geometry, or redraw and then check it. Check every relevant component, including islands. The pull records the item verdict, geometry checks, corrections and unresolved feedback separately. The replay compares an explicitly checked named portion with its original and latest proposals on the same source. Inspect `human-checked-portions.geojson` and its recorded holds before using the results. This is assisted agreement. A confirmed whole-roof training mask needs separate scope, rights and completeness evidence.

Use `decision-corpus.json` and `report.json` to compare review ordering at the same review budget. Features come from the original proposal. Human words supply the outcome. The split protects the historic validation and test captures, the prior human portion benchmark and the current commercial batch. Repeat images, interacting tiles and overlapping review crops stay together. Tune the next candidate on development groups and reserve previously unseen buildings for confirmation.

With `--next-sites`, the register scan also produces `next-commercial-sites.md`, native photographs and a GeoJSON of registered ground lots. It checks the actual review crop against earlier benchmark material and records any appearance of the source image in historical training. Keep the units of a shared site together. A registered lot supplies the subject of a new annotation. AI can draft the physical roof and its lot intersections for human review.

Include reviews of near-identical proposals. In the November replay, a human restored an entire northern wing even though the current and proposed outlines overlapped by 91.9%. On the unmarked photo, follow narrow covered links and check the roof on the far side. Record whether the trace covers one continuous structure, a separate building, or an unresolved connection. Carry the full physical outline separately from each unit allocation.

Mooroolbark replay results and reviewer priorities (local `docs/mooroolbark-training-loop-2026-11-21.md`)

## Start a shared site from registered lots

Freeze the pre-existing portions by address before publication. Inspect a frame that contains each complete physical roof and retain the source frame for each lot, including units acquired on an adjacent tile. Trace the full visible cover once. Record whether the outline includes attached awnings, glazed connectors and trees obscuring an eave. Freeze the trace before opening the external comparison polygons.

Use `scripts.ml.commercial_shared_roofs.allocate_portions` on the traces and registered lots in one native frame. Inspect the fraction of each lot covered. Carry the remaining cover separately, including common passages and out-of-scope units. Where a lot meets two roofs or different levels share a footprint, resolve the ambiguity before claiming a unit match.

Publish one `commercial-physical-roof` item for each outline and one `commercial-premise` item for each supported lot intersection. Link the portion to the parent's `physicalItemId`, `physicalTargetId` and `roofGroup`. Reserve `parentItemId` for revisions of the same proposal. Read each hosted target back in source coordinates and append evidence-bound assessments using `SaveAgentReview`. The commercial pull lists physical roofs separately, and the learning queue holds a dependent portion for rechecking when a human edits or rejects its parent outline.

Score separately the portion coverage, dated unit labels, overlap on exactly addressed shop polygons and human-confirmed outlines. Compare geometry on the units present in both versions. A grouped shop polygon can score the union of its registered lots. It cannot score their internal boundaries. Record conflicting occupier evidence and point the human reviewer to the affected units.

91–111 Brice worked example, two roof rows and nine units (local `docs/mooroolbark-brice91/review.md`)

## Check an arcade or disputed tenancy against public records

When two lots flank a covered passage, query Vicmap Parcel across the site envelope. Select the plan, active status and relevant vertical level, and look for its separately identified common-property parcel. Intersect that parcel with the strip between the facing lot edges. Measure how much of the strip lies under the physical roof, in each unit proposal and in any conflicting shop outline. Use the registered plan sheets for wall conventions, height limits or exclusive-use rights.

For a disputed unit number, cross-check Vicmap Address against the lots. Inspect a dated sale or letting gallery for legible shopfronts and adjoining businesses, then compare the occupier’s own addresses. Record the date attached to each observation. A lease option needs evidence of exercise. If a community map joins several shops, check when its address was added and score the union once. Keep unresolved internal walls open for human review. Record a gain in evidence separately from a change in measured overlap.

Measured common arcade and conflicting shop addresses at 91–111 Brice (local `docs/mooroolbark-brice91/arcade-tenancy-review.md`)

When extending an existing roof to another unit, look for older grouped split items. Match their individual marks to the numbered parcels and include those outlines in the geometric baseline. Count separately the addresses with their own review item.

Additional units can link to the existing physical item even if its original list of address identifiers covered only the first batch. In a shared source frame, include the parent's `physicalProposalId`, its `physicalTargetId` and the unit's Vicmap lot overlay. The learning export reconstructs both crops and checks that the new target is exactly the intersection of that lot with the published roof. Preserve the parent trace and carry any remaining awning cover separately.

When a shopfront sign and an older directory name differ, a premises-specific public register can date the trading name. If its page displays column headings with blank rows, use the normal interactive search and record the exact address, identifier and register update date. Keep a source-specific finding such as an active licence separate from current lease rights.

Southern row example with five frontages and an independent reviewer comparison (local `docs/mooroolbark-brice91/southern-review.md`)

## Compare blind traces and escalate uncertain shops

For a Terra comparison, let Terra and the primary reviewer start independently from the same clean photo and address evidence. Freeze each trace and shop decision before sharing either result. A trial with a supplied roof tests allocation only. A trial with an unmarked photo also tests the roof trace.

Use the [blind review and Astra escalation procedure](references/blind-review.md) for source binding, local boundary checks, conflicting shop names, duplicate addresses and Fieldwork readback. The three-row Mooroolbark trial (local `docs/mooroolbark-commercial-blind/review.md`) includes an example where all three whole-roof overlaps exceeded 90% and an individual recess still needed correction.

The 45 Manchester prompt comparison (local `docs/mooroolbark-commercial-blind/45-manchester-review.md`) shows how to check a street photograph's sightline, compare Terra and Astra with human-edited outlines, and catch two traces following the same adjacent roof to the image edge.

## Batch enclosed shops under a shared roof

Freeze the live roof and every registered unit first. Use `scripts.ml.experiments.roof_benchmark.shop_batch_fieldwork snapshot` and `scripts.ml.experiments.roof_benchmark.shop_batch` to match each active Vicmap address to its lot and numbered indoor room. Keep ranges, suffixes, alternate trading names and stacked floors explicit. Retain addresses without a room in the queue for a dimensioned plan or source-backed enclosure.

Give the blind reviewer the original pixels, numbered shopfronts and neighbouring landmarks. For a photographed door, mark the smallest continuous wall supported by the image and mapped corners. For a sign, an ATM or a common entry, record what it locates and leave the shop threshold open. Escalate ambiguous footage with its timestamp. Record the human check for each wall, including any hidden rear return.

Score old and new area estimates on exactly the same independently numbered floor areas. Keep failures in the table and report how many shops lack a comparable measurement. Fit any scale adjustment on earlier shops. Test the adjustment before applying it to geometry. Check the same method on another building and report how often it can produce a candidate there.

When a public scan supplies numbered bays, read its title and distinguish proposed and as-built drawings. Freeze each blind reader’s pixel coordinates. Align the sheet to identifiable exterior corners with one rotation and scale. Reserve the internal walls and advertised floor areas for comparison. The Hull Road example includes a blacked-out bay, a test with each external control withheld in turn, and two proposed-plan traces that scored worse than the existing roof portions.

The seven-shop batch and second-building check (local `docs/mooroolbark-commercial-blind/brice-terrace-batch-review.md`) include public source links, a full address queue and an editable Fieldwork map. Use `shop_batch_fieldwork plan`, `publish` and `verify` for an authorised batch. After human edits arrive, replay the occupancy export through `shop_batch_feedback`. It compares both frozen outlines on the same source image and excludes incomplete reviews from the boundary score.

After a verified publication, run `scripts.ml.experiments.roof_benchmark.shop_batch_queue` with its run directory, evidence file and frozen Vicmap address and parcel extracts. Use `--size` for the number of shops per group and optionally `--start` for a specific street unit. The output preserves the registered denominator and groups outstanding addresses by shared walls and proximity. It links previously reviewed neighbours, flags known address or frontage conflicts and preselects one ordinary Astra audit per group. Keep this scheduling file with the adjudicator because it links prior reviews. Refresh the live inventory before publishing a group. The Brice pilot includes the full queue and steps for measuring review effort alongside accuracy once edits arrive. Six-shop pilot and level review (local `docs/mooroolbark-commercial-blind/brice-terrace-22-23-review.md`)
