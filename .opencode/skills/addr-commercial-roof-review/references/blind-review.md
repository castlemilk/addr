# Blind commercial review and Astra escalation

**First pass.** Freeze the site's prior Fieldwork items, including the individual marks in any grouped split. Record the official address identifiers, the complete image hash, crop origin and dimensions. Give both reviewers the same original RGB crop, the address and its registered ground. Keep existing roof predictions, the other reviewer’s output and the scoring map out of their packets. Both reviewers return an actual crop-pixel ring, any holes, a perimeter check and an evidence-linked decision per address. Keep the submitted files immutable. A blind reviewer can decline a shop name without giving up its roof match.

**Compare.** Run the comparison helper in the project’s ML environment. The manifest binds each frozen file by SHA-256 and records which original crop was issued to each reviewer. Use the native crop dimensions before display enlargement. Record local discrepancies discovered by toggling the two outlines as evidence flags.

```sh
scripts/ml/.venv/bin/python .opencode/skills/addr-commercial-roof-review/scripts/compare_blind.py my-run/comparison.json
```

Each result file has a `sites` dictionary. Each site has `ring` and `holes` in native crop pixels. A missing ring routes the site for review. The manifest has this structure.

```json
{
  "thresholds": {"minIoU": 0.90, "maxP95Px": 3},
  "first": {"file": "terra.json", "sha256": "<file digest>", "cropSha256": {"row": "<crop digest>"}},
  "second": {"file": "primary.json", "sha256": "<file digest>", "cropSha256": {"row": "<crop digest>"}},
  "cases": {"row": {"cropSha256": "<crop digest>", "width": 320, "height": 320,
                    "metersPerPixel": 0.24, "evidenceFlags": ["Trees cover the western return"]}}
}
```

**Escalate.** The Mooroolbark pilot used whole-roof intersection over union below 90% or a symmetric 95th-percentile boundary distance above three native pixels. These are pilot routing values. A missed awning, short step, hole, ambiguous shared land or contradictory business evidence also triggers review. A short recess can fall below the 95th percentile. Have Astra inspect the original first, then provide anonymous outlines, the disputed edge and any independently captured finer imagery. Record registration acceptance by site and provider. Inspect the final overlay again on the original crop. Preserve the original two traces, Astra’s chosen coordinates and the reason for each material change.

**Check for shared mistakes.** Two Terra draws can follow the same adjoining roof to the edge of the photograph. The comparison flags an outline that runs along the crop boundary for at least two native pixels, even with perfect agreement. Reopen the source with enough surrounding image to see the end of the target roof and its neighbour. Keep the target locator fixed in source coordinates. If the original capture also ends there, send the visible join and both traces to Astra. Record what an independent reviewer can see, what would require another capture, and whether a user-supplied human outline exists. Also audit a sample of fully in-frame agreements when measuring how often the routing misses mistakes.

**Test a Terra prompt.** Give fresh reviewers the same unmarked aerials, lot, address, perspective photographs and object locator. Change one set of instructions. For a hidden return, one candidate prompt asks for the last visible points on both eaves, cross-sections of sheet and shadow, and a range for the hidden span. Record which landmarks establish the camera sightline for each street photo. Freeze both Terra submissions and an independent Astra drawing before showing anonymised candidates to Astra. Freeze the chosen outline before scoring it against the shop map. A shopfront photo can establish a numbered entrance while leaving the rear eave unresolved.

Pair each prompt trial with existing scene-separated validation roofs. Deduplicate repeated versions of the same object in the same image. Report area overlap and boundary F-score within 0.5 m separately for human-edited outlines and human-confirmed AI drawings. Replay the existing escalation rules before exploring a new rule, and label an after-the-fact replay as exploratory. Test a new tracing prompt with repeated runs on independent scenes before promoting it through the roof-tracing harness. An Astra proposal can go to Fieldwork for human editing or acceptance. Include the evidence and uncertainty when recording it, and preserve the human decision as the training-data source.

**Resolve an address.** Join each official property to its active ground parcels. Retain aliases when several address records resolve to the same land. Where the same printed number resolves to two lots, identify both candidates on their existing property records and seek a dated numbered entrance. A combined address can have separate businesses at its component numbers. Preserve the observed number range on each piece of evidence.

**Resolve a business.** Compare a first-party operator or booking page with a separately numbered sign or agency record. Where the operator omits the shop number, search the operator name together with the street, then the number and address range on the selling agent’s listing. Record historical names and post-sale evidence separately. Search-result and gallery pages can mix properties. Read the index, inspect the actual photograph and look for an identifiable neighbouring door.

For liquor premises in Victoria, the dated state workbook can surface a trading name that the local directory misses. Open the resource for the relevant month. If the portal's text search returns zero rows, inspect the published workbook. The helper filters the premises suburb and exports the exact trading name, premises street address and licence number. Keep the retrieved month and workbook digest with the decision. [Victorian liquor licences by location](https://discover.data.vic.gov.au/dataset/victorian-liquor-licences-by-location)

```sh
scripts/ml/.venv/bin/python .opencode/skills/addr-commercial-roof-review/scripts/licensed_premises.py downloaded.xlsx --suburb Mooroolbark
```

**Close the loop.** Freeze the resolved geometry before opening the independent shop map. Use a lead from the scoring map for further documentary research only after this freeze, and verify the resulting name from a separate source. Give a corrected source packet back to Terra and score that assisted pass separately. If the answer still misses a numbered premise, show the operator and the numbered agency record and retain that prompted result. Record geometry coverage, the paired accuracy denominator, newly measurable cases, omitted duplicate reference numbers and outstanding human checks. Replay Fieldwork’s published roof-to-lot intersections, assessment history and human status before recording the round.

When shop proposals are missing but the register already carries a whole building footprint, compute its intersection with each registered lot as a separate starting method. Preserve the count of actually published prior proposals. Report which addresses lose overlap as well as the average gain. A street awning or an end bay can behave differently from the middle of a row.

For a repeat review, freeze the current Fieldwork target and hold the same externally mapped shops across rounds. Have Astra mark visible eave checkpoints on the clean image before seeing either outline. Randomise the prior and blind outlines per building and record Astra’s local edge preferences before identifying the incumbent. Join accepted edits to secure points on the shared roof and check the area difference on every neighbouring registered portion. An unchanged portion can receive a new evidence assessment on its existing item.

Report the distance to the frozen photo checkpoints alongside shop-map overlap. An adjudicator who used those photographs can improve their own checkpoint fit without improving agreement with a separate map. To diagnose the difference, measure how much of each mapped shop falls outside the registered lot. The maximum attainable overlap for any portion confined to that lot is the area shared by map and lot divided by the full mapped shop area. Also report missed area inside the lot and covered area outside the mapped shop. Keep uncertain eaves and tenancy extents in the human queue.
