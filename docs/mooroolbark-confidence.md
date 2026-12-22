# Mooroolbark rollout and roof confidence

## Suburb coverage on 21 November 2026

All **10,352 active numbered Mooroolbark addresses** link directly to 10,349 official property identifiers and their polygons. The previous address index held 4,433 points inside the suburb boundary. The complete Vicmap locality download also includes 692 active unnumbered sites and 638 proposed records. The suburb browser keeps all three searchable and uses the active numbered addresses for its coverage totals. [Open Mooroolbark](http://127.0.0.1:3008/mooroolbark) · [Vicmap Address](https://www.land.vic.gov.au/maps-and-spatial/spatial-data/vicmap-catalogue/vicmap-address) · [Vicmap Property](https://www.land.vic.gov.au/maps-and-spatial/spatial-data/vicmap-catalogue/vicmap-property)

| What the evidence supports | First suburb pass | Current |
| --- | ---: | ---: |
| Whole property visible in completed roof scans | 9,420 | 10,341 (99.9%) |
| A roof or corroborated roof-covered area on the site | 8,929 | 9,151 (88.4%) |
| One address-specific roof supported by both sources | 5,017 | 5,540 (53.5%) |
| Whole property in a single completed tree scan | 9,420 | 9,420 (91.0%) |

For an address-specific two-source result, the full property must be covered by registered roof scans. Each outline needs at least 85% of its area on the eligible property. The selected aerial outline must be complete, score at least 0.65 in the detector and overlap the mapped footprint by at least 0.50 intersection over union. Substantial competing buildings and shared address or title evidence keep the result at site level. A small secondary structure can coexist with a supported main building.

Joining neighbouring image frames recovered 921 fully imaged properties. The register preserves 244 address links to continuous roofs across separately numbered unit properties and 21 across separately bounded commercial properties. At another 109 addresses, the sources agree only on the roof-covered portion of the parcel. These polygons carry the original scene and building identifiers. The app shows modelled lines and faces on 5,528 address-specific roofs. The model flags the roof form as uncertain on 5,305 of them. Each graph links to the original scene and building object. Coverage map (local `.run/mooroolbark-uplift-20261121/mooroolbark-coverage.png`) · Full comparison and source checksums (local `.run/mooroolbark-uplift-20261121/coverage.json`)

| Dominant property zoning | Numbered addresses | On-site roof evidence | One roof supported by both sources |
| --- | ---: | ---: | ---: |
| Residential | 9,941 | 8,903 | 5,521 |
| Commercial | 200 | 87 | 3 |
| Education | 6 | 6 | 0 |
| Other | 127 | 107 | 5 |
| Split or partial zone coverage | 78 | 48 | 11 |

The comparison uses gazetted VicPlan polygons and at least 90% of a property's area for a dominant zoning category. Building use needs separate evidence. The six education properties have 30 individually matched buildings, including 11 at 118 Hayrick Lane. Across the commercial addresses, tracing continuous shopping-strip roofs raised on-site evidence from 71 to 87. A further 31 have lower-scoring aerial proposals with at least 80% agreement with the building map inside the property. Reviewers can switch on those proposals separately. They are excluded from coverage and training. [VicPlan](https://www.planning.vic.gov.au/planning-schemes/using-vicplan) · [Education example](http://127.0.0.1:3008/mooroolbark?pfi=51237044) · [Shared commercial roof](http://127.0.0.1:3008/mooroolbark?pfi=51236252) · 31 proposed polygons and original image identities (local `.run/mooroolbark-uplift-20261121/commercial-roof-proposals.geojson`)

### Commercial Fieldwork release, 21 November

The 31 commercial roof proposals are live in the Mooroolbark review queue. Each item carries its registered address and property identifiers, the original aerial crop, the proposed portion and the names of other premises under the same candidate roof. Create-only publication added 31 items. A readback verified every item and all 53 crop and frame files. All 31 were awaiting human review at cursor 5028. [Open the commercial queue](https://fieldwork-annotations.ben-ebsworth.workers.dev/?project=mooroolbark-review&tag=mooroolbark-commercial-roofs) · 31 individual review links (local `.run/mooroolbark-shared-roofs-20261121/commercial-roofs.csv`)

| Measure | Before this release | After |
| --- | ---: | ---: |
| Commercial proposals available in Fieldwork | 0 | 31 across 7 proposed shared roofs |
| Active addresses with mapped evidence of a shared roof | 260 | 379 |
| Commercial addresses with site roof evidence | 87 of 200 | 87 of 200 |
| All active numbered addresses with site roof evidence | 9,151 of 10,352 | 9,151 of 10,352 |
| Proposed portions consistent with the address's registered parcel | 31 of 31 | 31 of 31 |
| Matches against 60 earlier human-reviewed portions at 53 addresses | 13 matches, 22 below threshold, 25 unresolved | 14 matches, 22 below threshold, 24 unresolved |
| Unit and split cases within that benchmark | 10 of 16 | 10 of 16 |

The new matching step links a mapped building and an aerial roof to separately bounded, numbered properties. It retains the intersection belonging to each address. A larger enclosing property at the same street number can provide context. Co-located addresses, floor-level records, competing outlines and overlapping titles require more evidence. The 119 additional addresses with supported shared-roof evidence are residential. The commercial proposals and four neighbouring addresses provide 35 candidate relationships in the seven roof groups. At 61 Brice Avenue, the five Fieldwork items cover units 1, 2, 3, 6 and 7, with units 4 and 5 visible as neighbours. Compare the source aerial and the new grouping (local `.run/mooroolbark-shared-roofs-20261121/61-brice-before-after.png`) · [Open unit 1 in Fieldwork](https://fieldwork-annotations.ben-ebsworth.workers.dev/?project=mooroolbark-review&item=commercial-roof-202806254-00c1ec83b588)

The parcel check used Vicmap's separate parcel-to-property table and current ground parcel polygons, both held out of matching. It required at least 95% of the proposed area to lie in the linked parcel and at most 5% in any other property in the batch. Both the original portions and the new shared-roof portions passed on all 31 addresses. This checks registered land. Commercial occupancy and internal tenancy boundaries still need human evidence. [Vicmap parcel-to-property relationships](https://discover.data.vic.gov.au/dataset/vicmap-property-parcel-and-property-join-table) · Per-address parcel check (local `.run/mooroolbark-shared-roofs-20261121/parcel-check.json`)

The historical comparison uses human-approved or corrected Fieldwork lot and unit outlines, bound to their original images and to named legal parcels. A match requires intersection over union of at least 0.50. Repeated outlines at the same address are counted once. The benchmark export gives counts for cases without a usable decision or a unique official address. At 26 Reay Road the newly linked portion overlaps its reference by 0.788, resolving the additional match. All 16 unit cases kept the same outcome category, with ten matches, one below threshold and five unresolved. None of the 60 historical reference portions establishes tenancy accuracy for the 31 commercial proposals. Before-and-after results for each reference (local `.run/mooroolbark-shared-roofs-20261121/accuracy.json`) · Commercial comparison with registered lot numbers and Fieldwork links (local `.run/mooroolbark-shared-roofs-20261121/commercial-roof-comparison.csv`)

### Commercial Fieldwork review on 21 November

The 31 shop proposals now have verified AI reviews. Fourteen individual roof portions are supported, eight need outline adjustments and nine need a human check. Two separate proposals restore the missing frontage at 4/61 and 5/61 Brice Avenue. Mean overlap with the independently mapped shop outlines at those two units rose from 69.1% to 98.9% for the proposed corrections. Per-shop results and before-and-after measurements (local `docs/mooroolbark-commercial-roof-review-2026-11-21.md`)

### Accuracy and the next local review

The interactive map plots every active numbered address. Filter by planning zone or roof evidence and select a point to open the property, including places outside the old address index. [Explore the suburb map](http://127.0.0.1:3008/mooroolbark/map) · Compare the Cambridge outlines on the original photograph (local `.run/mooroolbark-uplift-20261121/cambridge-roof-comparison.png`)

At **27 Cambridge Road**, intersection over union with the two saved reference outlines rose from 0.592 and 0.597 to 0.850 and 0.963. Across all ten address-linked references at eight addresses, three passed 0.50 overlap both before and after. The earlier method gave one different outline and six unresolved results. The new method leaves seven unresolved. Separately, the map alone contained a matching outline for 19 of 37 reference roofs in 11 areas. Adding aerial outlines from another saved image brought that to 31 of 37. That test measures the availability of a matching shape. Suburb-wide address accuracy requires independent human decisions. [Cambridge comparison](http://127.0.0.1:3008/mooroolbark?pfi=50999467)

The first local Fieldwork batch contains 120 distinct sites across 16 grid cells beyond the previous assessment areas. The selection reserved the cells touched by imagery associated with the pull of 680 human decisions. The second batch adds 40 distinct sites across 30 cells, with 18 residential, 17 commercial and five education-zoned properties. It probes property use and can revisit previously imaged areas. Both worklists are staged locally. The existing review project keeps its human decisions. 120-site worklist (local `.run/mooroolbark-uplift-20261121/mooroolbark-review-sites.csv`) · 40-site use comparison (local `.run/mooroolbark-uplift-20261121/mooroolbark-site-uses.csv`) · [Mooroolbark Fieldwork project](https://fieldwork-annotations.ben-ebsworth.workers.dev/?project=mooroolbark-review)

Before widening the rollout, review the shopping-strip proposals and sample unassigned sites for missed roofs, vacant land, shade and shared structures. Record a building-use answer separately from its outline. For roof geometry, review individual ridge, hip and valley edges and closed faces. For grounds, distinguish canopy, garden, visible fence and obscured fence. The saved suburb scenes have dedicated tree scans and 69 completed vegetation scans. Dedicated garden and fence scans are still absent.

The pre-publication Fieldwork export at cursor `4997` contained 680 human decisions. Of those, 440 had a receipt that matched the currently registered source image. The sampler also reserved the footprints of previously reviewed scenes whose images may have changed.

### Reproduce the suburb register

Browser checks loaded the Mooroolbark property pages, the neighbouring unit overlays, the main map and the Studio depth image after this release. The rebuild reproduced all 31 live item identities. One existing reporting test exceeded its five-second limit during the full Python run and passed on a separate rerun. Type checking, the review workflow tests and lint on the changed frontend files passed. Project-wide lint reports the existing sign-in link in `src/components/annotations/McpConnect.tsx`.

The local build uses saved Vicmap Address, Vicmap Property and VicPlan snapshots from 21 November Melbourne time, the February 2026 Microsoft building tile and 342 source-registered roof scenes. Each release records its source checksums. To refresh the three Victorian inputs, use the source commands below, then rebuild and replay the benchmark. [VicPlan zone layer](https://plan-gis.mapshare.vic.gov.au/arcgis/rest/services/Planning/Vicplan_PlanningSchemeZones/MapServer/0) · [Microsoft building footprints](https://github.com/microsoft/GlobalMLBuildingFootprints)

```sh
task property:sources CLI_ARGS="vic-address --locality Mooroolbark --out data/property-register/mooroolbark/sources"
task property:sources CLI_ARGS="vic-property --bounds 145.2951,-37.8058,145.3566,-37.7554 --out data/property-register/mooroolbark/sources"
task property:sources CLI_ARGS="vic-zone --bounds 145.2951,-37.8058,145.3566,-37.7554 --out data/property-register/mooroolbark/sources"
task property:mooroolbark
task property:mooroolbark-benchmark CLI_ARGS="--fieldwork-decisions .run/roof-fieldwork-20261120/pull/decisions-4997.json"
task verify:mooroolbark
```

## Suburb imagery rollout

The suburb run applies the existing SAM3 and constrained roof inference pipeline
to the complete official Mooroolbark locality polygon. It does not retrain neural
weights or approve its own output. Every result remains a review candidate.

The [Vicmap Admin locality layer](https://services-ap1.arcgis.com/P744lA0wf4LlBZ84/ArcGIS/rest/services/Vicmap_Admin/FeatureServer/11)
provides the boundary. `data/suburbs/mooroolbark/boundary.geojson` records the
returned feature (PFI 205409730). The downloaded extent intersects 257 zoom-17
tiles. Captures use zoom-19 imagery and a 16 m approximate context margin.
Unavailable image children fail the tile rather than producing partial imagery.
Roof boundaries remain whole: centroid ownership assigns each proposal to a
half-open tile core and excludes context-only detections from map coverage.

## Run and resume

```sh
task scene:suburb CLI_ARGS="--prepare"
task scene:suburb CLI_ARGS="--resume 500114985968d40b"
```

Preparation freezes the boundary, tile list, prompts, inference code and weight
hashes. Resume runs from that code snapshot, retains captures, skips completed
tiles and retries failed tiles. The extraction lock prevents overlapping model
workers. An individual tile failure does not stop the remaining suburb. Existing
house scenes and saved feedback are never replaced. Scene model snapshots and
confidence sidecars are indexed as each tile completes.

The active run is in `data/suburbs/mooroolbark/active.json`; its `run.json`,
`worker.log` and `worker.pid` are under `runs/<run>/`. Completion means all planned
tiles have both predictions and an evidence assessment, not that all roofs were
found or their geometry is correct. Interrupted processes can resume the same run.
Leave a running worker alone when restarting the web app.

## Map review

Enable **Roof confidence** under **Analysed scene layers**. This selects model
estimates so a confidence label cannot be mistaken for a score of your edits.
The map shows coloured outlines and dots, including over 3D meshes. Filter a
band, select a roof, or use **Next roof to review**; its popup explains the
evidence and opens the exact model object in the CRM. Review navigation prioritises
low evidence first within the current view. **Show suburb** frames the boundary.
The optional coverage grid distinguishes pending, running, completed and failed
tiles. The confidence view polls every 30 seconds while enabled.

Model surfaces still render in detail when zoomed in. The suburb overview uses a
spatial index rather than loading every detailed mesh. Original scene and review
records remain unchanged; duplicate captures are suppressed only for display.
A changed model invalidates its indexed confidence until it is assessed again.

## What the bands mean

| Band | Evidence rule |
| --- | --- |
| Low | Failed/unavailable surface checks, image clipping, or detector score below 0.65 |
| Mixed | Geometry passes, but additional image, canopy or complexity concerns remain |
| Stronger | Detector score at least 0.8, passing geometry, at least 3 observed lines, mismatch at most 0.35 m and no diagnostic flags |
| Not assessed | Missing or invalid detector support |

These rules describe model evidence, **not probabilities of correctness**.
Matching image texture is not a survey; runoff/planarity checks do not establish
structural or building-code compliance. Roof heights remain estimates. The bands
are an aid to prioritising inspection, not a replacement for it.

The sidecar binds each row to the model signature, immutable source image,
geometry signature and inference profile. `confidence.sqlite` is a derived map
index; it can be rebuilt from the saved models:

```sh
task scene:confidence CLI_ARGS="--scenes house-30286 house-30296"
task scene:confidence CLI_ARGS="--calibrate"
```

## Accuracy intervals and validation

Currently there are no eligible fully reviewed validation building layers, so
accuracy intervals are **unavailable**. The API returns null rather than deriving
an accuracy percentage from the detector score. Existing draft corrections are
not silently promoted to evaluation labels.

Calibration uses the canonical scene-training eligibility and geographic-split
checks. Only fully reviewed validation building layers with matching model
signatures and frozen weight/prompt identities qualify. Legacy captures without
that identity remain uncalibrated. A success is a one-to-one prediction/reference match at
boundary IoU >= 0.85. A deterministic hash selects one roof per spatial group and
evidence band, independently of its outcome; model profiles are never pooled.
At least 20 independent areas are needed before publishing a 95%
[Wilson interval](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm).

Such an interval describes **boundary success in the sampled validation areas**,
under independence and representativeness assumptions. It is not a per-house
interval, roof-line/height accuracy, or detection recall. Convenience-selected
reviews can remain biased even after geographic grouping. Re-run calibration
after relevant reviews or model changes; the calibration artifact records its
dataset version and assessment time. Image captures spanning train/validation/
test groups stay ineligible for training until properly isolated.

Regression coverage includes whole-polygon tile coverage, halo frame registration,
missing imagery, resume after a tile failure, immutable completed captures,
cross-capture deduplication before filtering, stale index invalidation, protected
reviews, Wilson counts, and withholding intervals for insufficient groups.
