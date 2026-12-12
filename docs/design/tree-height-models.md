# Tree height experiments in Mooroolbark

On 381 matched crowns in northern Mooroolbark, the aerial model averaged **1.84 m** of absolute error against historical heights. The live map averaged **2.49 m**. Much of the improvement came from adjusting crown sizes. That simpler change reached **1.91 m**, and the extra gain from the aerial model remains uncertain. Keep both as local development candidates.

These experiments estimate the height of an existing tree outline. They do not detect additional trees, move a boundary, verify a measurement or approve a training label. The map still starts with the original scene estimate. Its separate [historical comparison](address-3d.md#compare-historical-tree-heights) remains optional.

The local report and its two CSV files are in `data/reviews/eyes/training/tree-heights/reports/2026-12-12/`. Open `index.html` directly. It includes an interactive plan of 27 Cambridge Road and 12 cases to inspect. Each example links to the original prediction in the local scene viewer on port 3091. The list takes six estimates above and six below the survey, choosing the largest differences first and keeping only one per central cell. They exclude the Cambridge example, the north and the east. No discrepancy is itself a correction.

## Which trees can we check?

[Vicmap Tree Urban Point](https://discover.data.vic.gov.au/dataset/vicmap-vegetation-tree-urban-point) is © State of Victoria, Department of Transport and Planning, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Vicmap [detected trees in aerial photographs and assigned heights from a LiDAR canopy model](https://discover.data.vic.gov.au/dataset/vicmap-vegetation-tree-urban-rest-api). The local import pairs positions from 23 October to 5 November 2019 with heights from 28 November 2017 to 27 October 2018. addr filtered and projected these records, matched them to outlines and fitted models. The tree may have grown, been removed or been replaced since then.

The 12 December 2026 extract covers the 326 registered Mooroolbark canopy frames and a buffer. The local WFS cache holds 64 complete pages. Overlapping queries returned 114,326 records with 113,569 distinct tree identifiers. We kept dense and incompatible points in the map index so a crown containing several points remains ambiguous.

| Selection | Records |
| --- | ---: |
| Distinct points | 113,569 |
| Dense canopy or incompatible source | −13,431 |
| Shared position | −8 |
| Height outside 1.5–45 m | −1,560 |
| Within the geographic buffer | −38,275 |
| Available across all partitions | **60,295** |

A tree must be more than 26 m inside its z17 cell and the import boundary. The largest context radius is 24 m. Training uses the published radius and neighbouring radii 8–24 m away. No address, survey identifier, coordinates or neighbouring heights enter a fitted predictor. Coordinates locate the surrounding trees and image window.

The map comparison binds original model snapshots to their registered image hashes and model signatures. It evaluates complete ground-level crowns from the original model layer, with default heights. It reads no saved review edits. A scored crown must pass the map’s [one-to-one checks](../../src/lib/map-estimates/vicmap.ts). Where frames overlap, the finest view takes priority, then the one furthest inside its frame, with stable scene order for ties. Each survey identifier counts once. Unmatched crowns can receive estimates but provide no evidence of height error.

## What changed after the first check?

The first percentile curves reduced mean absolute error on 3,168 held-out survey trees from 2.47 m to 2.26 m. When we substituted addr’s actual outlines, error **rose from 2.22 m to 2.78 m** on 1,191 matched crowns outside the example area. The effective radii of 1,335 matched outlines averaged about 22% larger than the corresponding survey radii when compared tree by tree. Capture date, segmentation and match selection can all contribute.

At inference, compare the survey and outline radii for at least five **other** unambiguous trees in the same original frame. Multiply the subject’s equal-area radius by the median of those ratios. The scale adjustment needs neither the subject’s historical height nor its historical radius. The original map rule uses 1.15 times the square root of crown area, with heights limited to 2–24 m. The size-only control runs that rule on the adjusted radius. All methods keep the saved estimate when evidence is insufficient or an input lies outside the model’s supported range. These cases remain in the scores.

### Eastern check of the corrected curves

The replacement fit excluded the original 143-cell comparison region and the entire eastern strip from z17 column 118449 onwards. In the remaining area, the project’s [geographic split](../../scripts/ml/scene_split.py) assigned 18,500 trees to training, 1,936 to validation and 1,585 to testing. Validation selected a monotone model using crown radius and the root mean square radius of neighbours. The JSON model contains conditional 10th, 50th and 90th percentile curves.

| Input | Trees | Map rule | Adjusted size only | Fitted curve |
| --- | ---: | ---: | ---: | ---: |
| Western test, survey radii | 1,585 | 2.18 m | — | 2.01 m |
| Eastern test, survey radii | 17,092 | 2.54 m | — | 2.40 m |
| Eastern test, addr outlines | 496 | 2.47 m | 1.90 m | 1.91 m |
| Earlier development area, addr outlines | 1,191 | 2.22 m | 2.01 m | 1.96 m |
| Within 250 m of 27 Cambridge Road | 144 | 2.26 m | 2.51 m | 2.33 m |

The 496 eastern matches span 68 cells. The curve produced 464 estimates, with 31 cases lacking enough other matches and one case outside the size range. Its mean gain over the map was 0.56 m, with a paired 95% interval of 0.40–0.70 m. Relative to size adjustment alone the interval spans −0.09 to +0.08 m. The middle 80% band covered 88% of supported references and averaged 7.95 m wide. Individual estimates remain imprecise.

### Northern check of aerial imagery

The image trial used the separate [licensed Vicmap Basemaps archive](../imagery-archive.md#licensed--review-stores) locally. It reads existing `AERIAL_WM_256` z19 tiles and checks their SHA-256 hashes. The archive publication date does not establish a flight date. No Google or Esri pixels, review decisions or human geometry entered either fit. The Basemaps imagery has its own licence. Keep the image features, weights and predictions local.

We trained both regressors from scratch on the same 6,746 trees with complete image coverage in 56 cells. They predict a correction to the size rule. Both use radius, neighbour count and neighbour size. The image model adds colour, brightness, texture and directional darkness in a 32 m square. Dark patches may also be roads, roofs or water. At evaluation, the window is centred on the **addr outline**, never on the held-out survey position.

The trial excluded every northern cell with `118441 ≤ x < 118449` and `80402 ≤ y < 80408` from fitting and validation. The small validation sample had 177 trees in two cells. The fixed settings were recorded before scoring northern outlines. Earlier survey experiments had used some northern point data. Neither earlier outline check scored these 381 matches, and the new fits reused no weights. No training or validation image tile overlapped a scored northern crop.

| Northern comparison, 40 cells | Mean absolute error | 90th percentile error |
| --- | ---: | ---: |
| Live map | 2.49 m | 5.02 m |
| Adjusted size only | 1.91 m | 4.15 m |
| Geometry model | 1.99 m | 4.27 m |
| Aerial model | **1.84 m** | **3.90 m** |

The aerial model improved 254 cases, worsened 118 and tied nine. Five used the existing estimate. The paired 95% interval for its mean gain was 0.45–0.84 m over the map, 0.06–0.24 m over the geometry model and −0.05 to +0.19 m over adjusted size alone. Each comparison resamples whole z17 cells 4,000 times with the same rows in each pair. We require at least ten cells, a positive lower bound and no increase in 90th percentile error to support improvement over a comparator. The aerial result fell short against the simplest correction.

Across the full register, the model estimated 7,933 of 9,135 complete crown **views**. Another 839 lacked context and 363 exceeded the supported size range. Multiple views can refer to one tree.

Of the 381 northern trees, 100 had a survey point within 1 m of the detected centre. On these, mean error went from 2.47 m to 1.70 m. For the remaining 281, it went from 2.49 m to 1.89 m. The aerial estimate reduced mean absolute error in 32 of 40 cells. These are checks on the same sample.

### Where the estimates fail

The following height groups were inspected after the comparison. They explain the result and do not select a model.

| Northern historical height | Trees | Live map | Adjusted size only | Aerial model |
| --- | ---: | ---: | ---: | ---: |
| Below 8 m | 110 | 2.74 m | 1.15 m | 1.37 m |
| 8 to below 15 m | 224 | 2.28 m | 1.76 m | 1.72 m |
| 15 to below 20 m | 36 | 2.50 m | 3.58 m | 2.69 m |
| 20 m or above | 11 | 4.31 m | 7.28 m | 6.15 m |

A narrow crown in an overhead image can belong to a tall tree. Filtering on the *current map estimate* selects a different group. For the 73 northern crowns already estimated at 15 m or higher, mean error fell from 3.61 m to 2.60 m. Using a cutoff on the model output would miss some tall trees. Both checks now report error by reference height and by map estimate.

At 27 Cambridge Road, seven of eleven overlapping crowns had a reference. Their mean errors were 1.48 m on the map, 1.35 m with the fitted curve and 1.57 m with the aerial model. One touching crown had a 14.62 m reference, a 10.1 m map estimate and a 9.4 m aerial estimate. A top-down photograph cannot resolve the difference. Keep the four unmatched crowns unverified. The most useful next evidence would be recent matched heights for tall, isolated and overlapping crowns from another district.

### Does the estimate change between photos?

The register contains 665 views matching 211 historical points more than once. The primary comparisons above count each point once. For this separate check we used every matched view, including fallbacks. We measured the difference between each point’s highest and lowest estimate, then averaged those ranges across points. This measures consistency. It cannot tell us how tall a tree is today.

One outline had 15, 20, 20 and four other matches across four views. In the last view there were too few to estimate scale. The aerial method produced 15.6, 15.1 and 14.9 m, then reverted to the original 10.8 m. The four centres agreed to within 12 cm.

We kept the trained weights and changed how we calculate the scale. Each neighbour contributes once, using the same resolution and clearance rule as the main comparison. We take the median of at least five eligible ratios 8–120 m from the detected centre, crossing image boundaries. The inner exclusion keeps the subject’s own radius out of every view. The check stops if that guarantee fails. Only positions and radii enter this calculation.

| Method | Mean range | 90th percentile range | Over 2 m |
| --- | ---: | ---: | ---: |
| Live map | 0.42 m | 1.00 m | 2 |
| Adjusted size in one photo | 0.68 m | 1.40 m | 5 |
| Aerial model in one photo | 0.66 m | 1.30 m | 5 |
| Adjusted size across photos | 0.37 m | 0.90 m | 0 |
| Aerial model across photos | 0.40 m | 0.90 m | 0 |

For the four views above, the new calculation used 69 neighbours in each view and estimated 15.4, 15.0, 15.3 and 15.2 m. That reduced the range from 4.8 m to 0.4 m. Of the 211 points, 210 were in the original central development area. These observations motivated the change, so we use them to diagnose consistency.

The neighbourhood model estimated 8,090 of 9,135 complete views. It retained the map value for 691 views with fewer than five anchors and 354 outside the training range. Of 5,178 views without a reliable match, 4,232 received estimates, compared with 4,142 using a single photo. We cannot measure their height error from this survey.

### Extra historical matches along cell edges

The 26 m buffer left some historical targets unused. We took additional matched points at the edges of cells in the north and east. We excluded every identifier from the earlier partitions, repeated positions, unusable heights and any window that could intersect a z19 image tile used in training or validation. The new scale calculation used positions and radii. We scored against these additional heights only after producing the new estimates. These points come from the same district and the same survey as the first comparison.

These 556 additional matches include 245 in the north and 311 in the east, spanning 108 cells. The neighbourhood model retained the saved estimate for 36. All 556 count in each column. One had already appeared in the consistency check, which used no historical heights. Excluding that tree gives 2.40 m for the map and 1.85 m for the neighbourhood model on 555 trees.

| Method | Mean absolute error | 90th percentile error |
| --- | ---: | ---: |
| Live map | 2.41 m | 4.76 m |
| Adjusted size in one photo | 1.96 m | 4.27 m |
| Aerial model in one photo | 1.85 m | 3.96 m |
| Adjusted size across photos | 1.96 m | 4.23 m |
| Aerial model across photos | 1.85 m | 3.99 m |

Compared with the current map, the aerial model using nearby trees reduced mean absolute error by 0.55 m, or 23%. Its paired 95% interval for the reduction was 0.37–0.73 m. Compared with size adjustment across photos, the reduction was 0.11 m with a 0.05–0.17 m interval. Compared with the original aerial model, mean error increased by less than 1 cm with an interval for the gain of −0.06 to +0.05 m. The evidence supports improved consistency across photos. It does not establish an accuracy advantage over the first aerial model.

On the 17 additional trees with historical heights of at least 20 m, mean error increased from 4.16 m on the map to 5.94 m with the neighbourhood model. At 27 Cambridge Road it increased from 1.48 m to 1.59 m on seven matches. These checks support keeping the live settings unchanged.

## Reproduce the local study

The normal ML environment runs the survey fit. The [training environment](../../scripts/ml/training/requirements-local.txt) runs the image experiment. Use the same register generation and original scene snapshots for both map checks. The cached import is offline. On a new machine, `task map:tree-heights` first fetches the public point grid. The image workflow has no network fallback.

```sh
task map:tree-heights -- --offline
task training:tree-heights
run=data/reviews/eyes/training/tree-heights/01e961d38a94ae3f
task training:check-tree-heights -- --run "$run"
check="$run/map-checks/43e7d7ab0a50f9b0"
task training:tree-aerial -- --run "$run"
model="$run/aerial/8db9a5fd0e3ef1d7"
task training:check-tree-aerial -- --model "$model" --check "$check"
frame="$model/map-checks/4725a629ae687ce0"
task training:check-tree-context -- --frame "$frame" --check "$check"
```

Use the printed directories if the input, code or environment changes. Each run publishes to a directory named from its report hash. Replaying identical inputs verifies the existing files. The local source index for this run has SHA-256 `776a246645069753f93c7614e8ec56cf906cc4d0acd485a7ff54980d9a4947e1`.

| Artifact | Contents |
| --- | --- |
| `$run/corpus.json` | Survey attribution, capture dates, raw page hashes, exclusion counts and per-cell membership |
| `$run/model.json` | Portable size and neighbourhood curves, bounds and support range |
| `$check/observations.json` | Snapshot bindings, unlabelled outline inputs, matched comparisons and the example lot |
| `$model/geometry.npz` and `$model/aerial.npz` | Numeric model arrays, with input hashes and feature names in `report.json` |
| `$frame/` | Per-view `predictions.jsonl`, input tile hashes, repeated views and the scored comparison |
| `$frame/neighbourhood/139c9669ecd67382/` | Per-view neighbourhood scales and estimates, additional reference identifiers, source hashes and the scored comparison |

For offline tests, run `node scripts/test-tree-height-import.mjs` and `node scripts/test-map-estimates.mjs`. In a Python environment with the training dependencies and pytest, run `python -m pytest -q --import-mode=importlib scripts/ml/tests/test_tree_heights.py scripts/ml/training/tests`. The tests exercise duplicate points, altered inputs, model replay, missing imagery, spatial exclusions and repeated views.

The cache and model artifacts live under ignored `data/` paths. No experiment writes to a scene, review, Fieldwork project, production model or training eligibility flag.
