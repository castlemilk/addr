# Ground elevation in addr

## Read a slope

Search for **27 Cambridge Road, Mooroolbark** and turn on **Elevation**. Try the [map](/map?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&elevation=1), [profile](/explore?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&layer=elevation) and [3D Studio](/map?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&studio=1&elevation=1). The numbers below are estimates from the December 2026 local build.

| Reading | 27 Cambridge Road | Meaning |
| --- | --- | --- |
| Land slope | 9.7% downhill toward NNE | The fitted ground falls about 9.7 cm for every horizontal metre in that direction. |
| From street | 3.9 m fall over 39.6 m | A starts at the Cambridge Road lot boundary. B is the opposite edge along that line. |
| Ground range | 100.0–104.1 m AHD | Estimated lowest and highest ground anywhere on the lot, including its edges. |
| Mean elevation | 102.3 m AHD | Mean across interior ground samples. AHD is Australian Height Datum. |

A and B round separately. The underlying values are 104.04 and 100.19 m, so the difference rounds to 3.9 m. The graph stretches the vertical axis for readability. Drag along it or use the arrow keys to move the point on the aerial photo. **Profile CSV** includes the 22 samples, distances, coordinates and source. WGS84 GeoJSON keeps AHD readings in `groundMetresAhd` rather than treating them as ellipsoidal Z coordinates.

With **Elevation** enabled, tap a clear spot inside the visible lot outline to read the ground there. Try the nature strip with both layers on. On a 3D roof the reading refers to the ground vertically below the tapped surface. On a modelled tree it refers to the trunk. The object's own estimated height is shown separately. Tapping an original contour shows its source level.

Compare [32 Sheldon Avenue](/map?address=50998190&addressUuid=vicmap-addr-50998190&elevation=1&street=1), where the ground rises inland. At [6 The Centreway, Ringwood](/explore?address=15912&addressUuid=9be74790-58d5-40fb-ba20-75230b9c8a56&layer=elevation) the line follows the slope because no supported street edge is available. [Compare land slopes](/explore?view=area&suburb=MOOROOLBARK&metric=grade) to see coverage and missing results together.

## Evidence and limits

[Metro contours and ground points](https://discover.data.vic.gov.au/dataset/vicmap-elevation-1-5-contours-relief) from Vicmap Elevation © State of Victoria, Department of Transport and Planning, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). addr clips and interpolates this data and derives profiles and slopes. Retain the attribution and identify these changes when sharing results.

[Victoria's source notes](https://www.land.vic.gov.au/maps-and-spatial/spatial-data/vicmap-catalogue/vicmap-elevation) date the Melbourne Water mapping to the 1970s and 1980s. They give vertical accuracy of ±0.5 m for 1 m contours and ±2.5 m for 5 m contours. These describe the original mapping. Interpolation, alignment with newer imagery and later changes such as cut and fill add uncertainty. A current survey is needed for construction or drainage decisions. The model cannot establish slab heights, retaining walls or flood levels.

The local release `678512ed7f9cdff1` covers parts of eastern Melbourne in two study windows. Of 38,686 searchable address records, 24,255 have elevation, 24,196 have a continuous profile and 6,737 have a street profile. These represent **22,078 distinct mapped outlines** with elevation. The SQLite index includes additional surfaces that have no unique address link. Count the linked records after removing exact district duplicates when reporting search coverage.

## How the ground is estimated

1. Read `el_contour_1to5m` and `el_grnd_surface_point_1to5m` from the frozen Vicmap pages. Check the sequence of feature identifiers, total count, coordinates and page hashes. Keep the original contour geometry for drawing.
2. Sample the contour lines at intervals of up to 5 m. Drop collapsed lines and conflicting observations at identical coordinates. Triangulate the heights, rejecting triangles wider than 80 m or spanning over 5 m vertically. Sample at Web Mercator pixel centres on a 256-pixel tile grid at zoom 16, about 1.89 m here. Grid spacing and stored centimetres are independent of source accuracy.
3. Match the exact registered boundary by SHA-256. Require one valid polygon in the window, a bounding box of at most 120,000 cells, eight or more interior samples and support for every sampled edge and interior point. Withhold unbracketed level patches, thin slivers and unstable fits. Missing data stays unknown.
4. Fit a plane by least squares in local metres. Report a downhill direction only if grade is at least 1.5%, relief at least 1 m and the plane explains at least 55% of the variation. For the street profile, start midway along the longest supported frontage and move into the lot at right angles. For the slope profile, cross the interior in the fitted downhill direction. Without either, try the longer of the centred east–west and north–south lines. Require a continuous section of at least 5 m. Stop at courtyards and gaps.
5. Use the same grid for the map, Studio and the exported profiles. The map displays relief in 3D at zoom 16 and closer. The 2D view keeps the contour drawing. MapLibre uses raster elevation tiles at zooms 14–16 with an exaggeration of 1. Nearest-value padding is limited to display tiles. All readings use the original mask. A failed grid or tile request leaves the profile and level model available with **Retry**.

The building uses one base elevation estimated from the perimeter with clearance for its eaves. Walls extend down to meet the hillside. The roof planes and mounted panels keep their relative geometry. Trees use ground at their roots and paving follows the surface. Studio requires coverage across its frame. **Estimate surface depth** is a separate, image-based option. The compact landing preview uses the site's fitted plane. Building GLB exports stay in local metres without terrain. See [3D placement and export](address-3d.md).

## Rebuild the local estimates

Start with the [property registers and street frontages](property-explorer.md#reproduce-the-indexes). The first source step reads public data over the network. Reuse the cached pages with `--offline` on later runs. The indexer reads local files only.

```sh
task map:elevation-sources
task map:elevation-sources -- --offline
task map:elevation
task map:check-elevation -- --near 145.31252289 -37.79043961
task map:check-elevation -- --region ringwood
node scripts/test-elevation.mjs --coverage
task verify:elevation WEB_PORT=3091
```

Snapshots and their manifests are under `data/vicmap/elevation/<region>/<digest>/`. The indexer replaces `data/property-register/elevation.sqlite` atomically after validation. Use `--output` to test an alternate file. Rebuild after changing the source data, register or street frontages. A missing index leaves the other property layers usable. The API checks the requested release so a tab cannot silently mix old profiles and new terrain. Both source and generated data stay outside Git.

## Check the estimates

The optional `--coverage` check follows every address through the app's property lookup. On this build, 27,825 distinct profile lines contained 516,349 samples. The largest difference when resampling the display model's raw grid was under 6 mm, consistent with centimetre rounding. This tests the software's coordinate conversion and storage.

The build first fits contours alone and checks unused spot heights. It then includes the points for rendering. For a separate test, `map:check-elevation` removes entire contour levels, uses no spot heights and predicts one midpoint per valid held-out segment. Run with `--fold 0` through `--fold 4` to cover every level. Unsupported predictions are excluded and counted as gaps.

| Window | Spot checks | Median / 90th percentile absolute error | Contour midpoints checked across five runs | Median error by run | Worst midpoint |
| --- | --- | --- | --- | --- | --- |
| Mooroolbark | 92 of 106 | 0.40 / 0.90 m | 12,573 of 13,725 | 0.149–0.170 m | 2.921 m |
| Ringwood | 83 of 84 | 0.41 / 0.80 m | 6,985 of 7,718 | 0.150–0.167 m | 1.578 m |

Near Cambridge Road, withholding the 102 m level yielded 101.94 m at the nearest point on that line. The largest spot mismatch was 2.1 m at Ringwood point 33776. These tests check the reconstruction of a historical source. A recent, independent bare-earth survey would allow a present-day comparison.
