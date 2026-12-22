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

## Trace a street section

[Open 27 Cambridge Road in Explorer](http://127.0.0.1:3008/explore?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&layer=elevation&section=1). In **Street & runoff**, select a row, drag along the chart or use its arrow keys. **View in 3D** opens the same line on the [navigation map](http://127.0.0.1:3008/map?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&lat=-37.79043960571289&lon=145.3125228881836&section=1). The elevation cursor follows the ground under the building. The map draws it above the roof for visibility. Turning off **Street section** restores the usual A–B profile if **Elevation** is on.

At the midpoint of Cambridge Road the estimated ground falls about **2.0 m over 42.9 m** from the road centreline to the first mapped building. About 0.9 m of that drop occurs before the front boundary.

| Intersection | Distance from centreline | Estimated ground, m AHD |
| --- | ---: | ---: |
| Cambridge Road, UFI 51137562 | 0.0 m | 104.9 |
| Estimated nature strip | 2.4–28.9 m | 104.9 at start |
| Possible footpath | 24.1–25.8 m | 104.2 at start |
| Mapped trail, UFI 67112028 | 26.2 m | 104.1 |
| Lot boundary | 28.9 m | 104.0 |
| Building footprint | 42.9–51.2 m | 102.9 at start |
| Far boundary | 68.5 m | 100.2 |

The measurement follows a straight line perpendicular to the frontage. It uses the first continuous interior span of at least 5 m that starts within 1 m of the chosen frontage. Holes, shared edges and tangencies can interrupt or prevent a section. The road must match the stored Vicmap PFI and name, have one intersection 4.5–38 m outside the front and have no intervening part of the lot. Without a match, the section starts at the supported strip edge or front boundary. Trail lines and possible footpaths have separate sources. A mapped trail need not coincide with the inferred path.

Move the slider or select a different street on [34 Kipling Avenue](http://127.0.0.1:3008/explore?address=28374&layer=elevation&section=1&frontage=1). At the midpoint the Campbell Street line misses the building. The Kipling Avenue line reaches it. No building drop is shown if the section misses, a footprint is unsupported or a height is missing along the way. These historical contour estimates cannot determine kerbs, steps, current earthworks, door thresholds or finished floors.

### Trace water arriving from outside

Turn on **Runoff**. Blue cells show the exterior ground whose downhill paths enter the lot. Select a path or a source cell to see the entry and where its longest branch stops. Orange edges show exactly where contributing ground reaches the study limit. Try a wider window if one is available. Blue paths are potential routes even at zero water. Switching the section off, moving it or choosing a different frontage leaves the terrain calculation alone.

Use **Visible layers · GeoJSON** to inspect a path in GIS. The `rank` property matches the path number on screen. Its `id` joins the entry to the corresponding route, source cell groups and any window edge segments (`cutoff`) in the same export. Changing windows can change both numbers.

| Local example | What to check |
| --- | --- |
| [27 Cambridge Road](http://127.0.0.1:3008/explore?address=29790&layer=elevation&runoff=1) | At 10 mm after losses, 175 cells × 4 m² × 10 mm give 7,000 L at 20 entries. Paths carrying 3,880 L stop at a footprint. Both windows give 700 m². |
| [16 Cambridge Road](http://127.0.0.1:3008/explore?address=30288&layer=elevation&runoff=1&marginM=80) | The 40 m window cuts off contributing ground at 1,988 m². The 80 m window gives 2,176 m². Compare the two estimates of 19,880 L and 21,760 L separately. |
| [7 Erang Court](http://127.0.0.1:3008/explore?address=30839&layer=elevation&runoff=1) | Grid placement matters here. Expand the range under 14,320 L. Moving the 2 m grid one metre east changes the result to 34,680 L at the same 10 mm input. |
| [6 The Centreway](http://127.0.0.1:3008/explore?address=15912&layer=elevation&runoff=1) | The 40 m window is supported. There is no supported frontage here and the 80 m window has gaps. |
| [34 Kipling Avenue](http://127.0.0.1:3008/explore?address=28374&layer=elevation&section=1&runoff=1) | Surrounding terrain gaps prevent routing, even though the section and the independent [site rain balance](site-design.md) are available. |
| [19 Carlinga Drive](http://127.0.0.1:3008/explore?address=10290&layer=elevation&runoff=1) | No path enters at any of the four grid positions. This cannot rule out flooding. |
| [5 Morack Road](http://127.0.0.1:3008/explore?address=10003&layer=elevation&runoff=1) | Nine of 15 paths stop at equally steep downhill slopes. The highlighted edge lets you see which paths may have upstream sources outside the window. |

**How to interpret a path**

1. The grid is centred on the registered outline's bounding box so two unit pins do not shift it. Each side extends outwards by 40 or 80 m, snapped out to 2 m steps. A one-cell collar supplies neighbours. The routing limit is 192 m along either axis of the lot. A missing corner in any bilinear height sample withholds that window.
2. The direction rule uses the steepest of the [eight neighbouring slopes](https://hydrology.usu.edu/taudem/taudem5/help53/d8flowdirections.html) with diagonal distances accounted for. The implementation uses integer millimetres for reproducible comparisons. It leaves depressions unfilled and stops at flats and equal steepest descents.
3. Each exterior cell centre contributes four square metres once. Intersecting the segment with the lot catches crossings between centres. A route stops at the first building footprint, lot exit, low point or tied descent. An exit followed by another entry does not count twice. The exterior total equals contributing, stopped and departing cells combined.
4. Water input is **mobile depth after losses** over this exterior ground. One millimetre over a square metre gives one litre. The base total excludes interior rainfall and all land beyond the window. When contributing cells touch the window edge there may be [unseen sources upstream](https://hydrology.usu.edu/taudem/taudem5/help53/D8ContributingArea.html). The two windows overlap. They are alternatives.
5. The sensitivity check repeats the calculation with the window shifted by 1 m east, 1 m north and 1 m in both directions. At 27 Cambridge Road the four positions yield 700, 688, 668 and 648 m². Expand the range below the headline volume to see all four areas and volumes. At zero water, the range shows areas instead. The range represents these grid placements alone. It cannot establish an error bound on real flows.

Heights come from 1970s–80s contours and spot heights. The bare-ground routing ignores drains, walls, local obstructions, channel capacity, travel time and infiltration patterns. Contact with a footprint indicates where a terrain path stops. It cannot establish water entering a building, flow rate, inundation depth or flood risk. Do not sum these volumes with the design rain balance.

### Follow connected upstream ground

Enable **Trace farther upstream** in a runoff view where contributing cells reach the window edge. On the same 2 m grid, addr works back from the known entry paths. An adjacent uphill centre joins only if its unique steepest downhill step leads to the current centre. The algorithm reads terrain tiles from the same release on demand. An unresolved cell with missing heights stops that branch. Ties and flats stop under the same rule as the base window.

The extension counts new exterior sources once, including cells that leave and return to the window before their first lot entry. Green shows the extra ground. Orange marks where the base window ends. The extended volume includes the base. The two window buttons and the four placement tests retain their original totals. The search reports gaps and limits at 1,000 m from the lot centre or 50,000 additional centres. Even an uninterrupted search describes only the mapped bare terrain under these rules.

| Local example | Base | With connected paths |
| --- | ---: | ---: |
| 27 Cambridge Road · 40 m | 700 m² | 700 m² |
| 16 Cambridge Road · 40 m | 1,988 m² | 2,176 m² |
| 7 Erang Court · 40 m | 1,432 m² | 2,320 m² |
| 152 Lincoln Road · 80 m | 5,120 m² | 7,052 m² |

The independent check in `scripts/ml/verify_ground_section.py` walks forward from every exterior cell on larger fixed grids and compares each source and its first-entry ID. On the local release, 3,062 contributing cells matched on these four sites. A fifth case at 43 Morecroft Avenue has terrain gaps. This checks the routing implementation against the installed raster. It cannot verify the ground or the path of a real event. [Record dated site evidence in Fieldwork](../annotation/property-data.md#what-can-be-checked) to compare an observed entry point with the model.

### Check the local build

- `task verify:ground-section WEB_PORT=3008` checks the local property service, raw elevation raster, section marks, Shapely intersections and individual cell routes. Browser checks cover keyboard and touch, camera position, plan and 3D picks, address history, exports, tied slopes, empty grids, slow requests, outage recovery, stale sources and reload. The worked road match needs [Vicmap Transport](property-explorer.md#inspect-nearby-records-and-download-a-layer) installed.
- `task map:check-ground-section` walks the address catalogue once per surface key. On 14 December 2026 the local register had 24,255 address records over 22,078 distinct estimated surfaces. The default section worked on 8,115 surfaces, with 8,075 matched roads. Of those sections, 6,439 reached a supported footprint. The 40 m grid worked on 21,140 surfaces, with both analyses available on 7,727. The 80 m comparison worked on 20,064.
- At 16,716 sites, contributing cells touched the edge of the 40 m window. Widening the window to 80 m brought the contributing cells fully inside at 4,685 of those sites. At 11,184 sites the cells still touched the edge. The remaining 847 lacked continuous ground for the wider check. An orange edge in the wider view is a reason to look farther upstream.
- The [API and MCP guide](property-api.md#read-a-street-section-and-surrounding-runoff) describes export fields, index conventions and replay. Agreement with the underlying raster checks the calculation. Only independent observations can test present-day conditions.

## Compare survey marks with the terrain

Open [27 Cambridge Road with PM 68 selected](/map?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&elevation=1&surveyMarks=1&markUfi=52351907). Turn **Survey marks** on or off independently of **Elevation**. **Fit all** shows the records within 250 m of the address pin. Select a marker or its name in the list. The [elevation profile](/explore?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&layer=elevation) also has a list under **Survey marks**. **Show on map** opens the selected record. **Save marks** downloads all the nearby records with their source and version.

Choose **Show on plan** to [fit PM 68 and the pin](/explore?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&layer=elevation&markUfi=52351907). **View plan** brings the drawing into view from the list. The line shows a horizontal distance. **Fit site** returns to the lot and **Fit pin and mark** restores the wider view. Where the aerial image covers only part of the view, the plan opens with a street background. Switch to **Aerial** to check the available photo. **Show on map** and a page reload retain the selected mark.

| Mark | Distance from the pin | Published mark height | Estimated ground at the mark | AHD class | Height method |
| --- | ---: | ---: | ---: | --- | --- |
| MOOROOLBARK PM 240 | 52.11 m | 105.60 m AHD | 105.00 m AHD | Estimated | Unknown |
| MOOROOLBARK PM 68 | 211.44 m | 111.62 m AHD | 111.37 m AHD | Levelled | Spirit levelling |

Both offsets from the ground are unknown. The mark can sit above or below ground. The comparison cannot establish a terrain error, a floor height or a gauge datum. Even at the [two nearly coincident marks on Maroondah Highway](/map?address=425118297&addressUuid=vicmap-addr-425118297&surveyMarks=1&markUfi=52392202) both mark heights are estimates. Their positions are about 40 cm apart, yet their published heights differ by 1.458 m. Use the list to inspect each record. No mark or offset modifies the terrain, water model or 3D geometry.

Victoria’s [Survey Marks Enquiry Service](https://www.land.vic.gov.au/surveying/services/survey-marks-enquiry-service) classifies the horizontal position and the height separately. An adjusted horizontal position can have an estimated height. For the 128 marks in the district extract, the [survey symbols](https://landusevictoria.atlassian.net/wiki/spaces/LW/pages/3395059761/Details%2Bon%2Bsurvey%2Bmarks) have these meanings.

| SMES symbol | AHD height class | Marks in extract | Address pins with a mark in this class within 250 m |
| --- | --- | ---: | ---: |
| SST | Estimated | 59 | 4,005 |
| SCT | Levelled | 62 | 2,527 |
| ASCT | Level-adjusted | 7 | 198 |

A pin can have marks of several classes. At [255 Cambridge Road](/map?address=51341104&addressUuid=vicmap-addr-51341104&surveyMarks=1&markUfi=52351966), PM 249 is 42.39 m away. Expand **Survey record** to see its ASCT symbol and published vertical uncertainty of 0.017 m. That value describes the mark alone. The height above ground is unknown. The [lot profile](http://127.0.0.1:3008/explore?address=51341104&addressUuid=vicmap-addr-51341104&layer=elevation) is unavailable at this shared site, but the ground estimate at the mark is 111.77 m AHD.

### Install and check the marks

[Survey Control Mark Point](https://discover.data.vic.gov.au/dataset/vicmap-position-survey-control-mark-point) from Vicmap Position © State of Victoria, Department of Transport and Planning, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). addr filters and reprojects the public `smes_full` records and samples the historical terrain separately. [Survey Marks Enquiry Service](https://www.land.vic.gov.au/surveying/services/survey-marks-enquiry-service) provides the state record.

```sh
task map:survey-marks
task map:check-survey-marks
# With the local app and terrain running
task map:check-survey-marks WEB_PORT=3008 -- --live
ADDR_EXPECT_SURVEY_MARKS=1 task verify:elevation WEB_PORT=3008
```

The download covers the Mooroolbark study window. Use `scripts/ml/.venv/bin/python -m scripts.ml.vicmap_position` to rebuild from the cached pages in `data/observations/mooroolbark/position/source`. The [property API](property-api.md#read-nearby-survey-marks) leaves the field out if the snapshot is missing, fails verification or does not cover the search window.

In the 14 December 2026 snapshot, 128 of 1,557 records met the selection criteria. They had status `OK`, an AHD height, an adjusted state network position in GDA2020 and published horizontal uncertainty above zero and at most 0.1 m. Only seven provided vertical uncertainty and six had an offset. Horizontal uncertainty says nothing about the height.

Eleven selected feature points were closer to the older GDA94 coordinates. The importer uses the published MGA2020 zone 55 grid values for every mark. The [independent check](../../scripts/ml/verify_position.py) compared the converted positions with the published GDA2020 angles. The largest difference was 0.013 m. This checks coordinate conversion only.

The check also recomputes geodesic distances from all 10,352 active numbered district pins. Of those, 5,932 matched a total of 8,537 pin and mark pairs. The other 4,420 had no qualifying marks in the search window. Of the 73 distinct marks within reach, 72 had enough surrounding terrain samples to estimate ground elevation. The gap remains visible at PM 251. Of 8,537 pairs, 8,251 have terrain coverage at the mark. That includes 479 readings across 382 pins with no lot profile. The other 286 pairs all reference PM 251.

### Cross-check the Maroondah Highway marks

At [PM 416](/explore?address=425118297&addressUuid=vicmap-addr-425118297&layer=elevation&markUfi=52392202) and [MMB 11553](/explore?address=425118297&addressUuid=vicmap-addr-425118297&layer=elevation&markUfi=52446185), the estimated mark heights exceed the local ground model by 31.21 m and 29.76 m respectively. Two public sources checked on 14 December 2026 leave the cause unresolved.

- Both positions fall in a single cell of [Geoscience Australia’s national one-second DEM](https://services.ga.gov.au/gis/rest/services/DEM_SRTM_1Second_2024/MapServer). It uses [EGM96](https://elevation-direct-downloads.s3-ap-southeast-2.amazonaws.com/1sec-dem/1secSRTM_Derived_DEMs_UserGuide_v1.0.4.pdf). Compare relief within each grid separately. For the [district GeoTIFF](https://services.ga.gov.au/gis/services/DEM_SRTM_1Second_2024/MapServer/WCSServer?service=WCS&request=GetCoverage&version=1.0.0&coverage=1&crs=EPSG:4326&bbox=145.2929166666667,-37.8065277777778,145.3576388888889,-37.7543055555556&width=233&height=188&format=GeoTIFF), take the 5 × 5 window centred on that cell and sample the historical model at the same cell centres. Maximum minus minimum was 9.93 m on the national grid and 8.60 m on the local grid. Neither range establishes the height at either mark. National grid © Commonwealth of Australia (Geoscience Australia) 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- The [cached ICESat-2 ATL03 data](../../scripts/ml/heights_source.py) from [NASA OpenAltimetry](https://openaltimetry.earthdatacloud.nasa.gov/) contained 324,432 returns in the high-confidence series across 74 successful responses. The closest returns were 164.24 m from PM 416 and 164.26 m from MMB 11553 by GRS80 geodesic distance. Both came from beam `gt3l` on 24 September 2023. Confidence in a photon return does not identify bare ground.

Keep both marks as published. A recent independent bare-earth survey, mark offsets and a check for local earthworks are still needed.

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

On the [3D map at 27 Cambridge Road](/map?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&elevation=1) the roof, trees and terrain can load while street tiles are pending. If the elevation tiles arrive last, the models stay level until the map can draw the same ground. `task verify:elevation` delays each source in turn and checks the heights again when it returns.

With a link to [32 Sheldon Avenue](/map?address=50998190&addressUuid=vicmap-addr-50998190&elevation=1), the map can start about a kilometre from the address while the lookup completes. It waits for the camera to stop before requesting the model grid. Panning between the two sites keeps the same terrain tile source and replaces the local grid. The check reads 106.79 m at the Sheldon pin and 103.57 m back at the Cambridge pin. These values check the display against the installed elevation model. They do not establish surveyed heights.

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

## Check a newer elevation source offline

The [Vicmap DEM catalogue](https://www.land.vic.gov.au/maps-and-spatial/spatial-data/vicmap-catalogue/vicmap-elevation/1m-dem) lists licensed data. The [district footprint](https://services-ap1.arcgis.com/P744lA0wf4LlBZ84/arcgis/rest/services/Vicmap_1m_DEM_Footprints/FeatureServer/0/query?where=objectid%3D325&outFields=*&returnGeometry=false&f=pjson) identifies a 0.5 m product dated 13 November 2025. The footprint describes coverage. It contains no heights. The app still runs on the historical terrain.

Use an authorised local bare-earth GeoTIFF, a source record and independent surveyed ground points. The [checker](../../scripts/ml/dem_preflight.py) uses the existing [training environment](../../scripts/ml/training/requirements-local.txt) for Rasterio and performs no downloads.

```sh
scripts/ml/training/.venv/bin/python -m scripts.ml.dem_preflight local_dem.tif \
  --source footprint.geojson --checkpoints survey.csv
```

- Supply a north-up single-band raster in GDA2020 / MGA zone 55 (EPSG:7855), with heights in metres AHD. Pass a single provider feature or its attributes, including `filename`, `source_date`, `source_resolution` in metres, `horizontal_crs` and `vertical_crs`. For a custom record declare `"surface": "bare-earth"`. Check that the record identifies the supplied file and that the checkpoints are independent.
- Use the CSV header `id,easting,northing,height_ahd_m` with unique identifiers and positions. Coordinates must already be in the same survey grid. The window defaults to the district. Append `--bounds WEST SOUTH EAST NORTH` in MGA metres to test a smaller area.
- The JSON records file digests, valid and missing cell counts, signed residuals (DEM minus survey), bias, mean absolute error, RMSE, 90th percentile absolute error and the largest discrepancy. Sampling uses the terrain pipeline's bilinear interpolation at pixel centres. Points outside the window, at unsupported edges or next to missing heights are listed separately.
- The checker rejects a window with multiple supported centres whose heights all equal zero after applying band calibration. A single zero in a varied grid remains valid. A [national 5 m LiDAR coverage request](https://ecat.ga.gov.au/geonetwork/srv/api/records/22be4b55-2466-4320-e053-10a3070a5236) returned an unmasked zero array over Mooroolbark. The same service supplied varying values in central Melbourne.
- Exit code 0 means every requested centre and checkpoint had support. Gaps return 1 and invalid input returns 2. Inspect the residuals and the geographic distribution of checkpoints before considering a change. This command never replaces an index or enables a new layer.
