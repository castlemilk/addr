# Inspect mapped water near a property

Use **Vicmap Hydro** to compare a registered lot with mapped water features. A site can touch a waterway without containing any mapped water area. To check flooding, inspect the [planning and flood study layers](site-explorer.md) separately.

## Try two properties

1. Open [27 Cambridge Road on the main map](http://127.0.0.1:3008/map?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&hydroLayers=hydrants). Expand the property panel on a phone. **Vicmap Hydro** shows ten hydrants within 150 m. Use **Fit features** to see them together. Select a point and choose **Measure from site** or pick the record from the list. **Inspect record** opens the selection in Site Design. The [nearest hydrant](http://127.0.0.1:3008/explore?view=design&address=29790&tool=hydro&hydroUfi=77486038) is 34.78 m from the lot. Choose **Measure gap** to see the nearest points, then **Full view** to return to the lot. Choose 30 m to see an empty search. The map cannot tell whether a hydrant works.
2. Open [121–123 Taylor Road](http://127.0.0.1:3008/explore?view=design&address=vicmap-addr-51696510&tool=hydro&hydroLayer=waterbodies&maxHydroDistanceM=0). Green Street Wetland accounts for 5,476.71 m² of this site and Green Street Sediment Pond for 862.03 m². Together they cover 6,338.74 m², or 40.15%. Toggle **Mapped water on site** to compare the hatched intersection with the original records. Choose **Show on map** to inspect the same layers at an angle. Water shapes use their plan positions. They carry no measured height or depth.
3. From [the six matching sites](http://127.0.0.1:3008/explore?view=sites&hydroLayer=waterbodies&maxHydroDistanceM=0&panel=results), try [267 Cambridge Road](http://127.0.0.1:3008/explore?view=design&address=vicmap-addr-51340690&tool=hydro&hydroLayer=waterbodies&maxHydroDistanceM=0). A small edge of Pembroke Wetland lies inside this site. The much larger source shape extends beyond it. **Matching sites** returns to the district selection.

[Compare the hydrant and road at 27 Cambridge Road](/map?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&surroundings=all&vicmapFeature=tr_road.51137562&vicmapVersion=5d3385db6c0fd1bda4d43270&elevation=1&pinDistance=1&hydroLayers=hydrants&hydroVersion=a206f39792b656db6ad3781c&hydroUfi=77486038). The teal dashed line runs 34.78 m from the registered lot boundary to the hydrant. The magenta line starts at the red address pin and runs 35.9 m to the mapped road line. The short blue line runs from the pin to the closest site edge. The measurements use horizontal distances. Neither the road line nor the hydrant locates a property connection.

On a phone, the folded property panel lists the two distances when the lines are too short for labels. **Copy link** keeps the selected UFI, layer choices and data version. **Clear record** removes the measurement and leaves the other layers on. Hiding its layer also clears the selection. A feature touching the site has no positive gap, so its record reads **Touches or overlaps site**.

The main map reads Hydro when requested. Changing the address keeps the water layer on and clears the previous record. A copied link opens the same record only if the property and water versions still match.

If the line disappears, check the folded panel on a phone or **Vicmap Hydro** on a larger screen.

| Phone message | What to check |
| --- | --- |
| **Water record unavailable** | The selected UFI falls outside the active layers or distance, or the record has changed. Clear the selection before choosing another. |
| **No water records in range** | The map loaded and found no records in the search window. Try [30 m at Cambridge Road](/map?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&hydroLayers=hydrants&maxHydroDistanceM=30). The nearest mapped hydrant is 4.78 m farther away. |
| **Water features hidden** | The search found records. Select a layer to see them again. |
| **Water layer unavailable** | Open the panel for the reason. If the version changed, choose **Use installed map** and check the record again. If the download is missing, [install the data](#install-and-verify) before retrying. |

The elevation profile can still work when a water layer is missing. [Open the profile and pin distance together](/map?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&elevation=1&pinDistance=1). The short blue measurement stays within the view of the longer A–B line.

## Search across the district

Choose **Vicmap Hydro** in **Map layer**. In **Filters**, try “within 30 m of a hydrant”, “within 0 m of a mapped water area” or “within 100 m of a Vicmap drain”. Review the fields before applying. Add a street, lot canopy threshold, block heat or flood filter to narrow the selection. The existing “within 30 m of a waterway” uses the [local Melbourne Water map](site-explorer.md#find-sites-by-drainage).

These are distinct sites among 9,917 on the 14 December 2026 snapshot. The distance columns are cumulative. One long feature can occur near many sites and an address can share a lot.

| Layer | Query value | Source features in window | Touches or overlaps | ≤ 30 m | ≤ 100 m | ≤ 150 m |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Streams | `streams` | 35 | 19 | 263 | 796 | 1,264 |
| Drains and channels | `drains` | 31 | 21 | 191 | 641 | 1,003 |
| Water areas | `waterbodies` | 37 | 6 | 63 | 223 | 372 |
| Dam points | `dams` | 51 | 18 | 30 | 176 | 349 |
| Hydrants | `hydrants` | 2,084 | 9 | 4,814 | 9,835 | 9,913 |
| Water tanks | `tanks` | 12 | 1 | 2 | 24 | 63 |
| Underground water pipelines | `pipelines` | 5 | 3 | 183 | 441 | 659 |
| Dam walls and wharves | `structures` | 4 | 1 | 2 | 3 | 3 |
| Map connectors | `connectors` | 40 | 40 | 325 | 1,124 | 1,749 |

The [Vicmap Hydro catalogue](https://www.land.vic.gov.au/maps-and-spatial/spatial-data/vicmap-catalogue/vicmap-hydro) describes the mapping. Dashed connectors join sections of the water map. A connector does not establish the presence of a pipe. A dam point gives no storage volume. The same hydrant can appear in provider records. Keep both source IDs and avoid adding the two inventories together. These data cannot establish the council pit network, property service connections, flow paths through pipes, physical condition or flood risk.

## Measure and export

- Distances start at the closest part of the registered lot, including detached pieces and the edges of holes. The address pin identifies the requested address. The distance calculation uses the full source geometry before clipping. A rectangular search window uses the smallest east and north scales in the district. The search finds the nearest pair of points in that frame and measures the horizontal gap using GRS80 scales at their midpoint. It applies the distance filter before rounding. Areas retain the register scale.
- **At site** includes edge contact. Only a positive polygon intersection adds area. **Mapped water on site** is the union of those intersections, counting overlaps once. Water areas include mapped lakes, wetlands, reservoirs and river polygons. They describe an outline, with no observation of water present today.
- **GeoJSON** in Site design includes the checked records within the selected distance. The map clips shapes to the rectangular search window. For a positive gap, the export gives `site_nearest_lon`, `site_nearest_lat`, `feature_nearest_lon` and `feature_nearest_lat` in WGS84. The ruler shows separation only. A touch or overlap has no ruler or endpoints. Use `clip_metres_per_deg_lon` and `clip_metres_per_deg_lat` to reproduce the 150 m padding. A line can become a MultiLineString. **Overlap GeoJSON** exports the separate union inside the lot, with its contributors. The [site export](site-explorer.md) instead gives the lot geometry and `hydro_` measurements. Never sum site areas across nested or overlapping registers to estimate district coverage.
- UFI identifies a version of a feature. PFI supports tracking the feature across versions. The displayed timestamp is `create_date_ufi`. These dates range from 2001 to 2026 and cannot confirm construction or inspection dates. Retain `feature_quality_id` as a source code, including zero. See the [Vicmap Hydro data model](https://www.land.vic.gov.au/__data/assets/pdf_file/0024/494511/Vicmap-Hydro-Data-Model.pdf).
- For code examples see [HTTP, Connect and MCP](property-api.md#read-public-vicmap-hydro). An unavailable snapshot or stale version returns an error. A valid layer with zero matches returns an empty list.

## Install and verify

The optional download requires only the public [watercourse lines](https://discover.data.vic.gov.au/dataset/vicmap-hydro-watercourse-line), [water areas](https://discover.data.vic.gov.au/dataset/vicmap-hydro-water-polygon), [water points](https://discover.data.vic.gov.au/dataset/vicmap-hydro-water-point), [structure lines](https://discover.data.vic.gov.au/dataset/vicmap-hydro-water-structure-line) and [structure points](https://discover.data.vic.gov.au/dataset/vicmap-hydro-water-structure-point). Source credit is Vicmap Hydro © State of Victoria, Department of Transport and Planning, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). addr selects, groups and clips the records. The download sends one fixed district window. No individual address or property outline is sent.

```sh
task map:hydro
task map:check-hydro
task map:check-hydro WEB_PORT=3008 -- --live
```

Use `scripts/ml/.venv/bin/python -m scripts.ml.vicmap_hydro` to rebuild offline from the original responses in `data/observations/mooroolbark/hydro/source`. Keep the responses for verification. The five pages returned 2,303 records. Four bounding boxes hit the window while the actual features missed it. The installed snapshot contains 2,299 records.

The independent check builds a Shapely spatial index from the full WFS geometries and registered lots. All 84,866 feature and site pairs agreed with the individual maps, including distances, clipped geometries, overlaps and record IDs. Of these, 195 touched or overlapped. For the other 84,671, the check verifies each endpoint against its source and the length against a GRS80 inverse geodesic. Another 435 address pins shared site results. The live option checks the 36 layer and distance combinations above through the local API, then checks each positive water intersection.

Moving from the old register scale to the local distance calculation changed 224 pairs at the 150 m cutoff. A second nearest-point calculation with the scale at the middle of the district agreed on all four thresholds. Switching to MGA2020 zone 55 changed 18 pairs at 150 m. The largest distance difference for the displayed features was 0.047 m. These checks measure projection sensitivity only. Physical accuracy requires independent site evidence.
