# What to build next in addr

Mooroolbark · 13 December 2026 · Local data review

**Start with a flood comparison for one address, then let people run the same question across a map selection.** A property analyst needs to know which part of the lot is mapped, whether a supported building outline intersects it, what is unknown and how to extract the evidence.

[Try 50 Kipling Avenue](http://127.0.0.1:3107/#pfi=50998375&clips=1&zoom=site) · [Show the 560 sites where the layers differ](http://127.0.0.1:3107/#pfi=50999134&flood=one) · [See district area totals](http://127.0.0.1:3107/#totals=1)

These links open the original review prototype. The observations and recommendations below describe that baseline. The follow-up [Site explorer](site-explorer.md) is integrated into addr, with [site queries and assessments](property-api.md#select-sites) in the Connect-Go service and read-only MCP. The Melbourne Water comparison is available only in the optional local release.

## 1. Show exactly what intersects a property

At 50 Kipling Avenue, 215.9 m² of an 873.3 m² lot falls within a Special Building Overlay. A separate Melbourne Water study covers 207.3 m². The layers share 202.6 m², so their combined area is **220.6 m²**. Both miss the supported 212.3 m² building footprint. The roof outline is a third geometry. The existing [property view](http://127.0.0.1:3091/explore?address=28345&addressUuid=bffe34cd-c9da-4ec6-8ea1-1f095a925d82&view=scenarios&scenario=flood) correctly withholds the water scenario because the surrounding terrain is incomplete. Both map checks can still be shown.

I compared [Vicmap planning overlays](https://discover.data.vic.gov.au/dataset/vicmap-planning-planning-scheme-overlay-polygon) and [zones](https://discover.data.vic.gov.au/en_AU/dataset/vicmap-planning-planning-scheme-zone-polygon) with the [Melbourne Water 1% annual exceedance probability layer](https://spatial.planning.vic.gov.au/server/rest/services/planning_flood_control/MapServer/11). All study matches came from Brushy Creek, study 4580, dated 1 February 2019 and accepted 6 May 2019, under existing conditions. Its 963 matches comprise 782 drain-only, 174 waterway-only and seven with both sources.

| What intersects the site | Distinct outlines | Example |
| --- | ---: | --- |
| Both layers | 679 | [50 Kipling Avenue](http://127.0.0.1:3107/#pfi=50998375&clips=1&zoom=site) |
| Study only | 284 | [13 Morelle Court](http://127.0.0.1:3107/#pfi=51235671&clips=1&zoom=site) has 854.7 m² in the study, including 162.7 m² of mapped building |
| Planning only | 276 | [7 Hyde Park Walk](http://127.0.0.1:3107/#pfi=50999134&clips=1&zoom=site) has 302.7 m² under a control |
| Neither layer in this snapshot | 8,678 | [27 Cambridge Road](http://127.0.0.1:3107/#pfi=50999467&tab=profile&zoom=site) still has measurable slope |

Of the 560 single-layer matches, 448 have at least 10 m² in that layer. In 19 of the 679 dual matches the two areas share less than 0.01 m². Show each clip, their common area and the source dates. A blank map cannot establish safety, study coverage, floor level or water depth. Link to [Melbourne Water property advice](https://www.melbournewater.com.au/building-and-works/flooding-information-and-advice).

**Building evidence is the first quality check.** Of 963 study matches, [305 intersect a supported building](http://127.0.0.1:3107/#bld=yes), [239 miss one](http://127.0.0.1:3107/#bld=no) and [419 lack one](http://127.0.0.1:3107/#bld=unknown). Those 419 include 216 boundary reviews, 124 shared sites and 79 without an observed building. I checked all 139 [Vicmap Building Polygon](https://discover.data.vic.gov.au/dataset/vicmap-features-building-polygon) features returned for the district window. None filled these gaps.

Start with [17 boundary checks](http://127.0.0.1:3107/#pfi=172866768&clips=1&bld=check&toggle=candidate&zoom=site) where an unconfirmed outline overlaps at least 100 m² of the study inside the lot. At 89 Brice Avenue, the candidate crosses the lot boundary. Check current imagery, building identity and shared titles before accepting a footprint. The threshold orders work only. The prototype keeps candidate geometry out of building statistics.

**Before rollout**, confirm redistribution rights for the Melbourne Water product. The [open statewide dataset](https://discover.data.vic.gov.au/dataset/victoria-1-annual-exceedance-probability-aep-flood-extents-open) has its own coverage and terms. Test new FMZ and FMO codes and schedules alongside FO, LSIO, SBO and UFZ in the [planning importer](../../scripts/ml/flood_planning.py). Keep the unknown-code check during [Victoria’s transition](https://www.planning.vic.gov.au/guides-and-resources/guides/planning-practice-notes/planning-permit-applications-under-the-new-flood-provisions).

## 2. Give the map, API and MCP one spatial query

[Run the worked selection](http://127.0.0.1:3107/#flood=any&grade=10&cover=10&strip=available). A match in either flood layer, slope of at least 10%, canopy below 10% and an estimated nature strip return **26 sites**. Three have a clip under 1 m² and five have zero detected canopy alongside at least five older tree points. These are review flags. The criteria illustrate a query, with no implied risk ranking.

- Use the [existing Protobuf service](../../proto/property/v1/property.proto) for a typed site query. Accept a box or polygon, multiple conditions, a snapshot identifier and a cursor. Match by positive intersection area, retain linked addresses and return explicit missing values. Start with whole-site measurements and label them clearly. Add measurements confined to the drawn area as a separate option.
- Reuse the [Connect-Go and Buf generation path](../../buf.gen.yaml) and [catalogue](property-api.md) for OpenAPI, the app and a read-only MCP tool. The current comparison ranks one metric. I checked that a `bbox` parameter is rejected with HTTP 400. Keep comparison compatible.
- Show counts for addresses, distinct site outlines and coverage separately. Preserve the source identifier, version, date, geometry type, units and evidence status in CSV and GeoJSON. Return totals for the entire selection across pages. Check the map, API, MCP and exports against the same 26 identifiers.

**Avoid double counting.** The installed Vicmap district has 10,352 numbered addresses on 9,917 distinct outlines. Of those outlines, [589 sit inside 116 others](http://127.0.0.1:3107/#pfi=201930573&address=nested&theme=overlap&zoom=site). Group addresses by site for row counts. Merge the selected geometry within each layer for area totals. Keep the overlapping local search register separate.

| District area | Sum of rows | Counted once |
| --- | ---: | ---: |
| Land | 10,759,139 m² | 10,419,351 m² |
| Planning controls | 556,341 m² | 539,230 m² |
| Flood study | 556,880 m² | 543,153 m² |
| Either flood layer | 737,665 m² | 714,998 m² |
| Estimated nature strips | 566,459 m² | 555,564 m² |

The combined 71.50 ha includes 17.18 ha in planning alone, 36.74 ha in both and 17.58 ha in the study alone. These areas describe mapped intersections within the selected sites.

## 3. Separate ground exports from simulation readiness

The [current terrain calculation](../../src/lib/scenarios/grid.ts) needs complete surroundings for scenarios. Of 9,917 site representatives, 8,754 pass. **Another 469** have usable ground throughout their lot, including 174 sites in either flood layer. Provide a lot-only export while retaining the surrounding terrain requirement for simulation. The review exposes 6,258,528 interpolated sample centres inside or on 9,223 outlines. Another 60 sites have slope without a supported grid and 634 lack elevation.

At [27 Cambridge Road](http://127.0.0.1:3107/#pfi=50999467&tab=profile&zoom=site) the profile falls 3.85 m in 39.57 m, with a fitted slope of 9.73%. Add street-to-entry sections with measured thresholds when available. Current [historical contours](https://www.land.vic.gov.au/maps-and-spatial/spatial-data/vicmap-catalogue/vicmap-elevation) give useful relief. The [existing reconstruction checks](ground-elevation.md) reported 0.40 m median and 0.90 m 90th-percentile error against withheld Mooroolbark spot heights. Avoid reading the centimetre display as survey precision.

The [Vicmap DEM footprint record](https://services-ap1.arcgis.com/P744lA0wf4LlBZ84/arcgis/rest/services/Vicmap_1m_DEM_Footprints/FeatureServer/0/query?where=objectid%3D325&outFields=*&returnGeometry=false&f=pjson) covers the district. It lists a 13 November 2025 source, 0.5 m resolution, GDA2020 and Australian Height Datum. I checked the footprint only. Obtain [licensed height data](https://www.land.vic.gov.au/maps-and-spatial/spatial-data/vicmap-catalogue/vicmap-elevation/1m-dem), align horizontal and vertical datums and validate against independent checkpoints before replacing the terrain.

## 4. Make the next visualisations answer concrete questions

| Question | Prototype finding | Next evidence |
| --- | --- | --- |
| Where could water reach? | [7 Hyde Park Walk](http://127.0.0.1:3107/#pfi=50999134&lab=flood&rise=0.25) changes from 44.47% to 87.10% connected ground when the hypothetical level rises from +0.25 to +0.50 m. | Keep this experiment separate. For depth and flow, seek event-specific levels, drain and culvert geometry, surveyed thresholds, [design rainfall](https://www.bom.gov.au/water/designRainfalls/ifd/ifd-faq.shtml) and observed-event validation. [Melbourne Water’s GIS Hub](https://www.melbournewater.com.au/services/melbourne-water-gis-data-hub) covers approved access. |
| Which ground benefits from trees? | At [16 Cambridge Road](http://127.0.0.1:3107/#pfi=51343261&tab=street&lab=duration), modelled crowns add at least three hours of shade to 564 of 732 m² of sampled open ground on 15 January, 08:00–17:00. | Check the [810 sites with conflicting tree evidence](http://127.0.0.1:3107/#pfi=51237405&theme=trees&trees=check&tab=street). Show shade hours separately from [neighbourhood heat data](https://www.planning.vic.gov.au/guides-and-resources/Data-spatial-and-insights/cooling-and-greening-melbourne-map). |
| Which way is sheltered? | At [28 Central Avenue](http://127.0.0.1:3107/#pfi=50998229&lab=wind&bearing=45), 35.81% of northeast sightlines are clear with modelled trees and 77.51% without them. | Compare eight directions against suitable [station wind roses](https://www.bom.gov.au/climate/averages/wind/wind_rose.shtml). The current geometry estimates neither wind speed nor turbulence. |
| What is along the street? | [27 Cambridge Road](http://127.0.0.1:3107/#pfi=50999467&tab=street&theme=strip&clips=1&zoom=site) has a 26.5 m estimated strip width versus a 4.25 m district median. The strip sits in the [road reserve](https://discover.data.vic.gov.au/dataset/vicmap-property-road-casement-polygon) and includes 35.2 m of [mapped trail](https://discover.data.vic.gov.au/en_AU/dataset/vicmap-transport-road-line). | Expose each edge, paving, crossings, trees and evidence quality. Of 5,502 estimates, 329 cover only some frontage segments. Verify kerbs and separate paved surfaces before estimating planting opportunities. |
| How much rain lands on the roof? | At 27 Cambridge Road, 10 mm falling on 321.53 m² of horizontal roof plan gives about 3,215 litres before losses. | Add a rainfall slider and per-facet catchments. Account for drainage connections, losses and tank capacity before reporting usable yield. |

## Evidence and limits

The prototype uses the installed district register `23db04d578e319d2`, planning `a8e3c32b972fa67c`, elevation `678512ed7f9cdff1` and streets `93a6c21c6d463928`. Study response SHA-256 begins `6baf9b36d4786fee`. The fixed window is 145.294 to 145.3564 east and 37.8055 to 37.7555 south. No address was sent to a third-party map service.

I matched all 24 returned study IDs to their attributes, repaired three invalid geometries and checked the results against a second calculation using the original unsplit polygons. Both calculations gave the same classifications. The cutoff was 0.01 m² per planning fragment and per combined study clip. Ninety sites had at least one clip below 1 m² on the shared measurement grid. The [separate planning map service](https://spatial.planning.vic.gov.au/server/rest/services/planning_flood_control/MapServer/1) changed one classification with a 0.013 m² sliver. Use a common projected coordinate system for production measurements, retain original values and flag tiny overlaps.

I verified every site export against its source outline and checked seven area totals on five selections against independent polygon unions. All eight current MCP tools ran over stdio. The existing planning query matched all 955 identifiers across ten pages. The [scenario code](../../src/lib/scenarios/simulate.ts) supplied the shade and wind examples. Shade duration uses hourly samples and half-weight endpoints with opaque crowns. No current field survey, flood model calibration or temperature measurements were performed.

Vicmap © State of Victoria, Department of Transport and Planning, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Study © Melbourne Water Corporation. Building source [Microsoft Global ML Building Footprints](https://github.com/microsoft/GlobalMLBuildingFootprints). addr clipped, combined and modelled the data for this private review.
