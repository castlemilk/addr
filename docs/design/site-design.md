# Test a change to a property

Open [34 Kipling Avenue](http://127.0.0.1:3008/explore?view=design&address=28374) in **Site design**. The aim is to compare two positions for a small extension, understand what each would cover and see how much rain it could collect. The site evidence stays read-only.

## Try it

1. In **Services**, switch between **Plan**, **3D** and **Cutaway**. Pick a line or choose a record to see the provider, ID and length inside the site. Open **Ground profile and crossings** and move the section. Dashed marks locate crossings along the section. Only the ground has a level.
2. Choose **Try 6 × 4 m**. With the local records installed the first placement touches a drain, an approved easement and a sewer branch. Choose **Try another 6 × 4 m**. The contacts disappear, while part of the footprint still intersects a flood control. Use **Undo edit** to return. The examples deliberately test different crossings and make no recommendation about where to build.
3. In **Rain**, keep 30 mm of rain and 10 mm of open ground retention. Compare **Existing** and **With proposal**. Change **Empty tank capacity** to 500 L. Only the 24 m² of new cover feeds the tank.

   | Scenario | Tank capture | Surface runoff | Change |
   | --- | ---: | ---: | ---: |
   | Existing | 0 L | 21,298 L | — |
   | New cover | 0 L | 21,538 L | +240 L |
   | New cover and tank | 500 L | 21,038 L | −260 L |

   The extra cover receives 720 L. It replaces ground that retained 240 L. The tank intercepts 500 L of that roof water. These are rounded event volumes, before routing, on the installed Mooroolbark release.
4. Under **With proposal**, select **One outlet**, then **Fit sketch**. Drag the blue dot along the roof edge, tap another edge or move the slider. The 220 L left after tank capture now enters one ground cell. Compare 0% (the first corner) with 50% (opposite corner on this example). The local model sends about 11,620 L and 11,561 L respectively past the site edge, with the rest of the 21,038 L staying on the grid. Set empty capacity to 0 L to model a full tank or 800 L to capture all 720 L. Choose **Distributed** to restore the original assumption.
5. In **Proposal**, change height, season or time. Switch to **3D** for the resulting shape and shade. **Fit sketch** centres the outline in plan. Drag its interior to move it or a corner to reshape it. **Redraw** starts a replacement. Place 3–64 corners inside the boundary and choose **Finish**. Invalid edits leave the previous shape intact.
6. Reload to restore the last valid sketch and its settings for this browser, address and district release. Local search and Vicmap share a draft only when the register verifies that they represent the same address. Other units at the same map pin keep separate sketches. **Clear** removes the footprint. **Reset** in Planning removes distance and exclusion settings. A replacement sketch starts with distributed roof runoff. **Undo edit** restores the previous outline and outlet together. **Export sketch** saves the proposed GeoJSON polygon and comparison values without utility geometries. **Use this data via API or MCP** gives a [reproducible request](property-api.md#compare-a-proposal). Keep any local evidence and derived files on the trusted machine.

### Reopen an earlier draft

After a map release changes, open the same address in the original browser. With no current sketch, surface, setback or edit history, expand **Drafts from earlier map releases**. **Copy draft** brings forward the compatible inputs and recalculates the comparison on the current terrain and evidence. Check the new planning codes, service contacts and estimates. The earlier local copy stays intact. A different unit at the same pin keeps its own draft. Invalid or off-site outlines are excluded by the [draft reader](../../src/lib/design/draft.ts).

## Check water from outside the lot

Open **Rain → Surrounding runoff** to inspect the [terrain beyond the boundary](ground-elevation.md#trace-a-street-section). Site design accounts for rain falling on the lot, including the proposal, retention and tank storage. The surrounding calculation starts on exterior cells and uses an independent hypothetical depth after losses. It does not inherit the gauge day or simulate discharge through drains. Keep the estimates separate. A site with enough terrain for a design can have gaps in the surrounding grid.

## Explore recorded rain

Open [34 Kipling Avenue during the October 2022 event](http://127.0.0.1:3008/explore?view=design&address=28374&tool=storms&rainDate=2022-10-26&gauge=229249A&through=8), or choose **Recorded rain** in **Rain** or the drainage map. The date is the end of the reporting day. In this example the gauge day runs from 25 October at 09:00 to 26 October at 09:00. All gauge times use AEST (UTC+10), including summer. The weather station columns also show Melbourne daylight saving time when applicable.

1. Choose a station using its numbered marker or row. The orange dot marks the registered address. Distances are straight lines. Rain on the property can differ, even when a gauge is close.
2. Select a day in the monthly strip, use the date field or try a Brushy Creek example. Select **Wettest hour** for 16:00–17:00 on 25 October. The gauge recorded 41.8 mm that hour and 45.4 mm since 09:00. Move the slider or use the arrow keys. **Full day** brings the total to 57.4 mm.
3. Choose **Test on site**. With the 6 × 4 m example and 500 L free in the tank, the extra roof would collect 1,089.6 L by 17:00. The first 500 L fit, leaving 589.6 L of overflow. The full day gives 877.6 L of overflow. At 10 mm open ground retention, total surface runoff falls by 260 L compared with the existing site in either case.
4. Switch to **Manual rain** to recover your previous manual amount. The link keeps the checked station, date, hour and archive version. The draft stays in this browser. Share the report or [API request](property-api.md#replay-recorded-rain) to include the sketch and settings.
5. Choose **View rain by facet** for the reconstructed roof. At [27 Cambridge Road](http://127.0.0.1:3008/explore?view=design&address=29790&tool=storms&rainDate=2022-10-26&gauge=229249A&through=8), 45.4 mm on a 321.53 m² roof plan gives about 14,598 L before losses across 11 faces. The site balance uses 245.23 m² of building footprints from the site register. The mesh estimate and the footprint have different sources and can overlap. Never add their volumes.
6. Choose **Wind and air at this hour** to see the nearest weather stations at the start and end of that interval. [At 27 Cambridge Road](heat-and-wind.md#replay-a-storm-hour), test the observed wind bearings and return to the selected gauge hour. Station reports are separate from the uniform rain applied to the site. Missing weather never blocks the rain chart.

**Find station highs** lists up to five daily totals, wettest clock hours and creek samples for the current station across the installed periods. Choose a row to open that hour. Only positive rain on checked days is ranked. The creek list can include dates with missing or suspect rain. Each list keeps one entry per reporting day and breaks ties in favour of the earlier time. Times for hourly rain mark the end of the interval. The date in the calendar can be a day later because the reporting window closes at 09:00.

Check the year table before interpreting a high. At Brushy Creek, the archive has checked rain for 227 of 365 days in 2022 and 27 of 365 in 2025. A day with a single valid creek sample counts under **Level**. Higher readings may be missing. These lists cannot establish trends or flood frequency. **Station highs CSV** includes these lists, the reporting dates, exact times, units, rain status and source version. With creek flow installed, a fourth list covers only full days of checked flow.

The site test applies one uniform depth. Each hourly result uses the amount accumulated since 09:00. The ground and tank each have one allowance for the whole event with no drawdown. The flow arrows route that total over the available terrain. They do not simulate arrival times, drainage capacity or flood depths. Creek heights use each station’s own reference point. The app neither compares absolute heights across gauges nor infers a connection between a creek and a property.

The **Rain** view has individual switches under the scene and in **Layers**. **Ground flow** shows sampled directions on the terrain. **Main exits** marks up to five separated places where the model sends water off the lot. **Water remaining** shades cells with water left on the surface. **Estimated roof** toggles the separate roof mesh. In 3D the roof can hide the ground, so turn it off or use **Plan** to see beneath it. The directions do not represent gutters or pipes. Changing these switches leaves the water balance and exported grid intact.

At 27 Cambridge Road look for the fall from about 104.1 m AHD to 100 m AHD. At 34 Kipling Avenue the same checked 45.4 mm leaves about 16,600 L on the existing terrain with 10 mm retention. Only layers with visible results are offered. At 18 Kipling Avenue partial terrain supports the plan and volumes alone.

**Compare gauges** repeats the same lot, sketch, retention and free tank space at each station with checked rain. Select any station name to change the chart while keeping the hour and draft. With the example above, three of four gauges qualify at 17:00 on 25 October. Bungalook Creek is held because the total differs from the interval sum.

| Station | Rain since 09:00 AEST | Gross rain on the lot | Overflow from the proposed 24 m² roof |
| --- | ---: | ---: | ---: |
| Brushy Creek · Mooroolbark | 45.4 mm | 45,580 L | 589.6 L |
| Olinda Creek · Lillydale Lake | 75 mm | 75,298 L | 1,300 L |
| Olinda Creek · Mount Evelyn | 22.4 mm | 22,489 L | 37.6 L |

These alternatives show how the choice of gauge affects the calculation. Rain on the property could fall outside those values. Only the selected result goes into the terrain view.

**Hourly CSV** covers all 24 hours at the selected station, including measured interval rain, cumulative rain, quality, the time of each hourly high, sample counts and supported site balances. **Gauge GeoJSON** includes the four stations and the selected address as WGS84 points. For a checked selection, it includes the site assumptions and checked station balances. `end` closes the full day. `throughEnd` closes the chosen interval. The selected design request includes the current sketch if drawn. **Facets CSV**, **Export sketch**, **Export cells** and **Save HTML** carry the recorded source when used. [Connect, HTTP and MCP](property-api.md#replay-recorded-rain) can replay a reference without a browser.

### Check a reading before applying it

Only days with quality A (code 10) on the published total and all interval readings, at least one reading, and an equal sum are candidates. Each rain interval includes its end time and excludes its start. Only a checked series can supply model inputs. Daily values from other quality classes remain visible. The level chart shows the earliest highest accepted sample per hour. Hatching marks hours without one.

| Case at Brushy Creek | Expected result |
| --- | --- |
| [5 October 2022](http://127.0.0.1:3008/explore?view=design&address=28374&tool=storms&rainDate=2022-10-05&gauge=229249A) | The checked zero can be applied. |
| [25 November 2023](http://127.0.0.1:3008/explore?view=design&address=28374&tool=storms&rainDate=2023-11-25&gauge=229249A) | 11.8 mm published and 12.8 mm summed. Neither is applied. |
| [5 February 2011](http://127.0.0.1:3008/explore?view=design&address=28374&tool=storms&rainDate=2011-02-05&gauge=229249A) | The gauge level peaked at 2.87 m at 08:18, consistent with the [VICSES Mooroolbark guide](https://www.ses.vic.gov.au/documents/8655930/9320235/Mooroolbark%2BLocal%2BFlood%2BGuide%2BLFG.pdf/a2571f89-6245-1c44-693a-5893e36f28e3). The 3.6 mm total is held for review. Three other stations recorded 104.4–123.6 mm. |
| [6 February 2011](http://127.0.0.1:3008/explore?view=design&address=28374&tool=storms&rainDate=2011-02-06&gauge=229249A) | The daily total is missing. Level samples remain visible. |

The neighbour check is an addr screening rule. A candidate is held when all three other stations pass the first checks, each reports at least 50 mm more rain and the candidate is less than one tenth of each. No correction is inferred. A nearby gauge can experience a different storm.

### Compare creek levels and flow

Open [Winter flow at Brushy Creek](http://127.0.0.1:3008/explore?view=design&address=28374&tool=storms&rainDate=2022-08-23&gauge=229249A&through=15&creek=flow) or use **Find station highs → Creek flow**. The highest checked hourly mean on a complete day in this snapshot is 6.827 m³/s from 23:00 on 22 August 2022 to midnight. The 24-hour mean was 2.26 m³/s. The slider stays on the same hour when switching between **Creek high** (highest sample in metres) and **Mean flow** (average discharge in cubic metres per second). Reload keeps the selection.

At [17:00 on 25 October 2022](http://127.0.0.1:3008/explore?view=design&address=28374&tool=storms&rainDate=2022-10-26&gauge=229249A&through=8&creek=flow), the level reached 3.109 m. The provider marks this hour's flow as an estimate, code 110. The app leaves four hourly gaps this day, withholds its daily mean and omits the day from the flow ranking. Rain checks are independent. **Test on site** still applies 45.4 mm. The map's **Ground flow** arrows describe the terrain scenario. Creek discharge never enters that calculation. A nearby creek can drain a different catchment. No stage-to-flow relationship, water depth or arrival time at the lot is inferred.

**Hourly CSV** gives the selected gauge's interval start, hourly and daily mean flow, quality codes, check results, coverage and flow version. The same fields for the chosen hour belong only to the selected station in **Gauge GeoJSON**, even if rain is held. The other three gauges have separate records. [Read flow over the API](property-api.md#read-creek-flow).

### Why creek height stays separate from ground elevation

The [Victorian Water Measurement Information System bulk download](https://data.water.vic.gov.au/how-explore-data) included `SW Metadata.csv` with 1,772 distinct site IDs. In the copy served on 14 December 2026, the ZIP response reported a last modification date of 24 January 2026 UTC. The CSV had SHA-256 `9a729b364bb49c5bcbfa9c678a9c44ea5fccb88317bc42fda01ad1ef052531d2`. Compare the six-digit site ID before the station suffix. None matched 229249, 229672, 229690 or 228369. Similar names at Wonga Park (229252), Yering (229258) and upstream of Hull Road (229416) are water-quality sites. All three leave `Gauge Zero (mAHD)` blank.

The Bureau’s [water level metadata guide](https://www.bom.gov.au/water/standards/datacollection/documents/cat1a_metadata_element_list.pdf) distinguishes the type of reference from its elevation. Gauge zero needs a measured elevation in the same vertical datum as the terrain, valid at the observation date. A level in metres relative to a station cannot be subtracted from an elevation in metres AHD without that reference. The screen keeps the gauge reading in its own units. Even a confirmed reference would still need observed flood boundaries and hydraulic connections to relate the creek to a particular property.

### Install and verify the gauges

The archive is optional and separate from the private utility and study files. Run the following from the repository root after `task setup:ml`.

```sh
task map:rainfall
task map:check-rainfall
```

The first task downloads missing WaterML files for fixed station IDs only. It reuses the compressed originals in `data/observations/mooroolbark/waterml`. Run `scripts/ml/.venv/bin/python -m scripts.ml.rainfall` to rebuild from those files offline. The worker checks the SHA-256 of `rainfall.json` against `rainfall.sources.json`. The first 24 hex digits identify the archive. A changed archive invalidates links to earlier readings. The address and any edits stay local.

With the local app running, `task map:check-rainfall WEB_PORT=3008 -- --live` adds one read-only API request per date. It rotates 34 Kipling Avenue and 27 Cambridge Road, verifies station summaries and every eligible cumulative amount, then checks the detailed readings and model references for one station per date. Change `WEB_PORT` to match your local app. The offline check needs no running service.

For `f1ff07f6244deda2c90ed296` the independent check read 100 original files and compared 7,172 station-days, covering February 2011 and 1 January 2022 through 31 October 2026. Of these, 2,599 passed (767 zero), 4,427 had other quality codes, 91 lacked a total, 54 totals differed and one was held for neighbour review. The separate midnight-to-midnight maximum agreed with raw levels on 6,966 days. An independent midnight interpolation explained eight more within 0.5 mm. Another 198 did not qualify for that comparison. Neither the separate maxima nor interpolated levels are used in charts or calculations.

- Observations © Melbourne Water Corporation (Melbourne Water) via [Bureau of Meteorology Water Data Online](https://www.bom.gov.au/waterdata/wiski-web-public/copyright.htm), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). addr groups intervals, filters quality and calculates volumes. See the [SOS2 guide](https://www.bom.gov.au/waterdata/wiski-web-public/Guide%20to%20Sensor%20Observation%20Services%20%28SOS2%29%20for%20Water%20Data%20%20Online%20v1.0.1.pdf) for WaterML and quality codes. The station list and request builder live in [rainfall.py](../../scripts/ml/rainfall.py).
- The [locator](../../scripts/ml/gauge_map.py) uses clipped and simplified [roads](https://discover.data.vic.gov.au/en_AU/dataset/vicmap-transport-road-line), [watercourses](https://discover.data.vic.gov.au/en_AU/dataset/vicmap-hydro-watercourse-line), [water bodies](https://discover.data.vic.gov.au/dataset/vicmap-hydro-water-polygon) and [contours](https://discover.data.vic.gov.au/dataset/vicmap-elevation-1-5-contours-relief) from Vicmap © State of Victoria, Department of Transport and Planning, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The bundled locator needs no network. Use `task map:gauge-map -- --download` to refresh the fixed region, or `task map:gauge-map` to rebuild from cached pages.

### Install and check creek flow

After installing rain, run `task map:streamflow` to fetch the optional discharge series. Rebuild offline with `scripts/ml/.venv/bin/python -m scripts.ml.streamflow`. Run `task map:check-streamflow` to compare with WaterML offline, or `task map:check-streamflow WEB_PORT=3008 -- --live` to also check each station and date against a running local API. The worker verifies `streamflow.json` against `streamflow.sources.json` and matches station ID, provider name and coordinates with the rain archive. Unavailable, mismatched and altered files leave rain and levels usable.

The [Water Data Online SOS2 guide](https://www.bom.gov.au/waterdata/wiski-web-public/Guide%20to%20Sensor%20Observation%20Services%20%28SOS2%29%20for%20Water%20Data%20%20Online%20v1.0.1.pdf) describes the discharge series and quality codes in tables 19 and 27. The [Melbourne Water observations](https://www.bom.gov.au/waterdata/wiski-web-public/copyright.htm) use the same attribution and licence as rain. WaterML `Pat4_C_B_1_HourlyMean` uses `ConstSucc`. Its timestamp begins the hour. `Pat4_C_B_1_DailyMean09` uses `ConstPrec`. Its timestamp ends the day at 09:00 AEST.

For each hour, the builder splits consecutive quality A segments of `Pat4_C_B_1` at clock boundaries and checks 3,600 seconds of coverage. The [independent check](../../scripts/ml/verify_streamflow.py) locates the bounding samples, clips the first and last segments and integrates with decimal arithmetic. A quality A mean must agree within 0.001 m³/s to allow for rounding of both series. The daily check uses all 24 accepted hourly means with the same tolerance. Calculated values only check the published figures. Missing, estimated and unsupported means stay blank. This verifies consistency between series from the same provider. It cannot validate the gauge calibration or its rating periods.

Snapshot `68fb5f7bfa4711de9837f5ac` uses 76 files, four shared station descriptions and 72 discharge files. Across 172,128 hours, 168,095 passed, 3,258 were held for quality and 774 had no value. One hourly mean at Lillydale Lake, starting 21:00 AEST on 6 November 2022, had quality A but depended on a bounding sample with code 210. It remains unavailable. Of 7,172 days, 6,942 passed. Missing peaks can bias any ranking toward smaller storms.

### How much can rain vary nearby?

The [offline comparison](../../scripts/ml/compare_rainfall.py) uses three extra [Melbourne Water instruments](https://www.melbournewater.com.au/media/688/download) from Water Data Online. The comparison files stay separate from the four stations in the app. Run `task map:compare-rainfall -- --download` once after building the archive. Repeat offline with `task map:compare-rainfall`. Inspect the dated pairs, signed differences, source URLs and checksums in `data/observations/mooroolbark/validation/comparison.json`.

For each instrument, use the nearest of the four installed stations by WGS84 distance. Keep that station even when another has better coverage. Use calendar years 2022–25. Exclude the four featured days in those years and two days on each side, leaving 1,441 dates per pair. Require matching quality A daily and interval sums at both stations. A date missing from either series contributes no difference. Count days separately for each pair.

| Reference instrument | Nearest station | Distance | Paired days | Days with ≥10 mm at reference | Median absolute difference on those days | Same peak hour on those days |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ringwood · 586065 | Brushy Creek | 4.84 km | 500 | 64 | 2.2 mm | 39 / 58 |
| Mount Dandenong · 586090 | Bungalook Creek | 2.24 km | 471 | 80 | 3.2 mm | 50 / 69 |
| Liverpool Road · 228373A | Bungalook Creek | 2.49 km | 497 | 76 | 1.5 mm | 50 / 69 |

The timing check requires one uniquely wettest positive hour at both gauges. The comparison uses the same 09:00 AEST boundary as the app. The 10 mm threshold illustrates wetter days using the reference alone.

On 10 July 2024 Mount Dandenong reported 55.2 mm and Bungalook Creek 31 mm. On 25 December 2023 Ringwood recorded a checked zero while Brushy Creek reported 20.2 mm. The observations establish disagreement. They cannot separate local weather from instrument issues or determine rainfall at an address. Gaps and shared instruments limit generalisation. No adjustment or interpolation from this comparison feeds the site model.

## Compare paving and garden storage

Open [Rain at 34 Kipling Avenue](http://127.0.0.1:3008/explore?view=design&address=28374&tool=rain). Start without a proposed roof. If you already have a draft you want to keep, use a fresh browser profile. Set **Rainfall** to 30 mm and **Open ground retention** to 10 mm.

1. Choose **Try 24 m²** or **Draw area**. Mark 3–64 corners inside the lot, then select **Finish**. Use **Edit area** to zoom in and drag a corner or the whole patch. **Redraw area** replaces the current outline only when you finish. **Cancel** keeps the previous version.
2. Compare **Permeable paving** and **Rain garden**. These buttons start at 20 mm and 40 mm of storage. Enter the available depth for your scenario. Both examples assume empty storage at the start of the event. The names imply no measured absorption rate.
3. Switch between **Existing** and **With proposal** in plan or 3D. The example gives these rounded volumes when all 24 m² remain open.

| Scenario | Depth available | Held on patch | Direct excess | Whole site runoff | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing ground | 10 mm | 240 L | 480 L | 21,298 L | — |
| Paving | 20 mm | 480 L | 240 L | 21,058 L | −240 L |
| Garden | 40 mm | 720 L | 0 L | 20,818 L | −480 L |
| No available storage | 0 mm | 0 L | 720 L | 21,538 L | +240 L |

The chosen depth **replaces** ordinary ground retention in the open portion of the patch. Buildings and a proposed roof are excluded together, so the same square metre counts only once. The surface receives direct rain only. Its unused capacity cannot capture passing runoff or roof discharge. The rest of the rain enters the terrain calculation where it falls. The balance already includes stored water under ground and surface retention.

Try the [partial overlap example](property-api.md#compare-surface-storage) with a 24 m² roof, an empty tank capacity of 0 L and a 24 m² garden. The roof covers half the garden. The remaining 12 m² hold 360 L, 240 L more than the same ground held before. This offsets the 240 L increase from the roof. Equal totals can still produce different flow paths.

**Undo area** reverses the last outline change or removal. **Remove area** preserves the roof. With a surface, **Export sketch** produces a GeoJSON collection containing the original surface, the exposed geometry when known and nonempty, and the roof if drawn. Without a surface the roof export remains a single feature. Neither form includes service records. Missing building coverage leaves the exposed area and storage unknown. Without terrain the volumes can still be compared.

## Inspect service records and community mapping

In **Services**, the three columns count provider records inside the lot, touching its edge or nearby. Select a count to inspect the first match, then use the record list for other features. Choose **Show on map** to centre the map on the site and include the selected feature. Open **Sources and reuse** to inspect any layer, including one with no matches. It gives the search limit, original coordinate system, download date, source date where known, restrictions, layer ID and file checksum.

- At [34 Kipling Avenue](http://127.0.0.1:3008/explore?view=design&address=28374), choose sewer pipe `SEWERPIPES.74727626`. The [Yarra Valley Water record](https://www.yvw.com.au/help-advice/develop-build/access-asset-gis-information) lists vitreous clay, nominal size code 375 and quality code D. No size unit or rating interpretation has been supplied here. The recorded construction date can be approximate. The 2021 [Melbourne Water survey](https://www.arcgis.com/home/item.html?id=2c35fdc08eb54d3d83fba8ecd2f0d2ac) provides centre lines and IDs only.
- At [1 Starboard Close](http://127.0.0.1:3008/explore?view=design&address=vicmap-addr-424921909), enable **Drains**, **Power routes** and **Power poles** separately. The closest mapped drain is about 13.3 m from the lot. At [383 Hull Road](http://127.0.0.1:3008/explore?view=design&address=vicmap-addr-203620396), inspect a drain cover about 23.8 m away. Dotted lines and hollow points are optional community mapping from [© OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL 1.0. They start hidden on each visit and stay separate from provider evidence, ground profiles, proposals and runoff.
- [216 Cardigan Road](http://127.0.0.1:3008/explore?view=design&address=vicmap-addr-210071423) shows why this matters. A community power route runs just inside the site for about 33.9 m. A nearby pole is about 0.4 m outside. Neither position establishes a connection or a safe working distance.

The 13 December 2026 snapshot lacks a verified council pit inventory and complete electricity distribution routes. The power provider layer covers available Geoscience Australia 66 kV lines. Community power routes may include cables. All features are drawn for horizontal location only. Use current title and asset-owner records to verify site conditions.

## Inspect public water features

Choose **Vicmap Hydro** in Site design or turn it on in the main map. At [121–123 Taylor Road](http://127.0.0.1:3008/explore?view=design&address=vicmap-addr-51696510&tool=hydro&hydroLayer=waterbodies&maxHydroDistanceM=0) switch the hatched overlap off and on, then select the wetland or the sediment pond. **GeoJSON** keeps each checked source record. **Overlap GeoJSON** exports the combined mapped water inside the lot. The [public layer guide](vicmap-hydro.md) explains what the measurements mean. No layer changes runoff calculations.

## Compare catchments across a site

Choose **Drainage map** in Site design or the **Flood maps** tab of Site explorer. With the local snapshot installed, start at [6–10 Kipling Avenue](http://127.0.0.1:3008/explore?view=design&address=vicmap-addr-425155761&tool=water). The registered site spans several separate pieces. Four Melbourne Water subcatchments overlap them.

| Drainage catchment | Share of site | Address pin |
| --- | ---: | --- |
| Mooroolbark Drain | 32.61% | 372 Hull Road |
| Five Ways Drain | 32.04% | |
| Brushy Creek (Upper) | 30.38% | 6–10 Kipling Avenue |
| Carronvale Rd Drain | 4.97% | |

1. Choose a numbered area or its row to zoom in. Select **Whole site** to reset. On a keyboard, use the arrow keys to pan, plus or minus to zoom and Home to reset. Compare the separate building, flood planning and local 1% AEP study overlays.
2. Open [372 Hull Road](http://127.0.0.1:3008/explore?view=design&address=vicmap-addr-423893630&tool=water). Only the pin and its catchment change. Percentages measure the area of the registered site in each catchment. They cannot tell you what share of roof water drains into each one.
3. Select **Within 150 m**. Switch waterways, retarding basins, wetlands and lakes, and waterway structures independently. The search uses the nearest point of any site piece. Zero includes both overlaps and edge contacts. Select a row to inspect its feature ID and clipped geometry. Try [255 Cambridge Road](http://127.0.0.1:3008/explore?view=design&address=vicmap-addr-51341104&tool=water) for all four groups. At [27 Cambridge Road](http://127.0.0.1:3008/explore?view=design&address=29790&tool=water), there are no matches in these layers. Look in **Services** for separately mapped pipes and drains.
4. Select **Find sites in this catchment** to [compare all matching sites](site-explorer.md#find-sites-by-drainage). Opening a **Water** link in the results starts with the selected catchment or nearest matching feature. The layer and distance carry over. Widen the distance to see the rest of the 150 m window. **Drainage results** restores the district filters.
5. Choose **Site design** to return to the open tool and draft. For a reproducible query use **Use this data via API or MCP** and choose the [map or summary](property-api.md#read-a-drainage-map).

### Export drainage to GIS

The **GeoJSON** button saves the checked drainage layers for local review. On a phone, use the download icon. **Whole site** exports every catchment with positive overlap. **Within 150 m** exports the matching features in the enabled water layers. Zooming and selecting a row leave the export extent unchanged. The button is disabled when there are no visible records.

The WGS84 GeoJSON keeps the requested address PFI, representative site PFI, source IDs, release, dates, source coordinate system, checksum, credit and reuse notes on each feature. In a catchment file, `site_percent` gives the share of lot area and `at_pin` identifies the chosen address. For nearby features, `distance_m` is measured before clipping. Select a feature with a positive gap and choose **Measure gap** to zoom to its endpoints. The file gives the same [endpoint fields as Vicmap Hydro](vicmap-hydro.md#measure-and-export). The active filter is `max_distance_m`. The clipping window still uses `radius_m` of 150 m. At [121 Esther Crescent](http://127.0.0.1:3008/explore?view=design&address=vicmap-addr-51235764&tool=water), waterway 3441 leaves and re-enters the window. The file keeps both parts in one `MultiLineString`. No property sketches, site observations, private flood-study outlines or service records are included.

### Drainage coverage and accuracy

The local release covers 9,917 sites. There are 616 sites with multiple catchments, of which 248 have at least two shares above 1%. Tiny pieces can reflect alignment differences. Compare [22 Shakespeare Avenue](http://127.0.0.1:3008/explore?view=design&address=vicmap-addr-50998763&tool=water) with [66–94 Manchester Road](http://127.0.0.1:3008/explore?view=design&address=vicmap-addr-51341830&tool=water). Across the district 1,960 sites have a nearby mapped water feature. Use these layers for context only. They do not establish connections, flow paths, capacity, depth or flood risk.

The [five verified GeoJSON files](../../src/lib/design/water.ts) must be under `geojson/Melbourne-Water/` beside the verified local GeoPackage. The reader checks each hash independently. A missing catchment source makes the map unavailable. A missing nearby layer leaves the other results visible and marks the gap. Source edits date from 2019 to 2023. Check the dates and reuse terms under **Sources and measurement method**.

The [offline check](../../scripts/ml/verify_drainage.py) checks all 14,853 output geometries against the map records and matches all 10,550 site and catchment intersections and 4,303 site and feature pairs. A separate GRS80 inverse calculation checks the lengths of all 4,226 positive gaps against the uncut features and lot boundaries. Repeating the joins in MGA2020 zone 55 leaves the same catchments, with a maximum share difference of 0.035 percentage points. One pair changes at the 150 m cutoff. The maximum difference in distances for the displayed features was 0.020 m. These comparisons measure the sensitivity to projection. They cannot confirm the accuracy of the original surveys.

## Inspect a line crossing

Use [Service crossings](site-explorer.md#find-service-crossings) to open one provider record from a district search. **Show on map** fits the part inside the lot on a north-up plan. The thicker line and endpoint circles show where the measured portions begin and end. A courtyard or space between pieces stays outside that measurement. The surrounding line remains visible for context. **Show whole site** restores the site outline. Use **Cutaway** when a terrain grid is available.

At [6–10 Kipling Avenue](http://127.0.0.1:3008/explore?address=425155761&addressUuid=vicmap-addr-425155761&view=design&streetName=KIPLING+AVENUE&utilityLayer=mw_drains_survey_2021&utilityInset=retained&tool=services&service=mw_drains_survey_2021%2F5232819), the shared 33 ha site has eight survey drains. Seven meet the inset threshold. The link starts at the 3.26 m crossing on record `5232819`. Use **Previous crossing** and **Next crossing** to inspect each record, including the one below the threshold. The selected record survives a reload. Use **Service results** to recover the street, layer and inset filters. Measurements describe the entire registered site, including portions away from the address you searched.

## Review sewer levels

In **Services**, look below the layer counts for sewer records to review. The row separates records inside the lot from those touching its edge or nearby. **Inspect** selects the first record and turns its layer on. **Next record** cycles through the other flags. **Show on map** returns to the selected map feature. A provider selection survives reload. A link to a record outside the site's search window shows an error and leaves the selection empty.

| Try a record | What to check |
| --- | --- |
| [448A Hull Road](http://127.0.0.1:3008/explore?view=design&address=vicmap-addr-420854224&tool=services&service=yvw_sewer_branches%2FSEWERBRANCHES.127004710) | The branch invert plus depth disagrees with the recorded surface. The terrain comparison is withheld. |
| [131 Cambridge Road](http://127.0.0.1:3008/explore?view=design&address=vicmap-addr-50998938&tool=services&service=yvw_sewer_branches%2FSEWERBRANCHES.125857160) | The three fields agree, but the surface reading differs from historical ground by more than 5 m at either possible end. |
| [266 Hull Road](http://127.0.0.1:3008/explore?view=design&address=vicmap-addr-50998890&tool=services&service=yvw_sewer_branches%2FSEWERBRANCHES.126401352) | A nonpositive value may be a placeholder. Select pipe `SEWERPIPES.74745710` to see an incomplete access point match. |
| [29 Shakespeare Avenue](http://127.0.0.1:3008/explore?view=design&address=vicmap-addr-50998767&tool=services&service=yvw_sewer_pipes%2FSEWERPIPES.74821754) | Both flagged records lie outside this lot. Switch from the pipe to the nearby access point. |
| [34 Kipling Avenue](http://127.0.0.1:3008/explore?view=design&address=28374&tool=services&service=yvw_sewer_pipes%2FSEWERPIPES.74727626) | This pipe passes the arithmetic and terrain checks. Its depth, connections and clearance remain unknown. |

Open **How this was checked** on any sewer record. [Yarra Valley Water](https://www.yvw.com.au/help-advice/develop-build/access-asset-gis-information) specifies GDA2020 for the source map. The comparison assumes metres above the Australian Height Datum (AHD). The source units and vertical reference are unverified. [Vicmap Elevation](https://discover.data.vic.gov.au/dataset/vicmap-elevation-1-5-contours-relief) supplies independent historical contours and spot heights. Grading and construction can change ground level. The 5 m threshold prioritises review and has no interpretation as an accuracy guarantee.

[Find flags by location](site-explorer.md#find-sewer-records-to-review) or [inspect the checks through the API](property-api.md#search-by-sewer-check). These checks leave profiles, sketches, runoff and the 3D positions of services unchanged.

## Record a site observation

The local site check opens the Fieldwork point editor on a north-up plan. You can compare an observation with either of these references.

- In **Services**, select a service or a visible community record. Choose **Check on site**. At 34 Kipling Avenue, the Melbourne Water survey drain is record `5253660` on the local snapshot. Keep the provider and the ID with the comparison. This view needs the local utility files.
- In **Rain**, draw a roof or use the example. Choose **One outlet** and **Check on site**. The blue dot marks your proposed outlet. You can try this without the optional utility files.

Tap the plan, drag the point, or enter latitude and longitude in WGS84 decimal degrees. The dashed line links the observed point to the closest position on the selected map record, or to the proposed outlet. The distance is horizontal in the district's local metre frame. Only the supplied portion of a line can be compared. The map cannot establish a survey location, depth or connection.

Add a field note and choose **Save observation**. **View site observation** reopens the point and text. One observation is kept per reference, verified address and release in this browser. A changed source checksum or moved outlet flags the earlier distance for comparison. **Reset changes** discards unsaved edits. **Remove observation** deletes the local entry after confirmation.

Local observations do not upload imagery or notes, update utility records, change the sketch, alter runoff calculations or enter Fieldwork review or training. They are omitted from public API and MCP reads and from the sketch and planning downloads. Clearing browser storage removes these notes. The automated checks use simulated observations in a disposable browser.

## Check planning and boundaries

Start at [27 Cambridge Road](http://127.0.0.1:3008/explore?view=design&address=29790&tool=planning). The figures below refer to the December 2026 Mooroolbark snapshots. Select **Planning** and reset any saved distances before comparing.

1. Select a code to place its outline on the map. GRZ1 covers 1,342.08 m² of the 1,342.86 m² site. TRZ3 reaches about 0.79 m² at the edge. Intersections below 1% carry a **Check edge** label. A small overlap can reflect alignment between datasets. Read the source IDs and dates before interpreting it. Follow the scheme PDF when available. [VicPlan](https://www.planning.vic.gov.au/planning-schemes/using-vicplan) provides a current property check.
2. Enter **2 m** for **All edges** and **6 m** for **Street edges**. The larger distance applies beside Cambridge Road. About 945.9 m² remain, including existing buildings. These are personal assumptions. The app does not infer mandatory distances, building rights or permit eligibility.
3. With the local infrastructure snapshot installed and no existing sketch, choose **Try 6 × 4 m**. The nearest street edge is 5 m away and 6 m² fall outside those settings. **Try moving inside** shifts the footprint about 1 m, keeping its 24 m² area, orientation and outlet. Review service contacts and building overlap again. **Undo** restores the previous position. A failed search leaves the sketch alone. The search checks the entire translated footprint, including gaps in the allowed area. It cannot rule out another position or rotation.
4. Open [34 Kipling Avenue](http://127.0.0.1:3008/explore?view=design&address=28374&tool=planning&code=SBO). With the same distances, both identified street edges apply and 533.0 m² remain. Tick **Exclude** beside SBO. This removes a further 299.4 m², leaving 233.6 m². Areas shared by setbacks and multiple exclusions count once. Exclusions apply to every piece of the chosen code. **Find sites with SBO** opens [the district comparison](site-explorer.md#find-a-mapped-control).
5. At [5 Milton Court](http://127.0.0.1:3008/explore?view=design&address=vicmap-addr-50998850&tool=planning), the same 2 m and 6 m settings leave about 657 m². The frontage bends around the court. A straight line between its endpoints would miss the bend by 4.46 m. The sketch tool follows all 12 site vertices along that 21.51 m edge.
6. Select **Export planning** to save the site, mapped intersections, supporting source parts, identified street edges, available parcel lines and remaining sketch area as GeoJSON. Use the combined `control` features for measurement. The `control_part` features preserve split sources and can overlap. **Export sketch** includes the proposed outline and comparison metrics. Both exports carry the site PFI, release IDs and source credits on the features so they survive a GIS import.

Settings persist locally by address, district and planning release. On a planning release change, review and reapply the distances and exclusions. A valid sketch for the same district release is retained.

### What the lines can tell you

The registered site outline is the basis for comparisons, including holes and disconnected pieces. Street distances apply only to matched edges recovered on that original outline. If a frontage cannot be matched unambiguously, only the all-edge distance can be used there. GEOS measures buffers and unions in the register’s local metre frame. The remaining area includes buildings and may still contain services, easements and other constraints.

**Why GIS areas can differ.** The [district scale](../../scripts/ml/street_frontage.py) keeps site areas consistent across the app, exports and API. The two water maps use [local GRS80 scales for distances](vicmap-hydro.md#measure-and-export). Measuring the same site polygons on the WGS84 ellipsoid produced slightly smaller results across all 9,917 sites. The difference ranged from 0.140% to 0.197%, with a median of 0.169% or about 1.3 m². At 27 Cambridge Road the complete site measured 1,342.86 m² in addr and 1,340.43 m² on the ellipsoid. This comparison tests the effect of the measurement method. It gives no bound on the positional error of a mapped line.

To [reproduce the comparison](property-api.md#reproduce-a-map-area), retain the original coordinates and choose the same measurement method. Keep the comparison separate from the accuracy of a survey.

**Street edges** uses the existing street profile where one is available. Where the straight profile misses a curve, addr can also match the [Vicmap parcel alignment](https://www.land.vic.gov.au/__data/assets/pdf_file/0037/494578/Vicmap-Property-Product-Description-7.2.1.pdf#page=26) against a [road reserve](https://discover.data.vic.gov.au/dataset/vicmap-property-road-casement-polygon), a [named road line](https://discover.data.vic.gov.au/en_AU/dataset/vicmap-transport-road-line) and the streets recorded for every linked address. A road alignment flag alone is insufficient.

The [reserve check](../../scripts/ml/site_frontage.py) requires a complete parcel match and one continuous road alignment along a ground-level reserve. It rejects conflicting names, survey discrepancy flags and ambiguous endpoints. The two paths must remain within 10 cm of each other. That threshold checks consistency between snapshots. It does not certify the boundary, kerb, driveway or right of access. Only the original site vertices enter the setback calculation. At [3 Stratheden Place](http://127.0.0.1:3008/explore?view=design&address=vicmap-addr-53335131&tool=planning), the check fails. **All edges** remains available.

**Parcel and boundary records** uses [Vicmap parcel and property links](https://discover.data.vic.gov.au/dataset/vicmap-property-parcel-and-property-join-table). Parcel identifiers come from the linked government records. A shared address pin cannot establish a match. Check [41–43 Central Avenue](http://127.0.0.1:3008/explore?view=design&address=50998216&addressUuid=vicmap-addr-50998216&tool=planning) for two parcels and [15 Central Avenue](http://127.0.0.1:3008/explore?view=design&address=29492&tool=planning) for four addresses. Setbacks apply to the whole site, even when a parcel line crosses its interior.

The reader withholds lines for missing links, different vertical levels or inconsistent shapes. The matching check requires at least 98% intersection relative to the larger outline and no more than 0.25 m maximum boundary separation. Those two thresholds check agreement between releases. They cannot certify positional accuracy. See [5 Bathurst Street](http://127.0.0.1:3008/explore?view=design&address=50998285&addressUuid=vicmap-addr-50998285&tool=planning) for a withheld comparison. A partial match reports missing line length.

At [5 Milton Court](http://127.0.0.1:3008/explore?view=design&address=vicmap-addr-50998850&tool=planning), expand **Parcel and boundary records** to see a source outline that crossed itself. The importer repairs invalid polygons before measuring them and retains the original identifiers. A repair on a large overlay can fall outside this site. **Export planning** includes the repair flags and keeps parcel references with `null` geometry when the reader withholds lines.

Line records report supplied horizontal uncertainty and survey discrepancy flags separately. The point markers identify mapped vertices with a fieldnote reference. Original survey coordinates use GDA94 and are kept separate from the display coordinates. See the [Vicmap Property field definitions](https://www.land.vic.gov.au/__data/assets/pdf_file/0037/494578/Vicmap-Property-Product-Description-7.2.1.pdf#page=27) and [Land Use Victoria’s guidance on title and boundary enquiries](https://www.land.vic.gov.au/land-registration/for-individuals/where-to-find-information-about-land-titles). Confirm legal boundaries with a licensed surveyor.

## Compare new shade on a slope

Open [27 Cambridge Road](http://127.0.0.1:3008/explore?view=design&address=29790) for a 9.73% grade. Enable **Tree crowns** under **Layers** to inspect the trees, then hide them to see the ground. Nearby mains stay separate from interior crossings.

Choose **Try 6 × 4 m**, **Plan**, **Winter** and **4 pm**. Keep the default height of 3 m. Toggle **New shade** and **Already shaded** below the map to see where the shadow falls. The two figures add up to the shadow cast by the proposal on open ground. Hiding a layer changes only its visibility. Switch to **Summer** to compare the same placement.

| At 4 pm in Melbourne | Proposal shadow | Already shaded | New shade |
| --- | ---: | ---: | ---: |
| 15 July | 65 m² | 29 m² | 36 m² |
| 15 January | 10.7 m² | 0 m² | 10.7 m² |

These estimates use the current roof and tree models. At 34 Kipling, terrain is missing within the surrounding 40 m. The proposal shadow is available but existing and added shade are unknown. [18 Kipling Avenue](http://127.0.0.1:3008/explore?view=design&address=28434) has a drain near the edge and incomplete ground samples. It supports plan and volumes only.

## Save a site report

Open **Report** beside the address to preview the current design, then **Save HTML**. Open the file offline and use the browser’s print command to save a PDF. The first sheet compares the existing and proposed site, including the event water balance. The second records storage, outlet, planning assumptions, shadow and evidence gaps where applicable. A missing terrain grid can leave a volume without a route. A missing building footprint can leave only gross rainfall. The report preserves those distinctions.

Keep the HTML for reproduction. Expand **Inputs, results and sketch geometry** for the `addr.site-report.v1` record. It includes the original request, results, source versions and WGS84 sketch geometry when present. With the same inputs installed, submit the request as JSON to [GetSiteDesign](property-api.md#compare-a-proposal). The service rejects stale district and planning identifiers. Check the returned versions and results. Where available, `shade.maskSha256` is the SHA-256 of the UTF-8 baseline shade mask. It can detect changed model evidence even if the district release is unchanged.

The file contains the address and the user's sketch. It embeds its own maps and needs no script or network connection. Utility paths and contacts, private flood study overlays and field observations stay out of the export. Reports from the optional local sources are marked **Private local review**. Keep them local. A printed copy omits the machine-readable record.

## Export the maps

In **Rain** or **Proposal**, finish the sketch and select **Export cells**. The GeoJSON contains one WGS84 centre point per cell that overlaps the lot. The original grid, attribution and calculation inputs travel with the file. Missing terrain or building evidence can prevent a map. You can still inspect the supported figures.

At [27 Cambridge Road](http://127.0.0.1:3008/explore?view=design&address=29790&tool=proposal), try the 6 × 4 m roof at 4 pm in winter. In a GIS, colour by `shade` and sum `shadedM2` by category. Expect about 36 m² in `new` and 29 m² in `treeOnly`. Keep `baselineUnknown` separate. Use `proposedLeavingL` for boundary exits and `proposedRemainingL` for water left on the grid. The `existing` fields give the same measures before the change.

Keep every exported point, including centres just beyond an edge. `areaM2` records how much of each cell is inside. The volumes and shadow areas already include clipping. Utility paths, community records and your field notes are excluded. Keep files from the local release private. The [API guide](property-api.md#rebuild-a-design-map) explains how to draw arrows and reproduce the map without the app.

## What is measured and what is assumed

- **Site and services.** The [site register](site-explorer.md) supplies the outline, supported building plan and separate flood control and study clips. Estimated roofs and trees supply visual context. Local utility lines and points come from the verified 13 December 2026 Mooroolbark download. The reader checks the address, outline and register ID and reports partial coverage at the district edge. It searches 30 m from the site, or 2 m for branches and service lines. A line counts as interior only where it runs inside. The inset flag means at least 1 m remains after shrinking the lot by 2 m. The cutaway separates layers for viewing. Depths, connections, easement widths and private circuits remain unknown. A zero count cannot confirm clearance.
- **Water.** One millimetre on one square metre gives one litre. Uncovered ground retains up to the chosen loss. Building overlap adds no new cover. The balance is gross rain minus retention and tank capture. With suitable [ground samples](ground-elevation.md), excess starts beneath each patch and moves between neighbouring cells for up to 192 redistribution steps. Water leaving the boundary plus water left on the grid accounts for the balance. Steps have no time scale. The residual cannot predict flood depth. An optional outlet places the uncaptured new roof volume in the closest in-lot grid cell at the specified eave. It assumes no network connection. Outside the optional [surface patch](#compare-paving-and-garden-storage) every uncovered area shares the open ground setting. The model omits existing downpipes, kerbs, incoming flows and pipe capacities. Missing building evidence limits the result to gross rainfall. Mapped flood evidence is independent of the event.
- **Shade.** A flat roof sits at the chosen height above the highest sampled ground under the sketch. The model traces sunlight to the proposed shape from open ground within the lot for 15 January or 15 July in Melbourne civil time. The model locates each design cell centre on the Sun and shade grid. It tests a 40 m line of sight against slope, roofs and opaque tree crowns. Roof or terrain obstruction takes precedence where a tree would also block the sun. Area uses the open portion of each design cell after excluding buildings and the proposal. A missing neighbourhood scan leaves the comparison unavailable. Source counts, skipped crowns and height assumptions appear in **Sources and model assumptions**. Estimates exclude the effect on neighbours. This comparison cannot establish development approval.

## Run and check locally

Install the [site index and datasets](site-explorer.md) and [property service dependencies](property-api.md#first-read). For the optional Planning tab, first [install the public planning and parcel index](site-explorer.md#optional-planning-index). Start the read-only service from the repository root. The default leaves local utilities and the private study off.

```sh
task serve:properties SERVER_PORT=18091
```

The browser and property reader use the same [geometry implementation](../../src/lib/design/offsets.ts) and pinned `geos-wasm` 3.1.1 dependency. The browser loads it when the planning tools or saved distances need it. If the module cannot load, retry in the Planning panel. An existing sketch remains available.

For a trusted local session with both optional snapshots already installed, use the following command **instead**. The study uses `data/property-register/analysis-local.sqlite`. Utilities require `data/infrastructure/mooroolbark/2026-12-13/Mooroolbark.gpkg` with the exact digest pinned in [the reader](../../src/lib/design/utilities.ts). Its adjacent README and source manifest describe accuracy and attribution. Each flag works independently. A changed or missing package disables utility evidence. The four optional `community/OpenStreetMap/*.geojson` files beside the package have [separate checksums](../../src/lib/design/community.ts). A missing or changed file disables only that layer. The standard build requires none of these files.

```sh
ADDR_LOCAL_UTILITIES=1 ADDR_LOCAL_FLOOD_STUDY=1 task serve:properties SERVER_PORT=18091
```

In a second terminal, start the web app on loopback. Keep the proxy on loopback too. There is no authentication. Use only public downloads and keep these records, screenshots and study results private. The download does not establish redistribution or commercial-use rights.

```sh
ADDR_PROPERTY_PORT=18091 pnpm exec next dev --webpack --hostname 127.0.0.1 --port 3008
```

Run the synthetic checks without a server. These include comparisons with an independently calculated rectangular shadow at eight hours in each season. The optional district check compares every interior line ID with the installed spatial index, verifies separation and checks the community feature totals. The browser check uses local Chrome, the installed district and a running app. Run it once with each data configuration.

```sh
node scripts/test-design.mjs
# With the optional verified GeoPackage and matching terrain
task map:check-service-levels
task map:check-utility-lines
task map:check-drainage
ADDR_LOCAL_UTILITIES=1 node scripts/test-design.mjs --district
APP_URL=http://127.0.0.1:3008 node scripts/verify-design.mjs
task verify:properties WEB_PORT=3008
# With the standard server and both optional datasets absent
ADDR_EXPECT_STANDARD=1 task verify:properties WEB_PORT=3008
```

With the navigation map running, `task verify:explorer WEB_PORT=3008` checks the return trip from the map to Site design. The design browser check follows a saved polygon through Property, Site explorer and Scenarios and checks every coordinate on return.

The full property check runs [independent GEOS calculations](../../scripts/ml/verify_site_geometry.py) on district selections and 80 small sketches, including steep sites, units and missing records. The sample depends on study availability. It checks geometric overlaps, event balances and the distinction between zero and unknown. Each case also checks the surface area left after excluding the combined roof outlines. The [browser checks](../../scripts/verify-surfaces.mjs) exercise both material presets, zero retention, touch editing, draft recovery, exports and missing evidence. These checks cannot establish real-world flow or survey accuracy.

The [map export checks](../../scripts/verify-design-cells.mjs) compare every point, coordinate, flow component, litre value and shade class to the current API result. The geometry check independently reconstructs every supported design grid from the compact response and intersects each cell with the original district outline. It checks total area, boundary exits, residual litres, known and unknown shadow baselines and missing models. The local and standard 80-site samples differ because one includes private flood study coverage.

The [planning check](../../scripts/ml/verify_planning.py) rebuilds code coverage from the original clipped pieces and checks all district preview rings against those geometries. It also compares setback areas, distances, exclusions and sketch overlaps with a higher-resolution Shapely calculation. The December run included 128 cases, among them 24 empty results. It separately recomputes the 2 m and 6 m example for each of the 622 extra frontages and checks the source IDs returned by the API. The largest difference in that comparison was 0.00099 m². Both engines use GEOS. This checks the calculations and data flow, while real-world accuracy depends on the source maps.

At 27 Cambridge the [site geometry check](../../scripts/ml/verify_site_geometry.py) also casts rays against the example polygon, clips the visible shadow to open ground and compares the result with the API. It reprojects the grid to check the corresponding cells against 32 separately requested Sun and shade maps, with crowns on and off. The 16 sun positions were checked against Astral 3.2 at 09:00–16:00 Melbourne time on 15 January and 15 July 2026, with refraction disabled. Maximum differences were under 0.6° in azimuth and 0.2° in altitude.

[Roadmap](../../TODO.md) · [API, Connect and MCP](property-api.md) · [Site explorer](site-explorer.md)

### Geometry dependency for a public release

The [3.1.1 release record](https://registry.npmjs.org/geos-wasm/3.1.1) identifies commit `82e49f9ba1849a004bf31fc1c1be2ff918889586`. Its [package manifest](https://github.com/chrispahm/geos-wasm/blob/82e49f9ba1849a004bf31fc1c1be2ff918889586/package.json) lists `LGPL-3.0-or-later`. Its [licence file](https://github.com/chrispahm/geos-wasm/blob/82e49f9ba1849a004bf31fc1c1be2ff918889586/LICENSE.md) contains LGPL 2.1. The installed browser module reports `3.13.0-CAPI-1.19.0`. The GEOS archive contains an LGPL 2.1 `COPYING` file. Confirm the applicable terms and required notices before distributing a browser build.

The following public downloads were checked on 13 December 2026. All 13 installed package files matched the npm archive and its integrity value matched `pnpm-lock.yaml`. Compare a fresh download with `shasum -a 256`. The source links identify the versions to examine. A reproducible rebuild of the shipped WebAssembly remains unverified.

| Download | SHA-256 |
| --- | --- |
| [npm package](https://registry.npmjs.org/geos-wasm/-/geos-wasm-3.1.1.tgz) | `394e87ec0ea91d4cd76faabb312e4dc837b13257d6784666ab977c6580273168` |
| [Wrapper source and build instructions](https://codeload.github.com/chrispahm/geos-wasm/tar.gz/82e49f9ba1849a004bf31fc1c1be2ff918889586) | `0514207bbdafc627b6b41adeaedc070d5a49a63184a8da75c53930b86d851f2d` |
| [GEOS 3.13.0 source](https://download.osgeo.org/geos/geos-3.13.0.tar.bz2) | `47ec83ff334d672b9e4426695f15da6e6368244214971fabf386ff8ef6df39e4` |
