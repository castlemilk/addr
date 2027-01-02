# Explore a site and its street

For lot and building intersections, terrain coverage, drawing a search area and exporting multiple layers together, see [Site explorer](site-explorer.md).

Start at [27 Cambridge Road](/explore?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&layer=street).
On the navigation map, turn on **Nature strip** beside **Explore property data**. Tap a frontage, possible path or crossing to open the street details. The layer is off by default. The map URL carries `street=1` while it is on. The street layer remains on when moving to a neighbour with street coverage. Browser Back and Forward restore each selected site and its layer setting.

On the map, focus search for nearby addresses or paste coordinates such as `-37.7899393918796, 145.325405757044`. The selected site is [32 Sheldon Avenue](/map?address=50998190&addressUuid=vicmap-addr-50998190). Select a house number, choose a location from a dark cluster, or inspect a linked roof. **Compare area** opens land slope when Elevation is visible, otherwise nature strip area when that layer is visible, or lot area by default.

In Explorer, switch between **Plan** and **Aerial**. **Layers** isolates the registered lot, different roof sources, street features, tree crowns, historical survey points and other detections. Select a row or a shape to inspect it. Selecting a feature updates the link. On a phone tap the label below the feature to see its details. Choose a specific photo to inspect its extent without adjoining images. Automatic view can fill gaps with other registered photos from the same provider. The tiles used to estimate a kerb and the photos on the screen can come from different flights.

Choose [**Elevation**](/explore?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&layer=elevation) to see historical contours and a profile across the lot. Drag along the graph or focus it and press the arrow keys to move the point on the plan. Switch between **From street** and **Along slope** when both are available. **Profile CSV** saves the samples for the chosen line. The [terrain guide](ground-elevation.md) explains which lines qualify, why a site can have no result and how to rebuild the estimates.

**Show surface detail** displays approximately one-metre cells. Green and purple show where green or dark pixels dominate, weighted by their share of each cell. Only pixels outside the estimated path and crossings contribute. The numeric totals use the underlying pixel samples before aggregation. Green cover may include tree crowns. Darkness can come from shadow, a dark surface or missing visibility. Neither figure is a measure of usable grass.

In **Overview → Service areas**, choose a water role or electricity to [see the published boundaries](service-areas.md) around the pin. The map keeps nearby organisations separate from the ones covering the pin. Switch roles, zoom out with **View area** or export the local polygons.

**Overview → Compare this property** opens the available measurements. Choose a measurement or [compare nature strips across the district](/explore?view=area&suburb=MOOROOLBARK-VICMAP&metric=strip). Click a bar to filter the map, then a dot to find the corresponding address in the list. Zoom in to separate nearby addresses, drag to pan and use **Fit area** to return. **Open site** follows the selected dot. The property view carries the selected measurement and its definition. A saved detection may lack a matching outline in today’s view. Choosing visible green or dark cover turns on surface detail. Type a street or number to narrow the matches. The filters, sort order, selected point and page are in the URL. Use **Include missing** to see gaps. A dash or “Unknown” means there is no supported value. Zero is a measurement. If a measurement has no results, Explorer checks for local coverage and links to it separately. For example, the saved solar detections are in the local register.

The feature list exports the filtered rows as CSV or WGS84 GeoJSON. The comparison list exports all its matching rows as CSV, including pages off screen. Retain source attribution and respect the source terms. These exports contain estimates and source references. Photos stay with their original providers.

## Check the address before opening a site

Try [2 Newman Road](/?q=2+Newman+Road) or [Unit 18 at 66–74 Brice Avenue](/?q=18%2F66-74+Brice+Ave). If several records match, search shows how each measured pin relates to its registered outline. Numbered searches on the home page use a shareable `?q=` URL. The first page includes the result links with their source UUIDs, so you can open a record before the browser scripts load. Two identical site outlines can have different search centres. Small offsets may come from map precision.

On [`/everything`](/everything#nearby), **Examples** uses the [installed parcel, road and stormwater records](city-stormwater.md#explore-a-pin). Choose [Parcels](/everything?example=parcels#nearby), [Address pins](/everything?example=pins#nearby) or [Stormwater](/everything?example=drains#nearby). **Explore records** opens the plan for that address. **Open 3D map** turns on the corresponding layers. You can share the example URL or return to it with Back. An example needs its checked sources to appear.

## Check a reading in Fieldwork

Open **Property record** beside the address to search all dimensions, filter missing sources and compare shared readings. For one mapped object, select it in the plan or feature table and choose **Check this feature**. The dialog uses its feature key, so two similar tree labels or outlines stay distinct. Select **Check** beside a reading to open its editor. A private observation stays in Fieldwork until a human approves it and selects sharing.

For a previous scan, expand **Earlier address analysis** under sources and select a reading. At [16 Cambridge Road](http://127.0.0.1:3094/explore?address=30288), **Garage 1** and **Garage 2** open separate estimates. Verify the historical imagery before relating one to a current structure.

Use **Map checks** to toggle the approved layer in 2D or 3D. Select a check to highlight its observed location or the labelled source shape. An unlocated measurement stays in the list. For a dated water entry marked as a point, **View on map** also selects the nearest modelled path if one exists. See [Maintain property data](../annotation/property-data.md) for the local service, queue and standalone export.

## Inspect nearby records and download a layer

Open [27 Cambridge Road](/explore?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&nearby=1&siteOutline=1) and toggle **Registered site outline** to compare the selected lot with 81 parcels, one road casement and 24 road and path records. The dashed circle covers 120 m around the address. Select a parcel or road, then **Open map**. The magenta line marks the shortest horizontal gap to the selected feature. The blue line measures to the nearest registered site edge. You can inspect both in 3D. Selecting a parcel that contains the pin clears the magenta line. The map keeps these overlays separate from roof, tree and terrain inputs.

Try [the 35.9 m gap to Cambridge Road](/map?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&surroundings=all&vicmapFeature=tr_road.51137562&vicmapVersion=5d3385db6c0fd1bda4d43270&elevation=1&pinDistance=1). The [closest road and trail shortcuts](city-stormwater.md#find-the-closest-road-or-trail) are under **Parcels and roads**. Opening the link or choosing a road frames the address and the nearest point on the line. With **Elevation** on, the map includes both ends of the profile when they fit at neighbourhood detail. Tapping a line on the map keeps your current view. **Fit 120 m** clears the selection and shows the search area. The road line describes the mapped alignment. The gap does not measure a driveway, kerb or setback. [Compare it with a measurement from the site boundary](vicmap-hydro.md#try-two-properties) by selecting a water feature.

At [2 Newman Road](/explore?address=28826&addressUuid=60aa7490-c2a0-4154-ab05-732cedc0a658&nearby=1), [compare the two address pins](city-stormwater.md#compare-the-address-pin-with-its-site) before using a nearby result. In **Parcels and roads**, select **Shared** for the four records in both searches. Choose **Local only** for the other 122, or **All** for all 126. The counts follow the checked layers. The plan, 3D overlay, record picker and panel's **GeoJSON** download use the same selection.

Select the shared line with UFI `58433344`. **View this record from the Vicmap pin** opens the same line with its distance recalculated from that point. Use the link on the Vicmap record to follow the same line back. Only shared records have this link. To isolate the 100 results unique to the Vicmap search, choose **View 100 records unique to the Vicmap search**. The address changes and the **Vicmap only** filter is active. **Compare pins** on the map shows the original pin and site together. **View Vicmap pin** searches from the other record. Copying the map link keeps the selected address, distance layer and search filter. Choose another address to clear the measurement and filter. If the saved comparison changes, choose **Show all records at this pin** to start again.

At [3 Pebble Close](/explore?address=28663&addressUuid=1b8467d1-3347-4214-9ccd-eef576625007&nearby=1), both searches return 63 records. Choose **Local only** to see the one parcel unique to the local search. A filter with one result selects it automatically. Use the link to the other pin to compare the two parcels. On a phone, the collapsed map panel shows the selected record and its distance from the pin. **Clear selection** leaves the filter active.

Open [301 Footscray Road](/explore?address=2001&addressUuid=b865485a-4e90-4bcd-9caf-9494a9d02754). With no verified site outline the plan starts at the registered pin. At [818 Bourke Street](/explore?address=5018&addressUuid=006c38b1-3c5f-43ea-95f5-b676f1eaeb8c&nearby=1), switch between **Nearby** and **Overview** to compare the local register with the nearby features. Explore [City of Melbourne stormwater and Vicmap parcels and roads](city-stormwater.md) independently. A parcel that contains the pin can help place a building, but it cannot identify the title for a unit.

Under **Use this data via API or MCP**, choose a GeoJSON layer, then **Preview properties** to inspect individual features. Change page to update the URL, Connect command and MCP arguments together. **Download full GeoJSON** saves every page of that layer at one version. The individual map panels export their visible selection. [Read or download a whole layer](property-api.md#read-or-download-a-whole-layer) explains how to reproduce this from code.

## Compare aerial outlines with historical tree heights

Open [Taylor Road on the 3D map](/map?address=51696510&addressUuid=vicmap-addr-51696510&treeSurvey=1&hydroLayers=waterbodies&maxHydroDistanceM=0). Toggle **LiDAR** independently of **Trees**. Hide trees to expose amber markers below the canopy. The tip of each marker shows the historical height above the local ground. Select one to see its height, crown radius, date range and Vicmap UFI. In **3D Studio**, **Historical tree heights** shows only the points within the displayed parcel and frame. The ground setting follows the selected terrain. With terrain switched off the base is level. Where the terrain grid has a gap the marker is omitted.

| Evidence | What it supports |
| --- | --- |
| **Trees** | Outlines from a registered overhead image. One outline can cover many trees or overhang a neighbouring site. |
| **LiDAR** | Locations detected in 2019 imagery with heights derived from the 2017–18 canopy model. Markers do not cast shadows, change roof or wind calculations, or establish current tree positions. |
| **Use 2017–18 LiDAR tree heights** | Changes only eligible single-crown matches in the preview. Toggle off to restore their original heights. See [tree height model checks](tree-height-models.md). |

The 5,534.38 m² canopy patch at Taylor Road contains 22 of the site's 43 historical records. Their heights range from 6.83 to 18.33 m, with a median of 9.98 m. The patch overlaps part of Green Street Wetland. Branches can extend over water, so a water polygon alone cannot cut holes in the canopy. Check the [aerial and survey layers independently](property-api.md#compare-tree-outlines-and-survey-points) before using these figures.

For an unreviewed, complete, ground-level outline with a height inferred from size, an equal-area radius over 25 m exceeds the size range used for the local tree model. The site and map show the original outline and withhold a single height and trunk. This conservative display rule also operates without a survey file. It leaves edited heights, verified measurements, human-reviewed crowns, scene data and training labels alone. Screening calculations count the unresolved outline as missing. Trees there may contribute additional shade or shelter.

The [Tree Urban Point data](https://discover.data.vic.gov.au/dataset/vicmap-vegetation-tree-urban-point) are © State of Victoria, Department of Transport and Planning, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). addr selects local records, transforms coordinates and displays the markers. Each map load includes qualifying observations within 145 m of the model centre. The marker layer uses the dated, non-dense subset with a positive radius up to 25 m and a height of 1.5–45 m. The [source description](https://discover.data.vic.gov.au/dataset/vicmap-vegetation-tree-urban-rest-api) explains how the heights were assigned.

Run `task map:check-tree-survey` to compare the local index against the cached source files. With the web app running, `task map:check-tree-survey WEB_PORT=3008 -- --live` checks the coordinates, IDs and heights near two properties, a pan and the paged property API. `task verify:map-layers WEB_PORT=3008` exercises the WebGL controls.

## Inspect the street and surrounding ground

Choose **Street & runoff** after searching an address. Move along a frontage and select a point on the plan, the height chart or its table. The line starts on the matched road centreline when available. The **Elevation** tab still starts at the lot boundary. Both use the same ground surface.

Turn **Runoff** on independently. Each blue path shows one branch of the exterior terrain leading to the lot. Select a path, step between entries or change the window. **View in 3D** carries the selection to the navigation map. The return link in the map panel restores the plan. CSV contains the section samples, GeoJSON contains visible study layers and JSON includes both calculations, the grid, sources and limitations.

Try [27 Cambridge Road](http://127.0.0.1:3008/explore?address=29790&layer=elevation&section=1&runoff=1), [16 Cambridge Road](http://127.0.0.1:3008/explore?address=30288&layer=elevation&runoff=1&marginM=80) and the two frontages at [34 Kipling Avenue](http://127.0.0.1:3008/explore?address=28374&layer=elevation&section=1&frontage=1). See the [worked measurements](ground-elevation.md#trace-a-street-section) and [API and MCP examples](property-api.md#read-a-street-section-and-surrounding-runoff).

Where paths cross the study edge, **Trace farther upstream** shows extra connected ground in green. The main total already includes the selected window. [152 Lincoln Road](http://127.0.0.1:3094/explore?address=29256&layer=elevation&runoff=1&marginM=80&upstream=1) has contributions beyond even the wider window. [43 Morecroft Avenue](http://127.0.0.1:3094/explore?address=31461&layer=elevation&runoff=1&marginM=80&upstream=1) illustrates an incomplete search.

## Compare water, sun and wind

Choose **Scenarios** on the property page. On the map, select **Flood, heat & wind** for an address with ground data. Open the comparison chart below the map. Select a column to change the model. **Copy link** keeps the settings. **Use this data via API or MCP** supplies a request for the same address and settings.

- [7 Hyde Park Walk](/explore?view=scenarios&scenario=flood&address=29676&addressUuid=c4fd2bc1-740a-41cd-98a9-71cb846e561c) separates the fixed planning boundary from a hypothetical water surface. Compare a rise of 0.25 m with 0.50 m. [Filter the local register to overlaps](/explore?view=area&metric=planningOverlap&suburb=MOOROOLBARK&range=any) to find another example.
- [16 Cambridge Road](/explore?view=scenarios&scenario=heat&address=30288&addressUuid=976f665f-0322-468d-b136-e29b4643b951) lets you compare the same hour in January and July, then switch off tree crowns to see their contribution to shade.
- [28 Central Avenue](/explore?view=scenarios&scenario=wind&address=28756&addressUuid=2d0850bc-1aa4-47b9-b7cf-c748f395bbc7) lets you turn the wind and see which directions leave the most open sightlines above sloping ground.

The [methods and data guide](property-api.md) explains required coverage, assumptions and limits. Planning controls and these geometric models cannot predict flooding, temperature or wind speed.

## What each number describes

- The local search register and the numbered Mooroolbark Vicmap addresses overlap. Never add their totals. A district record has its own `vicmap-addr-<pfi>` identifier. A local row links to the district only if ID, UUID, full address and coordinates agree. Search on the home page, map and Explorer also includes unlinked district rows. From home or the map, choosing a district row opens the exact record on the main map. In Explorer, the search stays in Explorer. The Vicmap number opens the district map. A search count describes address records. Multiple records can cover the same site or even share the same street label.
- A site can serve several addresses. Site-based comparisons count each mapped surface once unless grouping is turned off. The chart always uses distinct sites for these measures. Original aerial outlines, saved roofs, solar and pool detections are address records. Only complete aerial outlines with agreement between the mapped and aerial sources qualify for the registered aerial area. A later roof correction can change the model displayed in [3D Studio](address-3d.md).
- A building or crown can cross the boundary. The plan shows its whole outline. Lot coverage clips the union of supported shapes to the lot, respecting interior holes. Canopy comparisons require a complete scan. Crown centres, visible crowns and historical tree positions answer different questions.
- **Land slope** compares an overall fitted grade in percent. **Elevation range** compares the difference between the site's highest and lowest mapped ground. **Mean elevation** compares average ground level in metres above Australian Height Datum. The fall from A to B describes just one line, so it can differ from the overall grade and range.
- The street measurement starts at a supported straight lot boundary beside a mapped road reserve. The road centreline helps identify direction and a search area. The photo supplies the estimate of the road edge. A frontage can be known while the depth remains unknown. The extent is outside the lot and never changes the mapped parcel or any training or review geometry.
- The **estimated strip** includes any possible path and crossings. The remainder subtracts them once, including where they intersect. Undetected paving may remain. When several sides face roads, the property panel shows a side at a time. Comparisons sum the supported sides and use their length-weighted mean width. Other sides get no extrapolated area. Street trees are survey points strictly inside the combined estimated strip.
- Each width requires a cluster of agreeing, spatially separated transects into sustained road-like pixels. A bend, dense canopy, parked vehicle or uncertain image transition can leave a frontage without a width. A second broad band of asphalt between a lot and a distant carriageway can indicate a service road. Those ambiguous cases retain the frontage only. Edge support is the share of transects that agree, not a probability of correctness.
- The map is for inspection. It does not establish a legal boundary, maintenance responsibility, current tree inventory or surveyed kerb. See [Yarra Ranges Council’s nature strip guidance](https://www.yarraranges.vic.gov.au/Our-services/Trees-and-vegetation/Nature-strips-parks-and-roadsides/Nature-Strips-Roadsides-Guideline-Summary) for local terminology.

## Reproduce the indexes

Start with the existing local property register, Mooroolbark district register and tree survey. The corresponding preparation commands are `task property:register`, `task property:mooroolbark` and `task map:tree-heights`. A new installation needs their source files. Refresh public street data explicitly with `task map:street-sources` or use the frozen download below. A refresh requests two fixed bounding-box layers, without sending selected addresses.

Run from the repository root with the normal ML virtual environment. The full frontage pass reads a local Vicmap aerial archive. Set `ADDR_VICMAP_TILE_ARCHIVE` to the archive root if it is mounted elsewhere. There is no network fallback for imagery. For line-only coverage use `task map:frontages -- --roads-only` and add `--district` for the other register.

```sh
task map:street-sources -- --offline
task map:frontages
task property:explore
task map:frontages -- --district
task property:explore -- --district
```

For ground profiles, run the [elevation steps](ground-elevation.md#rebuild-the-local-estimates) after both frontage passes. The comparison views read the same terrain file as the map.

Each build writes a temporary SQLite file, checks it and replaces its own output on success. The ignored files are `street-frontages.sqlite` and `explore.sqlite` next to each source `current.sqlite`. Rebuild the dependent index after a source change. The street lookup requires an exact geometry digest. Comparisons require the matching register, survey and street file versions. The registered aerial comparison also checks the district and reviewed land use. The main map and independent property evidence remain available if an optional file is missing.

For local model development only, add `--study` to each `property:explore` command and run addr with `ADDR_EXPLORER_STUDY=1`. This requires the original, checksummed [tree height experiment](tree-height-models.md) under `data/reviews/eyes/training/tree-heights/reports/2026-12-12`. The report and trial values stay disabled by default. A trial must match the capture, model signature, crown identity, centre, radius and original height. It cannot replace a reviewed height or change the current map model.

## Source record

The December 2026 snapshot covers longitude 145.294 to 145.3564 and latitude −37.8055 to −37.7555. The street snapshot `93a6c21c6d463928` contains 1,001 [Vicmap Property road casements](https://discover.data.vic.gov.au/dataset/vicmap-property-road-casement-polygon) and 2,799 [Vicmap Transport road and trail lines](https://discover.data.vic.gov.au/en_AU/dataset/vicmap-transport-road-line). [Vicmap Tree Urban](https://discover.data.vic.gov.au/dataset/vicmap-vegetation-tree-urban-point) supplies historical positions and crown radii. The height reference uses older 2017–18 LiDAR. Those heights cannot validate the current size of a particular tree.

Vicmap Property, Transport and Tree Urban © State of Victoria, Department of Transport and Planning, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). addr projects, intersects and aggregates the records. The separately licensed Vicmap Basemaps imagery is processed locally at zoom 19. The indexes record the tile hashes, estimates and aggregated display classes. They contain no image tiles.

## Checks

```sh
scripts/ml/.venv/bin/python -m pytest -q scripts/ml/tests/test_street_explorer.py
node scripts/test-explorer.mjs
node scripts/test-explorer.mjs --register
task verify:explorer
task eyes:guard
```

The integration and browser checks use the December local data. Useful examples include [a possible crossing at 8 Yates Court](/explore?address=25192&layer=street), [an uncertain kerb at 67 Hull Road](/explore?address=25070&layer=street), [the parallel lane at 202 Lincoln Road](/explore?address=29839&layer=street) and [an official-only address at 32 Sheldon Avenue](/explore?address=50998190&addressUuid=vicmap-addr-50998190&layer=roofs).

A visual sanity check used 18 single-frontage examples that fit within a single source tile. After adding the service-lane check, 15 had both a readable visual estimate and an automatic width. The median absolute difference was 0.3 m in the same imagery and the largest was 1.25 m. One lacked a readable visual edge and two lacked an automatic width. This small check cannot support a survey accuracy claim. Wide and multi-lane streets need separate inspection.
