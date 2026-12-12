# Explore a site and its street

Start at [27 Cambridge Road](/explore?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&layer=street).
On the navigation map, turn on **Nature strip** beside **Explore property data**. Tap a frontage, possible path or crossing to open the street details. The layer is off by default. The map URL carries `street=1` while it is on. The street layer remains on when moving to a neighbour with street coverage. Browser Back and Forward restore each selected site and its layer setting.

On the map, focus search for nearby addresses or paste coordinates such as `-37.7899393918796, 145.325405757044`. The selected site is [32 Sheldon Avenue](/map?address=50998190&addressUuid=vicmap-addr-50998190). Select a house number, choose a location from a dark cluster, or inspect a linked roof. **Compare area** opens land slope when Elevation is visible, otherwise nature strip area when that layer is visible, or lot area by default.

In Explorer, switch between **Plan** and **Aerial**. **Layers** isolates the registered lot, different roof sources, street features, tree crowns, historical survey points and other detections. Select a row or a shape to inspect it. Selecting a feature updates the link. On a phone tap the label below the feature to see its details. Choose a specific photo to inspect its extent without adjoining images. Automatic view can fill gaps with other registered photos from the same provider. The tiles used to estimate a kerb and the photos on the screen can come from different flights.

Choose [**Elevation**](/explore?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&layer=elevation) to see historical contours and a profile across the lot. Drag along the graph or focus it and press the arrow keys to move the point on the plan. Switch between **From street** and **Along slope** when both are available. **Profile CSV** saves the samples for the chosen line. The [terrain guide](ground-elevation.md) explains which lines qualify, why a site can have no result and how to rebuild the estimates.

**Show surface detail** displays approximately one-metre cells. Green and purple show where green or dark pixels dominate, weighted by their share of each cell. Only pixels outside the estimated path and crossings contribute. The numeric totals use the underlying pixel samples before aggregation. Green cover may include tree crowns. Darkness can come from shadow, a dark surface or missing visibility. Neither figure is a measure of usable grass.

**Overview → Compare this property** opens the available measurements. Choose a measurement or [compare nature strips across the district](/explore?view=area&suburb=MOOROOLBARK-VICMAP&metric=strip). Click a bar to filter the map, then a dot to find the corresponding address in the list. Zoom in to separate nearby addresses, drag to pan and use **Fit area** to return. **Open site** follows the selected dot. The property view carries the selected measurement and its definition. A saved detection may lack a matching outline in today’s view. Choosing visible green or dark cover turns on surface detail. Type a street or number to narrow the matches. The filters, sort order, selected point and page are in the URL. Use **Include missing** to see gaps. A dash or “Unknown” means there is no supported value. Zero is a measurement. If a measurement has no results, Explorer checks for local coverage and links to it separately. For example, the saved solar detections are in the local register.

The feature list exports the filtered rows as CSV or WGS84 GeoJSON. The comparison list exports all its matching rows as CSV, including pages off screen. Retain source attribution and respect the source terms. These exports contain estimates and source references. Photos stay with their original providers.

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
