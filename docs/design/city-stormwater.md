# Nearby parcels, roads and City of Melbourne stormwater

Start with [301 Footscray Road, Docklands](/explore?address=2001&addressUuid=b865485a-4e90-4bcd-9caf-9494a9d02754). The address has no verified site outline in the local register. The public layers still place the pin in a parcel between Footscray Road and Mast Lane. The closest mapped pit is 48.60 m from the pin and the nearest pipe is 54.31 m away. Neither establishes a connection to the property.

For Mooroolbark, [compare two records for 2 Newman Road](#compare-the-address-pin-with-its-site) or [inspect the Cambridge Road parcel](/explore?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&nearby=1&siteOutline=1). The City of Melbourne drainage download does not cover these streets.

## Explore a pin

With both Vicmap extracts and the City files installed, open [Stormwater on the page of everything addr does](/everything?example=drains#nearby). The small plan uses the same geometry as Explorer. The circle there shows the drainage radius. The road and parcel layer has its own wider radius. **Explore records** opens the interactive plan. **Open 3D map** enables both groups of layers.

1. At Footscray Road, **Overview** opens the north-up plan. The dashed circle marks the 60 m drainage search. Yellow dots are pits, blue lines are pipes. Select a feature or use **Map pits and pipes** to inspect the source record. The distance line stops at the nearest point on the feature.
2. In **Parcels and roads**, switch **Parcels**, **Road casements** and **Roads and paths** independently. The 120 m search returns ten parcels, four road casements and 20 transport lines. Some are outside the visible plan. Use the record list or **Open map** to inspect them. Parcel PFI `456015688` contains this pin.
3. At [818 Bourke Street](/explore?address=5018&addressUuid=006c38b1-3c5f-43ea-95f5-b676f1eaeb8c&nearby=1), **Overview** shows the registered site and **Nearby** shows the pin searches. In the [combined map](/map?address=5018&addressUuid=006c38b1-3c5f-43ea-95f5-b676f1eaeb8c&stormwater=both&drain=pipe-1451331&surroundings=all), inspect pipe `1451331`. Its downstream field names pit `1151657`, 3,898.106 m from the nearer end. addr preserves the reference and the gap without drawing a connection.
4. **Copy link** on the map keeps the pin, active layers and selected record. Searching for another address clears the selected record. A saved record must still belong to the requested release. **GeoJSON** in a layer panel exports its selected groups, including records outside the current viewport. To inspect all pages or download an entire layer, open [**Use this data via API or MCP**](property-api.md#read-or-download-a-whole-layer) in Explorer.

### Find the closest road or trail

At [27 Cambridge Road](/explore?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&nearby=1), open **Parcels and roads**. Under **Closest to pin by type**, choose one of four records to see its source IDs and highlight it on the plan. Choose **Open map** to keep the selection in 3D. On a phone or tablet the same link appears beside **Clear selection**. The link keeps the checked layers, pin comparison and source version.

| Closest in the 120 m search | Distance from pin | Vicmap UFI |
| --- | ---: | --- |
| Road casement | 6.95 m | `896288156` |
| Unnamed trail | 9.69 m | `67112028` |
| Unnamed road | 22.0 m | `51103946` |
| Cambridge Road | 35.9 m | `51137562` |

The casement is an area. The other measurements end on transport lines. These horizontal distances cannot establish a kerb position, a right of access or walking distance. Each shortcut uses only the checked layers and current pin filter. When two distances tie, the first record by layer and UFI text appears. The full picker and export keep all matching records, including bridges and other transport types.

[Read the four records in one API or MCP call](property-api.md#find-a-road-or-trail-with-one-request). The **GeoJSON** button here recalculates the counts, pin matches and nearest features for the selected layers and pin filter.

### Cases worth checking

| Address | What to check in the December 2026 local data |
| --- | --- |
| [45 Newquay Promenade](/explore?address=4872&addressUuid=8ae67c18-2d4e-4126-8d6b-0cca8645c150) | 109 pits and 112 pipes. A full download from page nine includes all 221 features. |
| [62–106 Victoria Harbour Promenade](/explore?address=5012&addressUuid=0eab9a94-4b00-437e-9879-13e09634750c&nearby=1) | The council extract has no features within 60 m. The check ran. The Vicmap search finds 24 nearby records. |
| [27 Cambridge Road, Mooroolbark](/explore?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&nearby=1) | 81 ground parcels, one road casement and 24 transport lines. Council drain coverage is unknown. See [Vicmap Hydro](vicmap-hydro.md), [drainage catchments](site-design.md#compare-catchments-across-a-site) and [service areas](service-areas.md) for separate evidence. |
| [281A Cambridge Road](/explore?address=173026800&addressUuid=vicmap-addr-173026800&nearby=1) | 11 parcels within 120 m, with no road casements or transport lines in the search. |
| [1 Palmyra Way](/map?address=3036&addressUuid=510dacb0-7639-4394-9a9c-b134b333696e&surroundings=all) | The pin lies inside both a parcel and a road casement. The road and a trail share the name Palmyra Way. Their nearest points are 0.25 m and 48.1 m from the pin. |
| [1A Queens Bridge Street](/map?address=7009&addressUuid=ea52c6b0-8481-4e08-933a-4583ca6e9910&surroundings=all) | 25 nearby Vicmap records. No ground parcel contains the pin. |
| [401 Flinders Street](/map?address=9564&addressUuid=f31db5f3-4c74-4b96-84b9-9813563774cf&stormwater=pipes) | One pipe lacks a usable council reference. A local key permits selection within this extract. |
| [Flat 307, 500 Flinders Street](/map?address=9596&addressUuid=b74d00b4-d824-48a5-acb8-c7fe0d503d8f&surroundings=all) | 138 parcel and road records cover six default pages. |

## Compare the address pin with its site

Open [2 Newman Road in Nearby](/explore?address=28826&addressUuid=60aa7490-c2a0-4154-ab05-732cedc0a658&nearby=1). The red address pin lies in road casement `217575405`, about 263.2 m outside the registered site. The dashed blue line ends at the nearest edge. The blue Vicmap pin lies inside the outline, 278.7 m from the local point. Both records reference `VIC:52800942`. The difference matters when a search starts at the address point.

| Selected address source | Position against the registered site | Vicmap search within 120 m |
| --- | --- | --- |
| [Local record](/map?address=28826&addressUuid=60aa7490-c2a0-4154-ab05-732cedc0a658&surroundings=all&pinDistance=1) | 263.2 m outside | 126 features, road casement at the pin |
| [Vicmap record](/map?address=54164070&addressUuid=vicmap-addr-54164070&surroundings=all) | 7.87 m inside | 104 features, parcel `203465100` at the pin |

In Nearby, **Registered site outline** toggles the comparison. When the site is outside the search, the plan zooms out to fit both. The red pin and search radius stay fixed. On the map, **Compare pins** fits the measurement. **View Vicmap pin** selects a separate record and runs the searches there. Use Back to return. For close points such as [unit 18 at 66–74 Brice Avenue](/explore?address=26296&nearby=1), the markers can overlap at street scale. Compare the numbers before interpreting the picture.

Expand **4 records in both searches** at Newman Road. The circles are 120 m in radius and their centres are 278.7 m apart. They can still return the same road or casement because a single feature can cross both circles.

| Records | Local only | Both | Vicmap only |
| --- | ---: | ---: | ---: |
| Ground parcels | 101 | 0 | 89 |
| Road casements | 8 | 3 | 3 |
| Roads and paths | 13 | 1 | 8 |
| Total | 122 | 4 | 100 |

Under **Parcels and roads**, choose **Shared**. Pick the transport line with UFI `58433344`, then **View this record from the Vicmap pin**. The distance to the same line changes from 28.8 m to 21.8 m. The [API example](property-api.md#compare-the-nearby-searches) shows how to find the four shared keys.

At [3 Pebble Close](/explore?address=28663&addressUuid=1b8467d1-3347-4214-9ccd-eef576625007&nearby=1), both pins return 63 features. **Local only** isolates the one parcel with UFI `846314686`. The Vicmap search picks up parcel `846316162` instead. Choose **View 1 record unique to the Vicmap search** to inspect the second parcel at its original address point. The two distances are 119.1 m and 119.8 m, close to the search limit. Each single result is highlighted automatically. The magenta line ends at the nearest point on that parcel. Download either difference as one GeoJSON feature or carry it into 3D. The checked layers, search filter and highlighted feature survive a reload. An outdated comparison blocks the filtered display and download until you reset it.

At [27 Cambridge Road](/explore?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&nearby=1&siteOutline=1) the local pin is 6.95 m inside the site. Both it and [the Vicmap record](/explore?address=50999467&addressUuid=vicmap-addr-50999467&nearby=1&siteOutline=1) fall inside parcel `3228117`. The closest road casement is 6.95 m from the local pin and 7.98 m from the Vicmap point. The parcel, registered site and road casement come from separate records. Preserve their IDs even when edges coincide.

[The pin check](../../src/lib/pin-check.ts) requires a single distinct registered outline. Several titles may share one. It checks every part and interior ring, then measures horizontally to the closest edge using local GRS80 scales. It classifies the position before rounding. An absent or ambiguous outline leaves the result unknown. This measurement is independent of the [area scale for site design](site-design.md#what-the-lines-can-tell-you).

A separate Vicmap point is offered only for a recorded position conflict in the Mooroolbark register. The local ID, UUID, full address and coordinates must agree with the saved comparison. There must be one active, numbered, in-district Vicmap address with matching locality, unit, number and street, the same single property ID and the identical site geometry. Its point must be inside the site. This check never rewrites an address, assigns a roof, changes a draft or transfers imagery between records. [Read the result with Connect, HTTP or MCP](property-api.md#check-an-address-pin).

## Source and measurement limits

The two searches use the exact registered longitude and latitude. The public downloads contain no address queries. Each importer measures the shortest distance to the supplied geometry in a local azimuthal equidistant projection centred at the pin. It keeps the whole feature and reports metres. A line can extend well past the radius. Multiple units can share one pin. These counts describe mapped records near the pin, without assigning a lot, building, title, access right, easement or utility service.

The [Vicmap reader](../../src/lib/surroundings.ts) reconstructs a nearby feature's endpoint from the whole geometry, including internal rings. It projects vertices onto an [east and north plane at the pin](https://proj.org/en/stable/operations/conversions/topocentric.html) before finding the closest point on each segment. The reader omits the endpoint if the distance differs from the imported value by 0.001 m or more. This comparison tests numerical consistency only. The source geometry controls how accurately the line describes the ground.

**Stormwater** uses City of Melbourne [pits](https://data.melbourne.vic.gov.au/explore/dataset/stormwater-pits/), [drainpipes](https://data.melbourne.vic.gov.au/explore/dataset/drainpipes/) and the [municipal boundary](https://data.melbourne.vic.gov.au/explore/dataset/municipal-boundary/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). On 14 December 2026 the exports contained 21,113 pits and 17,242 lines. Portal processing dates were 13 November 2022 for pits and 28 November 2022 for lines and boundary. Survey dates and present condition remain unknown. A municipal boundary tests whether a pin is in scope. It cannot guarantee that all nearby assets have been recorded, particularly near the boundary.

The [importer](../../scripts/ml/city_stormwater.py) keeps source codes and zero values. For a named pit that resolves to a point, it compares both line ends to the pit and returns the smaller geodesic distance. Across the selected pipes, 1,414 references matched a pit number and 90 did not resolve. A match alone cannot establish flow direction, depth, capacity or a hydraulic network. [Site design](site-design.md) keeps these records separate from the terrain model.

**Parcels and roads** uses [Vicmap Property parcels](https://discover.data.vic.gov.au/dataset/vicmap-property-parcel-polygon), [road casements](https://discover.data.vic.gov.au/dataset/vicmap-property-road-casement-polygon) and [Vicmap Transport road lines](https://discover.data.vic.gov.au/en_AU/dataset/vicmap-transport-road-line) © State of Victoria, Department of Transport and Planning, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [importer](../../scripts/ml/vicmap_surroundings.py) fetched the inner Melbourne window from 144.935 to 144.974° E and 37.827 to 37.806° S on 14 December 2026. It excludes pins within 0.002° of a download edge to keep the search inside the window. It requests MGA2020 zone 55 coordinates (EPSG:7855) to preserve polygon detail before transforming to longitude and latitude. Of 5,198 parcels, 4,744 met the approved and ground tests (`status=A`, `z_level=G`). It also considered 992 ground casements and 2,578 transport lines. A transport line can describe a path, bridge or tunnel. A road casement defines mapped land extent and cannot locate a kerb.

**Mooroolbark and nearby streets** use a second fixed window, 145.292 to 145.3564° E and 37.8055 to 37.7555° S, with the same margin and geometry tests. The 14 December 2026 download held 24,570 parcels, of which 24,111 were approved ground parcels, plus 1,024 ground road casements and 2,893 transport lines. The search uses the complete district index. It stores results in 76 tiles so one lookup can read its own tile. A crossing road or parcel retains its full geometry. Each tile is checked against the release manifest before use.

## Rebuild and verify

Run from the repository root with the project Python environment and `data/australia_geo.db`. For the district and pin checks also install both property registers. Only the first three commands download public data. Preserve the cached inputs, metadata and checksums for a reproducible release. If the service is already running, restart it after installing new sources.

```sh
task map:city-stormwater
task map:surroundings
task map:surroundings:mooroolbark

# Rebuild offline from the same source files
scripts/ml/.venv/bin/python -m scripts.ml.city_stormwater
scripts/ml/.venv/bin/python -m scripts.ml.vicmap_surroundings
scripts/ml/.venv/bin/python -m scripts.ml.vicmap_surroundings --mooroolbark
task map:check-city-stormwater
task map:check-surroundings
task map:check-surroundings -- --mooroolbark
node scripts/test-surroundings.mjs --register
task map:check-pins

# With the app and property service running
task map:check-city-stormwater WEB_PORT=3008 -- --live
task map:check-surroundings WEB_PORT=3008 -- --live
task map:check-surroundings WEB_PORT=3008 -- --mooroolbark --live
task map:check-pins WEB_PORT=3008 -- --live
task verify:pin-checks WEB_PORT=3008
task verify:platform:nearby WEB_PORT=3008
task verify:surroundings:mooroolbark WEB_PORT=3008
task verify:stormwater WEB_PORT=3008
task verify:surroundings WEB_PORT=3008
task verify:layer-pages WEB_PORT=3008
```

The two inner Melbourne extracts cover 8,000 address records at 161 distinct pins. The Mooroolbark window covers 17,531 records at 16,394 distinct pins. It includes all 10,352 active numbered district records, 4,434 local Mooroolbark records, 2,628 in Croydon and 117 in Kilsyth. The checks read the original source files and compare the independently selected records, attributes and full coordinates to each page served by addr.

| Local extract | Distinct features near a pin | Pin–feature pairs | Pairs counting every address |
| --- | ---: | ---: | ---: |
| [City checks](../../scripts/ml/verify_city_stormwater.py) · `9162338d8341cd38fe1e113f` | 1,212 pits and 950 pipes | 9,247 | 402,147 |
| [Inner Melbourne Vicmap checks](../../scripts/ml/verify_surroundings.py) · `5e4bec9a249c0842d319ee06` | 390 parcels, 110 road casements and 322 lines | 9,626 | 429,300 |
| [District Vicmap checks](../../scripts/ml/verify_surroundings.py) · `5d3385db6c0fd1bda4d43270` | 14,222 parcels, 622 road casements and 1,583 lines | 1,372,968 | 1,471,245 |

In inner Melbourne, 159 pins fell inside a ground parcel and three inside a road casement. The independent projected closest-point and geodesic distance check differed from the stored distance by at most 0.000503 m. This measures agreement between two calculations on the same source. It does not establish survey accuracy.

In the district window, 16,382 pins were inside a parcel only, nine inside a road casement only and one inside both. Two pins for 109 Sherlock Road fell in neither. All 1,372,968 matches were checked through the live API. The largest distance difference was 0.0007413 m.

The same checks compared the nearest transport records with the original road labels and classes across both extracts. There were 448 choices in inner Melbourne and 38,434 in the district. At 415 pins a trail was closer than the nearest named road. At 269 an unnamed road was closer. These groups can overlap.

The live checks also tested all 1,366,039 endpoints for nearby features in these two extracts. Each point had to fall within 0.001 m of the original line or polygon edge in MGA2020. The largest difference was 0.000342 m, rounded up. The geodesic length from pin to endpoint differed from `distanceM` by at most 0.000504 m, rounded up. These are checks on calculations using the supplied geometry. A different observation on the ground can have a much larger discrepancy.

[The independent pin check](../../scripts/ml/verify_pin_checks.py) compared 26,031 local and 11,044 district register rows with one distinct outline. This includes district records outside the active numbered search. GEOS and addr agreed on all positions. Distance calculations agreed within 0.001 m. Of 146 outside pins, 113 were less than one metre from an edge. The live check found 21 separate matching Vicmap records. It followed all 21 links back to the original address and reconstructed each comparison from both paginated GeoJSON layers. Fifteen pairs had different totals, two had equal totals with different records and four had identical sets. Treat small offsets cautiously. A map comparison cannot determine the surveyed boundary.
