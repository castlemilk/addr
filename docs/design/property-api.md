# Property data in addr

Start with an address, then carry its UUID into every request. Explorer, the JSON API and the read-only MCP tools use the same property selection. Click **Use this data via API or MCP** below a property or scenario to copy the URL or the exact MCP tool arguments.

This interface runs in the local Next.js app. It reads the installed registers and model evidence. It has no write or publication endpoints. Nothing here configures a hosted MCP gateway, API keys, external access, multi-tenant permissions or a service quota. Keep the app on a trusted machine. Publishing an endpoint would require access controls and a review of the source licences.

## First read

Use the running app's port. Task defaults to 3008. The examples below use 3091. From the repository root with the app dependencies and local data installed, start a loopback server if needed.

```sh
pnpm dev --hostname 127.0.0.1 --port 3091
```

Read the catalogue, search for an address, check the match, then use its UUID.

```sh
base=http://127.0.0.1:3091/api/v1
curl -fsS "$base"
curl -fsS "$base/openapi.json"
curl -fsSG "$base/search" --data-urlencode 'q=27 Cambridge Road, Mooroolbark'
property="$base/properties/32db808e-1bd3-454c-a020-8512ee05b6e5"
curl -fsS "$property"
curl -fsS "$property/layers/elevation"
curl -fsS "$property/layers/trees?limit=5"
curl -fsS "$property/terrain"
curl -fsS "$property/model"
curl -fsS "$base/compare?metric=planningOverlap&suburb=MOOROOLBARK&overlap=any&group=site&limit=5"
```

A local row number can change after indexing. A district key like `vicmap-addr-50998190` identifies a Vicmap PFI. A number by itself always addresses a local row. Matching street text or coordinates alone cannot establish the property identity. Never silently select a suggested or ambiguous search match. A building or boundary can serve multiple units.

## Local MCP

Install the Python environment with `task setup:ml`. Launch the read-only server over stdio from the repository root. One of these commands is enough.

```sh
task mcp:properties WEB_PORT=3091
# Or invoke the server directly
ADDR_PROPERTY_API_URL=http://127.0.0.1:3091 scripts/ml/.venv/bin/python -m scripts.ml.property_mcp
```

Use the executable path, working directory and environment field supported by your MCP client. The origin is server configuration. Tools accept property identifiers and typed options only. The adapter allows loopback HTTP with an explicit port, ignores proxies, refuses redirects and caps each response at 2 MiB. It reads no API credentials. The existing `addr-review` process also registers the tools after a restart, alongside its independent editing and review tools. Use `addr-properties` for a read-only client.

For clients with resource support, browse `addr://property-api/catalog` and `addr://property-api/openapi.json`. Read the template `addr://properties/{key}` with the exact UUID from search to attach a property summary, for example `addr://properties/32db808e-1bd3-454c-a020-8512ee05b6e5`. These resources read the same live local responses as the tools. Existing `addr://addresses/{address_id}` resources on the review server refer to saved review records.

Pass `series=true` in HTTP or MCP to compare nine relative water levels, ten hourly shade estimates or eight wind directions with the other settings held fixed. Each point gives the tested value in `at` and the resulting share in `percent`. The current slider can fall between points.

Example `tools/call` parameters for the summer shade comparison follow. Use `include_grid` only when the caller needs all the samples.

```json
{
  "name": "explore_property_scenario",
  "arguments": {
    "key": "976f665f-0322-468d-b136-e29b4643b951",
    "scenario": "heat",
    "hour": 15,
    "season": "summer",
    "trees": false,
    "series": true,
    "include_grid": true
  }
}
```

| GET under `/api/v1` | MCP tool | What it returns |
| --- | --- | --- |
| `/` | `list_property_examples` | Examples, layer names, metrics, definitions and links |
| `/search` | `find_properties` | Up to 12 candidates for `q`. Optional paired `lat` and `lon` bias ranking |
| `/properties/{key}` | `get_property` | Exact address, site, linked titles, selected roof, canopy, nature strips, planning controls, terrain profiles, measurements, provenance and related URLs |
| `/properties/{key}/layers/{layer}` | `get_property_layer` | Paged GeoJSON FeatureCollection. Choose `lot`, `roofs`, `trees`, `ground`, `street`, `objects`, `survey`, `elevation` or `planning` |
| `/properties/{key}/model` | `get_property_model` | Closed building shell from the selected 3D Studio geometry with indexed faces, source and measurements |
| `/properties/{key}/terrain` | `get_property_terrain` | Local masked terrain grid in metres AHD |
| `/properties/{key}/scenarios/{scenario}` | `explore_property_scenario` | Reproducible inputs, estimated effects, limitations and source coverage |
| `/compare` | `compare_properties` | Rank address records by `metric`. Filter by inclusive `min` and `max`, called `minimum` and `maximum` in MCP. Choose `asc` or `desc` for `order` |

Comparisons default to MOOROOLBARK. Use `suburb=ALL` for the local register or `suburb=MOOROOLBARK-VICMAP` for the separate Vicmap district register. The two sets overlap. Layer and comparison pages default to 25 and allow up to 100 records. Continue at `page.nextOffset` until null. A rebuild can change page ordering, so preserve the source version or hash alongside any downloaded analysis.

Use `group=site` to match Explorer’s grouped results. The first matching address represents each shared site. The catalogue marks the metrics that support this with `siteGrouping`. The default is `group=address`. Counts in `measured` and `missing` always refer to addresses before filtering. `page.total` counts matches after filtering and grouping. For `metric=planningOverlap`, use `overlap=any` for positive intersections, or `partial`, `full` or `none` for separate groups. Omit the parameter to include all assessed records.

## Reading results

* The property response uses null for missing measures. A missing roof, survey or planning snapshot never establishes zero. An empty detection layer alone does not prove that an object is absent. Features may extend beyond a boundary, and shares range from 0 to 1. Keep source credits and the limitations with exports.
* GeoJSON is WGS84 longitude then latitude. Lengths are metres, areas are square metres and grade is rise divided by horizontal run times 100. AHD refers to Australian Height Datum. Heights above it are explicit fields, never an ellipsoidal GeoJSON Z. Profile samples include both endpoints at equal horizontal spacing. Survey observations and aerial estimates are separate.
* The street layer adds the sampled grid for each nature strip on that page. The frontage and road edge define the grid. Each row-major digit from 0 to 9 represents the fraction covered by a colour class in ninths. The original pixels are excluded.
* Mesh points are metre triples east, north and up from the returned **building** origin. Face groups are flat triangle arrays of zero-based point indices. Add `baseAhd` to relative heights only when the base is known. A plan-only model can have an illustrative roof profile. Compare `profile`, `source`, `notes` and the selected footprint before using derived measurements.
* Grid coordinates are local Mercator metres from the **address** origin. For index `i` let `c = i % cols` and `r = floor(i / cols)`. The centre is `east = west + (c + 0.5) × step` and `north = grid.north − (r + 0.5) × step`. Cells outside the lot, in holes and under roofs for sun or wind are null. Sampled area uses cell centres, so it can differ slightly from the exact plan area. Grid spacing is a computation choice, not survey accuracy.
* Unknown parameters, duplicate keys and invalid numeric bounds return 400. A missing record or route returns 404. A requested standalone surface without sufficient evidence returns 422. A failed data read returns 503. JSON errors carry `error.code` and `error.message`. A known address can still have a scenario with `result: null` and `unavailable` explaining the gap, while independent planning evidence remains available. Responses are private and uncached.

## Three comparisons to try

### 7 Hyde Park Walk · water level

```sh
site="$base/properties/c4fd2bc1-740a-41cd-98a9-71cb846e561c"
curl -fsS "$site/layers/planning"
curl -fsS "$site/scenarios/flood?rise=0.25"
curl -fsS "$site/scenarios/flood?rise=0.50"
```

The pink hatching shows the intersection with published [Vicmap Planning overlays](https://discover.data.vic.gov.au/dataset/vicmap-planning-planning-scheme-overlay-polygon) and [zones](https://discover.data.vic.gov.au/en_AU/dataset/vicmap-planning-planning-scheme-zone-polygon). The builder includes FO, LSIO, SBO, UFZ and their numbered schedules. It clips the features, keeps source identifiers and computes the **union** for the headline area. Individual feature areas may overlap. The clipper drops fragments below 0.01 m². Areas round to two decimal places. Percentages retain up to six decimal places for filtering, with extra precision at the endpoints to distinguish tiny clips from zero or full coverage. Decimal precision does not imply survey accuracy. Both layers and a complete lot inside the study window are required. An empty list with complete coverage means no retained overlap with the checked controls on the retrieval date. Check [Melbourne Water's explanation of flood controls](https://www.melbournewater.com.au/building-and-works/flooding-information-and-advice/flood-planning-controls-explained) for authoritative guidance.

The blue cells answer a separate hypothetical question. The flood calculation uses bare ground, so its roof and tree evidence counts are null. Raise a horizontal water surface 0–5 m above the estimated low point of the lot. Starting at the outside edge of the surrounding terrain grid, enter lower cells through shared sides. This leaves disconnected hollows dry until the water clears a path. Depth is the difference from bare ground, including under buildings. Positive grid values, including those below 1 cm, count towards the reached area. Zero means dry and null is outside the sampled lot. The model has no rainfall, drainage system, retaining walls, vegetation hydraulics, channel capacity, probability or arrival time. It cannot determine flood safety, flood level certificates or building compliance.

### 16 Cambridge Road · sunlight

```sh
site="$base/properties/976f665f-0322-468d-b136-e29b4643b951"
curl -fsS "$site/scenarios/heat?season=summer&hour=15&trees=true"
curl -fsS "$site/scenarios/heat?season=summer&hour=15&trees=false"
```

Change `hour` between 8 and 17 in Melbourne time. The two representative dates are 15 January (AEDT) and 15 July (AEST). [NOAA solar geometry](https://www.gml.noaa.gov/grad/solcalc/solareqns.PDF) provides the sun direction. Each open cell is tested against the slope, 3D roofs and estimated crown volumes within 40 m. A clear cell reports direct illumination relative to a surface facing the sun. A blocked cell has zero direct sun. `treeShadeM2` counts only the additional area shaded by trees. [Shade is one contributor to heat exposure](https://www.epa.gov/heatislands/benefits-trees-and-vegetation). The calculation has no temperature, evaporation, material, cloud or reflected radiation model.

### 28 Central Avenue · wind exposure

```sh
site="$base/properties/2d0850bc-1aa4-47b9-b7cf-c748f395bbc7"
curl -fsS "$site/scenarios/wind?bearing=315&trees=true"
curl -fsS "$site/scenarios/wind?bearing=135&trees=true"
```

`bearing` is the direction the wind comes **from**, clockwise from north. The arrows point downwind. Each open cell samples 28 upwind sightlines from 1.5 m above ground, at seven bearings within ±30° and four elevations from 0° to 15°. The calculation checks terrain, roof faces and crown volumes over 40 m. `openPercent` is the mean share of unobstructed directions. `treeScreenPoints` is the decrease in openness in percentage points with crowns enabled. It treats crowns as opaque while preserving clearances below branches. [Real shelter varies with vegetation structure and porosity](https://agriculture.vic.gov.au/farm-management/soil/erosion/effective-shelterbelt-design). This geometric comparison cannot estimate speed, gusts, turbulence or wind loads.

All three scenarios use [historical Vicmap ground data](https://www.land.vic.gov.au/maps-and-spatial/spatial-data/vicmap-catalogue/vicmap-elevation). Landscaping, recent development, missing objects and uncertain heights affect the result. Sun and wind require a full lot canopy scan. The comparison covers the selected lot and includes estimated screens in its surroundings. Disabling crowns changes the calculation without editing the source.

## Rebuild and verify

Use the existing [property registers, scene captures and comparison indexes](property-explorer.md#reproduce-the-indexes) and [elevation release](ground-elevation.md#rebuild-the-local-estimates). The repository omits local source imagery, large extracts and private model state. Search can still work with a partial installation. The end-to-end verification uses the study data for Mooroolbark, Ringwood and Docklands.

```sh
# Fetch both complete district windows only when a fresh snapshot is needed
task map:planning -- --refresh
# Recompute lot intersections offline after a register change
task map:planning
# Deterministic checks without the app or real property data
node scripts/test-scenarios.mjs
scripts/ml/.venv/bin/python -m pytest -q scripts/ml/tests/test_{flood_planning,property_mcp}.py
# Check a running app with its local registers
task verify:properties WEB_PORT=3091
# Regenerate the three miniature diagrams if the examples change
node scripts/scenario-previews.mjs
```

The refresh downloads fixed study windows. It does not send an address to the provider. It checks coordinate system, counts, ordering, codes and SHA-256 manifests before replacing the local pointer and SQLite release. Files live under `data/vicmap/planning` and `data/property-register/planning.sqlite`. Attribution for the transformed Vicmap data and sample diagrams is © State of Victoria, Department of Transport and Planning, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain the individual source terms for other providers.
