# Property data in addr

Start with a [suburb, postcode or street](#national-suburbs-and-property-evidence) or search for a specific address. Carry the locality’s SAL code into suburb requests and the address UUID into property requests. Explorer, the JSON API and the read-only MCP tools use the same property selection. Click **Use this data via API or MCP** below a property, scenario or design to copy a GET URL, Connect curl command or MCP tool arguments.

The local Connect-Go service reads the installed registers and model evidence. Next.js forwards the property paths to Go. The property service has no write endpoints or access controls. Keep it on a trusted machine. Publishing an endpoint would require access controls and a review of the source licences.

## First read

For a standalone API, run the following from the repository root with Go, Node (see `.nvmrc`), pnpm and Task. Leave the server running.

```sh
pnpm install --frozen-lockfile
task serve:properties SERVER_PORT=18091
```

Use another terminal to read the catalogue, search for an address, check the match, then use its UUID. These reads assume the [local property data](#rebuild-and-verify) is installed.

```sh
base=http://127.0.0.1:18091/api/v1
curl -fsS "$base"
curl -fsS "$base/openapi.json"
curl -fsSG "$base/search" --data-urlencode 'q=27 Cambridge Road, Mooroolbark'
property="$base/properties/32db808e-1bd3-454c-a020-8512ee05b6e5"
curl -fsS "$property"
curl -fsS "$property/layers/elevation"
curl -fsS "$property/layers/trees?limit=5"
curl -fsS "$property/assessment"
curl -fsS "$property/terrain?scope=lot"
curl -fsS "$property/record?dimension=roofs"
curl -fsS "$base/quality?suburb=MOOROOLBARK&metric=width&signal=conflict"
curl -fsS "$property/ground-section"
curl -fsS "$property/model?rainMm=10"
curl -fsS "$property/model?includeSun=true"
curl -fsS "$base/compare?metric=planningOverlap&suburb=MOOROOLBARK&overlap=any&group=site&limit=5"
```

A local row number can change after indexing. A district key like `vicmap-addr-50998190` identifies a Vicmap PFI. A number by itself always addresses a local row. Matching street text or coordinates alone cannot establish the property identity. Never silently select a suggested or ambiguous search match. A building or boundary can serve multiple units.

## National suburbs and property evidence

The [suburb release](suburb-intelligence.md) adds seven methods. The [suburb messages](../../proto/property/v1/suburbs.proto) define typed filters, readings and coverage. The same Go validation and evidence reader serve all three interfaces.

| Connect method | GET under `/api/v1` | Read-only MCP tool |
| --- | --- | --- |
| `SearchSuburbs` | `/suburbs` | `search_suburbs` |
| `GetSuburbProfile` | `/suburbs/{sal}` | `get_suburb_profile` |
| `GetSuburbBoundary` | `/suburbs/{sal}/boundary` | `get_suburb_boundary` |
| `ListSuburbProperties` | `/suburbs/{sal}/properties` | `list_suburb_properties` |
| `CompareSuburbs` | `/compare/suburbs` | `compare_suburbs` |
| `GetPropertyComparables` | `/properties/{key}/comparables` | `get_property_comparables` |
| `GetPropertyValuation` | `/properties/{key}/valuation` | `get_property_valuation` |

```sh
base=http://127.0.0.1:18091/api/v1
uuid=32db808e-1bd3-454c-a020-8512ee05b6e5
version=$(curl -fsS "$base/suburbs?q=3138&state=VIC" | jq -r .release.version)
curl -fsS "$base/suburbs/21755?version=$version"
curl -fsS "$base/suburbs/21755/boundary?preview=true&version=$version"
curl -fsSG "$base/suburbs/21755/properties" --data-urlencode "street=Cambridge Road" \
  -d "selected=$uuid" -d "locate=true" -d "version=$version"
curl -fsS "$base/compare/suburbs?codes=21755,20766&version=$version"
curl -fsS "$base/properties/$uuid/comparables?version=$version"
curl -fsS "$base/properties/$uuid/valuation?version=$version"
```

Keep `sal` and `postcode` as strings. The state filter takes an abbreviation. Search accepts a `measure` such as `price`, `income`, `rent`, `flood` or `properties`, inclusive `min` and `max`, and `coverage` of `installed`, `profile`, `measured` or `missing`. MCP uses `minimum` and `maximum`. A `bbox` gives west, south, east, north in degrees. Locality searches match intersecting bounding boxes. Property searches match exact pins inside the view. Comparisons accept two to six unique comma-separated codes. Check `samePeriod` before comparing medians.

Suburb and address pages default to 25 and 30 entries respectively, with a maximum of 200. Send `page.nextOffset` as `offset` with unchanged filters and `release.version` as `version`. HTTP 422 on a stale release requires a new first page. HTTP 503 means the release is unavailable. A valid profile with no installed properties returns an empty address page. Use `selected` for an exact UUID, `locate=true` to retrieve its page, `pin` for all addresses at that coordinate or `parcel` for a shared parcel key. A selection outside the filters cannot be located. A second register UUID can be present in `peerUuid`.

Read `release.sources` for source hashes, licences, attribution, counts and vintages. `GetPropertyValuation` nests the release under `evidence`. An unsupported estimate has `available=false`, null bounds and reasons. The comparable evidence endpoint returns the same evidence independently. Never substitute a suburb median for a missing estimate.

### Site screening

`QuerySites` and `query_sites` retain the existing district when `salCode` is omitted. Only `21755` is installed for district screening. Use `minLotM2`, `maxLotM2`, `minFrontageM`, `minDepthM`, `maxGrade`, `maxCoveragePercent`, `minRemainingM2`, `minCombinedM2`, `zoneCode`, `corner=candidate|single` and `heritage=mapped` alongside the existing controls, flood, utility and easement filters. MCP uses snake case, such as `min_lot_m2`. Measurements appear in `results[].screening`. Read [the screening assumptions](suburb-intelligence.md#reference-checks) before combining parcels. Continue with the returned site cursor and the same filters. Site release versions are independent of the national snapshot.

```sh
curl -fsSG "$base/sites" --data-urlencode "streetName=Cambridge Road" \
  -d salCode=21755 -d minLotM2=1200 -d maxLotM2=1500 -d minFrontageM=30 \
  -d minDepthM=35 -d maxGrade=10 -d maxCoveragePercent=20 -d minRemainingM2=1000 \
  -d minCombinedM2=3000 -d zoneCode=GRZ1 -d planningCode=DDO8
```

## Connect and OpenAPI

The [Protobuf service](../../proto/property/v1/property.proto) declares the read-only methods. Each catalogue operation lists its Connect `procedure`, GET `path`, `parameters` and `responseMediaType`. Use the [Go client](../../gen/go/property/v1/propertyv1connect/property.connect.go) or the [TypeScript client](../../src/gen/property/v1/property_connect.ts) with the server origin. A Connect JSON call for the same search works with curl.

```sh
curl -fsS -H 'Content-Type: application/json' -H 'Connect-Protocol-Version: 1' \
  --data '{"q":"27 Cambridge Road","limit":1}' \
  http://127.0.0.1:18091/property.v1.PropertyService/SearchProperties
```

The Go server embeds the [generated OpenAPI 3.1 document](../../internal/property/openapi.json). `GetOpenApi` returns it in `document`. Its GET binding returns the document directly. [Vanguard](https://github.com/connectrpc/vanguard-go) maps the annotated GET paths to the same Connect-Go handlers. The [catalogue snapshot](../../src/gen/property/v1/catalog.json) comes from the same `GetCatalog` implementation that serves `/api/v1`. Explorer and the MCP server can discover the operations offline.

`task start` and `task dev` run the property service alongside the other Go services. Use the app origin (default port 3008) for either kind of request. If you serve the property API separately, set `ADDR_PROPERTY_PORT` before building or starting Next.js in development. It overrides `SERVER_PORT` for the two property routes. Restart a server built before this change.

Only data reads need the bundled Node reader. Go starts up to two private processes on demand. The seven suburb and valuation methods use one process so a slow district scan cannot hold up an address list. The existing property methods share the other. Both use stdin and stdout and reuse Explorer's address selection, geometry and scenario calculations. To inspect the catalogue and schemas with Go alone, run `go run ./cmd/server -properties-only -port 18091`. If the bundle is missing, reads return 503. Run `task build:property-reader` and restart after changing Explorer's calculations.

## Local MCP

Install the Python environment with `task setup:ml`. Launch the read-only server over stdio from the repository root. One of these commands is enough.

```sh
task mcp:properties WEB_PORT=18091
# Or invoke the server directly
ADDR_PROPERTY_API_URL=http://127.0.0.1:18091 scripts/ml/.venv/bin/python -m scripts.ml.property_mcp
```

Use the executable path, working directory and environment field supported by your MCP client. The origin is server configuration. Tools accept typed search terms, locality or property identifiers and filter options. The adapter allows loopback HTTP with an explicit port, ignores proxies, refuses redirects and caps each response at 2 MiB. It reads no API credentials. The existing `addr-review` process also registers the tools after a restart, alongside its independent editing and review tools. Use `addr-properties` for a read-only client.

For clients with resource support, browse `addr://property-api/catalog` and `addr://property-api/openapi.json`. Read the template `addr://properties/{key}` with the exact UUID from search to attach a property summary, for example `addr://properties/32db808e-1bd3-454c-a020-8512ee05b6e5`. These resources read the same live local responses as the tools. Existing `addr://addresses/{address_id}` resources on the review server refer to saved review records.

Pass `series=true` in HTTP or MCP to compare nine relative water levels, ten hourly shade estimates or eight wind directions with the other settings held fixed. Each point gives the tested value in `at` and the resulting share in `percent`. Heat and wind include paired `withTrees` and `withoutTrees` percentages. Heat also returns `duration` with summary statistics and grids for direct sun and shade added by crowns. MCP omits the grids unless `include_grid` is true. The current slider can fall between points.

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
| `/properties/{key}` | `get_property` | Exact address, site, titles, roof, canopy, nature strips, planning controls, terrain, measurements, [nearest roads and trails](#find-a-road-or-trail-with-one-request), optional photo history, provenance and related URLs |
| `/properties/{key}/record` | `get_property_record` | [Readings and approved Fieldwork observations](#read-maintained-property-data) by address, source version and dimension |
| `/properties/{key}/assessment` | `get_site_assessment` | Exact district outline and linked addresses, planning and optional study clips, building support, nature strip, ground availability, optional neighbourhood heat and provenance |
| `/properties/{key}/station-wind` | `get_station_wind` | Nearby stations, weather at gauge hours, wind by direction and speed band, calm counts, air temperature, matched hours and coverage |
| `/properties/{key}/rainfall` | `get_rainfall` | Nearby gauges, daily checks, hourly rain, creek level and optional mean flow, available monthly totals and versioned inputs for the roof or site |
| `/properties/{key}/design` | `get_site_design` | Mapped controls, parcel links, sketch setbacks and exclusions, service coverage, surface storage, event volumes, proposal contacts, shadow, optional terrain and geometry |
| `/sites` | `query_sites` | Spatial selection, planning codes, block heat and tree cover, paired photo coverage and review points, combined filters, whole-site and clipped measurements, dissolved totals and paging |
| `/properties/{key}/layers/{layer}` | `get_property_layer` | Paged GeoJSON FeatureCollection. Choose `lot`, `roofs`, `trees`, `ground`, `street`, `objects`, `survey`, `elevation`, `planning`, [`providers`](#read-service-areas), [`stormwater` or `surroundings`](#inspect-nearby-drains-and-parcels) |
| `/properties/{key}/model` | `get_property_model` | Closed shell from 3D Studio with indexed faces. Supply `rainMm` (`rain_mm` in MCP) for gross rainfall and per-facet catchments. Request [seasonal sunlight](#compare-sunlight-on-a-roof) with `includeSun=true` |
| `/properties/{key}/terrain` | `get_property_terrain` | Masked terrain in metres AHD. `scope=lot` samples only the lot. The default `buffered` requires the surrounding grid |
| `/properties/{key}/ground-section` | `get_ground_section` | [Street section and surrounding runoff](#read-a-street-section-and-surrounding-runoff) with optional route geometry, terrain cells and sensitivity checks |
| `/properties/{key}/scenarios/{scenario}` | `explore_property_scenario` | Reproducible inputs, estimated effects, limitations and source coverage |
| `/compare` | `compare_properties` | Rank address records by `metric`. Filter by inclusive `min` and `max`, called `minimum` and `maximum` in MCP. Choose `asc` or `desc` for `order` |

Comparisons default to MOOROOLBARK. Use `suburb=ALL` for the local register or `suburb=MOOROOLBARK-VICMAP` for the separate Vicmap district register. The two sets overlap. Layer and comparison pages default to 25 and allow up to 100 records. Continue at `page.nextOffset` until null. A rebuild can change page ordering, so preserve the source version or hash alongside any downloaded analysis.

Use `group=site` to match Explorer’s grouped results. The first matching address represents each shared site. The catalogue marks the metrics that support this with `siteGrouping`. The default is `group=address`. Counts in `measured` and `missing` always refer to addresses before filtering. `page.total` counts matches after filtering and grouping. For `metric=planningOverlap`, use `overlap=any` for positive intersections, or `partial`, `full` or `none` for separate groups. Omit the parameter to include all assessed records.

## Read maintained property data

`GetPropertyRecord` is the common read operation for Fieldwork, Explorer, the map and MCP. Start with the exact address UUID. The `dimensions` list reports totals, the count with a source value (`measured`) and the count with an approved shared reading (`reviewed`). A source value may be a measurement, an estimate, a classification or a scenario. Consult its `source` and `subject`.

```sh
property=http://127.0.0.1:3094/api/v1/properties/29790
curl -fsS "$property/record?dimension=roofs&includeGeometry=true" > roofs.json
jq '.readings[] | select(.key=="roof.height") | {original,unit,source,reviewed}' roofs.json
version=$(jq -r .version roofs.json)
curl -fsS "$property/record?reviewedOnly=true&version=$version"
```

For MCP, call `get_property_record` with `key="29790"`, `dimension="roofs"` and `include_geometry=true`. For a property-wide check use `reviewed_only=true` without the dimension. The HTTP and Connect parameter names are `reviewedOnly` and `includeGeometry`. The default page is 50 fields. `limit` accepts 1–4,096. Geometry may shorten a page. Pass the returned `page.nextOffset` with the same `version` and filters until no next offset remains. A 422 on an old version means the record must be read again from the start.

The immutable field `version` binds a check to its exact source. The record `version` covers all fields, shared reviews and reader availability. Read `original` and `reviewed.value` as strings using the field's `kind` and `unit`. This preserves leading zeros and distinguishes missing data from zero. Geometry is optional on either side.

For an earlier analysis returned by `GetProperty`, join `saved[].recordKey` to `readings[].key` on the same address. These fields are in the `imagery` dimension. The key is opaque. Repeated structures have separate keys even when their areas are equal. At 16 Cambridge Road (30288) the earlier garage estimates are 33.054 and 39.716 m². If an older client stored a check by label alone, keep that revision separate until a reviewer can identify its subject.

- `fieldwork=connected` means the local reader completed the lookup. Zero matches means no shared current checks were found.
- `disabled` means no reader was configured. `unavailable` means the lookup failed. Both states keep the source data readable. Neither proves there are no checks.
- A shared review includes the value, date, method, revision, confirmation flag and optional WGS84 shape. The [Fieldwork guide](../annotation/property-data.md) describes how to plan, approve, update and withdraw a check. Private evidence, owner, notes, agent assessments and unreviewed values never enter this response.

## Find missing and conflicting data

Use `QueryPropertyQuality` on Connect, `GET /api/v1/quality` or `query_property_quality` in MCP. The catalogue lists the 23 supported metrics. The signal can be `all`, `linked`, `review`, `missing`, `outlier` or `conflict`. Private verification status, assignments and stale checks are available inside the authenticated Fieldwork workspace only.

```sh
curl -fsS "$base/quality?suburb=MOOROOLBARK&metric=width&signal=conflict&limit=20" \
  | jq '{records,addresses,linked,review,missing,outliers,conflicts,comparisons,version,page,rows}'
```

Counts describe the entire suburb. `page.total` describes the selected signal. Continue with the same suburb, metric, signal and `version` and use `page.nextOffset` as `offset`. Pages allow 1–2,500 rows. A changed version requires a fresh first page. Missing means no value on either linked record. Outliers use the upper and lower fences returned with the report. Read `notes` for source coverage.

For each field in `comparisons`, `compared` counts linked pairs with both readings and `conflicts` counts the pairs that differ. The top-level `conflicts` counts addresses once, even when two fields disagree. A zero denominator means no comparison was possible. A missing `roof.height` entry means that check was unavailable or outside the selected area. It covers only selected primary roofs with a saved CRM outline. In the local Mooroolbark example the strip width agrees for all 1,905 comparable pairs. The primary roof differs for one of two comparable pairs.

Both `GetProperty` and `GetPropertyRecord` return `identity`. Only `state=linked` identifies a rechecked pair. `groupId` groups that exact pair, while `siteGroup` can also be shared by separate units on the same site. Keep using a single address UUID to open an individual record or save a check. In Mooroolbark, try `32db808e-1bd3-454c-a020-8512ee05b6e5` and `vicmap-addr-50999467`. A record under review has no trusted peer.

## Choose independent measurement sites

| Purpose | Connect | HTTP GET | Read-only MCP |
| --- | --- | --- | --- |
| Find installed coverage | `ListMeasurementAreas` | `/api/v1/measurement-areas` | `list_measurement_areas` |
| Choose distinct lots | `QueryMeasurementSites` | `/api/v1/measurement-sites` | `query_measurement_sites` |

```sh
curl -fsS "$base/measurement-areas" | jq '.areas[] | select(.suburb=="MOOROOLBARK")'
curl -fsSG "$base/measurement-sites" --data-urlencode suburb=MOOROOLBARK \
  --data-urlencode metric=width --data-urlencode limit=12 \
  | jq '{version,suburb,metric,counts,page,first:.rows[0]}'
```

Coverage counts distinct mapped outlines with a numeric source reading, including zero. The available keys are `width`, `frontage`, `strip`, `buildings`, `crowns` and `canopy`. An absent key means this installation has no usable coverage for that measurement in the suburb. Defaults are Mooroolbark, width and 12 rows. Use a limit of 1–64. Continue with the same suburb, metric and `version` and pass `page.nextOffset` as `offset`. If the version changes, start again at the first page. A version identifies a selection. Obtain the exact reading version separately from the property record before saving work.

Only resolved addresses with a known outline enter the selection. An address pin outside the lot requires review. A row identifies one `siteGroup`, a representative `uuid` and all resolved address UUIDs in `members`. Keep an address and its register alias together. Use `members` to skip existing work locally without disclosing private check IDs. Keep the site identifier separate from the address UUID, especially for shared buildings. The endpoint returns source selection information. It cannot check training exclusions, site access or private assignments.

For each outline with a reading, the first matching condition wins. Rows alternate between groups in stable site order. Numeric estimates are omitted. When distributing work for blind collection, leave out the group, other unit details and mapped conditions. The [Fieldwork list](../annotation/property-data.md#prepare-independent-field-visits) does this and checks each target again when opened.

| `counts` key | Condition | Mooroolbark strip width |
| --- | --- | ---: |
| `shared` | More than one resolved address after pairing register aliases | 81 |
| `partial` | No registered aerial roof reading | 1,833 |
| `flat` | Mapped grade at most 2% | 166 |
| `slope` | Mapped grade at least 8% | 1,938 |

In this local example, 4,018 of 5,518 mapped lots with width data meet these conditions. The numbers precede workspace exclusions. A new Fieldwork list takes at most three from each group.

## Compare the source and effective model

The property API is read only. Use [Fieldwork](../annotation/property-data.md#check-a-roof-apply-a-correction-and-roll-it-back) to apply or roll back a shared correction. Approval on its own leaves the model unchanged. An applied reading includes the originating UUID, source version, revision, field key, unit, value, method, date and effect. On the linked record the originating UUID can differ from the requested UUID.

| Operation | How to read the result |
| --- | --- |
| `GetPropertyRecord` | Each reading retains `original`, optional `reviewed` and optional `applied`. Use `applied.value` when present and otherwise `original` for the effective reading. |
| `GetProperty` | `applied[]` identifies corrections used in the property context, such as a corrected current metric or an estimated feature height. Consult the full record for applications that affect only that reading. |
| `GetPropertyModel` | The default model reports an applied roof adjustment when one matches. `original=true` reads the source. `trialHeightM` previews a peak on the source without saving anything. |

```sh
curl -fsS "$property/model?original=true" | jq '{sourceVersion,eaveHeightM,measurements}'
curl -fsS "$property/model?trialHeightM=6.5" | jq '{sourceVersion,trialHeightM,eaveHeightM,measurements}'
curl -fsS "$property/model" | jq '{sourceVersion,applied,eaveHeightM,measurements}'
```

The 6.5 m example is a trial input. It is not a surveyed height. The corresponding MCP calls use `get_property_model` with the address `key` and either `original: true` or `trial_height_m: 6.5`. The peak must be positive and at most 150 m. A trial that pushes the eaves through the ground or fails the solid checks is rejected. A changed source, broken link or unavailable reader cannot supply an effective override. Inspect the returned warnings and record notes.

## Read a street section and surrounding runoff

[Open the example](http://127.0.0.1:3008/explore?address=29790&layer=elevation&section=1&runoff=1). Select **Use this data via API or MCP** for a request matching the current controls. The section and the flow paths have separate coverage. A missing section can coexist with usable runoff at a site without street data.

Use the `property` variable from [First read](#first-read). The GET binding, Connect method `property.v1.PropertyService/GetGroundSection` and MCP tool `get_ground_section` all use the same [protobuf request](../../proto/property/v1/ground_section.proto).

```sh
curl -fsS "$property/ground-section" > ground.json
jq '{frontages, sectionUnavailable, runoffUnavailable,
     section: (.section | {start, fallToBuildingM, fallOnLotM}),
     runoff: (.runoff | {marginM, contributingM2, incomingL, comparison})}' ground.json

# Keep the release fixed and move the line 30% of the way along the first frontage.
version=$(jq -er .version ground.json)
curl -fsSG "$property/ground-section" \
  --data "version=$version" \
  --data 'frontage=1&alongPercent=30&excessMm=10&marginM=80&includeMap=true' > ground-map.json
jq '.section as $s | $s.marks[] | {kind, start: $s.samples[.sample], endSample}' ground-map.json
```

An equivalent first call over MCP uses a string key.

```json
{"name":"get_ground_section","arguments":{"key":"29790","along_percent":50,"excess_mm":10,"margin_m":40}}
```

| Parameter | How to use it |
| --- | --- |
| `frontage` | One-based number from `frontages`. Omit it for the longest mapped frontage. |
| `alongPercent` | 0–100 from the first to the last vertex. Defaults to 50. A line along an edge or across an ambiguous corner can be unavailable. |
| `excessMm` | Uniform mobile water after losses outside the lot, from 0 to 1,000 mm. The illustrative default is 10. Zero retains the dry paths. |
| `marginM` | Use 40 (default) or 80 metres of surrounding ground. `runoff.comparison` describes the other window when the surface is complete. The windows overlap. Never add the volumes. |
| `includeUpstream` | Defaults to false. Follow connected uphill cells outside the window. Use `include_upstream` over MCP. |
| `includeMap` | Defaults to false. Set true to include WGS84 `features`, each entry's `trace` and the routing `grid`. Use `include_map` over MCP. |
| `version` | Copy the response value when changing controls. A stale source version or unknown frontage returns 422. Request the current list again without those two fields. Invalid input ranges return 400. |

`section.marks` reference zero-based indices into `section.samples`. A span extends from `sample` to `endSample`. Check `section.start` before comparing distances. Positive falls indicate descent along the line. A missing `fallToBuildingM` can mean that a line misses the building or that heights are missing. See `hasFootprint`, `notes`, `sectionUnavailable` and `runoffUnavailable` before treating any absence as zero.

With `includeMap=true`, use row-major offset `i = row × cols + col`. The centre is `west + (col + 0.5) × stepM` east and `north − (row + 0.5) × stepM` north of `grid.origin` in [local metres](../../src/lib/local-mercator.ts). `downstream[i]` is a cell index, −1 at a low or flat point, −2 on a tied descent or −3 in the neighbour collar. Positive `entryIds[i]` select an entry by **ID**, independent of its rank in the area-sorted array. Zero denotes an exterior cell without a path into the lot, −1 an interior cell and −2 the collar. IDs apply to a single window and version. Use `trace` for exact lot and building intersections between cell centres.

The [method and worked checks](ground-elevation.md#trace-a-street-section) cover how historical terrain, a finite window and grid placement affect these estimates.

With `includeUpstream=true`, `runoff.upstream` includes the selected window and the additional connected terrain. Keep the base totals and the two-window comparison separate. Each entry retains its base `cells` and adds `additionalCells`. `returnedCells` is the subset of extra cells that leave the window and come back before first entering the lot. A positive `terrainGaps`, `reachedDistanceLimit` or `reachedCellLimit` marks a partial search. With `includeMap=true`, each `upstream.runs` row starts at a signed `firstCol` relative to the original grid and continues east for `cells` positions assigned to `entryId`. The displayed trace follows a longest connected branch. [Check the extended area against the raster](ground-elevation.md#follow-connected-upstream-ground).

## Read or download a whole layer

Open **Use this data via API or MCP** on an address and choose a layer under **GeoJSON layers**. The range and page control describe the request in the code box. **Preview properties** shows the attributes of any feature on that page. **Open page JSON** includes its geometry. **Download full GeoJSON** saves all pages together, with the source credits, warnings and layer version. The map panels have separate buttons for exporting only their current selection.

For example, at [45 Newquay Promenade](/explore?address=4872&addressUuid=8ae67c18-2d4e-4126-8d6b-0cca8645c150), the first page of `stormwater` contains 25 of 221 features in the December 2026 local extract. The following commands request the next page with the same version.

```sh
key=8ae67c18-2d4e-4126-8d6b-0cca8645c150
drains="$base/properties/$key/layers/stormwater"
first=$(curl -fsS "$drains")
printf '%s\n' "$first" | jq '{layerVersion, page}'
version=$(printf '%s\n' "$first" | jq -er '.layerVersion')
offset=$(printf '%s\n' "$first" | jq -er '.page.nextOffset')
curl -fsSG "$drains" --data-urlencode "offset=$offset" --data-urlencode "layerVersion=$version" | jq '.page'
```

In Connect, call `GetPropertyLayer` with `key`, `layer`, `offset` and `layerVersion`. In MCP, start with the following call. Use `offset` and `layer_version` on subsequent calls.

```json
{"name":"get_property_layer","arguments":{"key":"8ae67c18-2d4e-4126-8d6b-0cca8645c150","layer":"stormwater"}}
```

1. Start without a version. Use the returned `page.nextOffset` until it is null. Keep the first `layerVersion` even if the number of features stays the same. The token covers the address, layer, metadata, feature order, geometry and properties. Changing the page size alone leaves it unchanged.
2. If the pinned read fails with HTTP 422 or Connect `failed_precondition`, check coverage and discard earlier pages. Start at offset zero without a version. A malformed token returns HTTP 400. A token can detect changes but cannot load a previous release.
3. Append `features` in order and check the final count against `page.total`. For `street` append `street.surfaces` as well. The grid with a matching `key` belongs to that feature. Retain the collection metadata and omit the pagination object from the combined file.

## Check an address pin

Start with `results[].preview.pinCheck` on Connect `SearchProperties`, HTTP `GET /api/v1/search` or MCP `find_properties`. When several results share a label, compare `relation` and `edgeDistanceM` before choosing a UUID. A match can have `sharedBoundary` and still use a different point.

```sh
curl -fsSG "$base/search" --data-urlencode 'q=18/66-74 Brice Ave' |
  jq '.results[] | {uuid, ambiguous, sharedBoundary, pin: .preview.pinCheck}'
```

The local extract returns two records for that unit, also found with `Unit 18 66-74 Brice Avenue`. The district point `vicmap-addr-172867007` falls 1.427 m inside the outline. The local point `4fd133e1-4202-4e1e-a78e-f4c4d38b448a` falls 0.513 m outside. A small offset can reflect map precision. Keep the original UUID and source spelling when opening a result.

Read the chosen record's `pinCheck` on Connect `GetProperty`, HTTP `GET /api/v1/properties/{key}` or MCP `get_property`. The full response can also include `vicmapAlternative` on a local record or `localAlternative` on its verified Vicmap counterpart. Search previews omit both alternatives. Check the pin before treating a nearby feature as evidence about a site.

```sh
local_pin="$base/properties/60aa7490-c2a0-4154-ab05-732cedc0a658"
curl -fsS "$local_pin" | jq '{address, titles, pinCheck, records: .layers.surroundings.count}'
other=$(curl -fsS "$local_pin" | jq -er '.pinCheck.vicmapAlternative.address.uuid') &&
  curl -fsS "$base/properties/$other" | jq '{address, titles, pinCheck, records: .layers.surroundings.count}'
```

- `relation` is `inside`, `boundary` or `outside`. `edgeDistanceM` is the horizontal distance to the closest point on **any** edge, including an interior ring. An inside point can have a positive distance. Use the relation for classification since tiny distances can round to zero. `nearestEdge` has WGS84 `lon` and `lat`.
- An absent check means the register lacks a single measurable site outline. It may have several possible surfaces. A nearby parcel containing the point cannot resolve that ambiguity.
- `vicmapAlternative` is optional. It supplies a separate address, its own `edgeDistanceM` inside the registered site and the straight-line `separationM` between records when [the district matching checks](city-stormwater.md#compare-the-address-pin-with-its-site) pass. A client must choose its UUID explicitly to change the search origin. Keep the original record, layer versions and exports separate.
- `localAlternative` is the reverse link from the inside Vicmap pin to the outside local pin. It requires one local conflict with matching unit, street and number and a forward check back to the selected record. The alternative's `edgeDistanceM` always measures **that other point**. The top-level `pinCheck` measures the selected address.

In the December 2026 local extract, `get_property(key="28826")` returns the 2 Newman Road pin 263.232 m outside the registered site with 126 nearby features. `get_property(key="vicmap-addr-54164070")` uses the point 278.693 m away, 7.874 m inside the same site, with 104 nearby features. The precision shows calculation output. These values cannot establish surveyed positions.

### Compare the nearby searches

For a matching pair, `pinCheck.vicmapAlternative.nearby` and `pinCheck.localAlternative.nearby` return the same comparison. It groups records by **source layer and UFI**. Combine `properties.surrounding.layer`, a dot and `properties.surrounding.ufi` to look up a feature. A parcel and a road can have the same UFI. Use the local response for `localOnly` and the Vicmap response for `vicmapOnly`. Both contain `shared`. The keys follow distance order from the relevant pin. Shared keys follow the local order even when you start from Vicmap. Read each pin's layer to get its own distances.

```sh
curl -fsS "$base/properties/28826" | jq '
  .pinCheck.vicmapAlternative as $pair |
  $pair.nearby | if . == null then "Comparison unavailable" else
    {peer:$pair.address.uuid, version, radiusM, localOnly:(.localOnly|length),
     shared, vicmapOnly:(.vicmapOnly|length)} end'
```

At 2 Newman Road both searches use 120 m. They share three road casements and `tr_road.58433344`. The local search alone returns 122 further features, and the Vicmap search alone returns 100. At [3 Pebble Close](city-stormwater.md#compare-the-address-pin-with-its-site) the totals agree but one parcel changes.

The service omits `nearby` unless both pins have coverage with the same `surroundings.version` and `radiusM`. Within a comparison an empty list means zero matches. The comparison's `version` identifies the common source release. Each address has its own pagination token. Start [`GetPropertyLayer`](#read-or-download-a-whole-layer) at offset zero for each UUID and carry that response's `layerVersion` through its subsequent pages. For a filtered browser export, `uuid` identifies the selected pin, `comparisonUuid` identifies the other pin, `selection` lists the enabled layers and `scope` is `shared`, `localOnly` or `vicmapOnly`. The `surroundings` summary still describes the selected pin's full search.

## Inspect nearby drains and parcels

Use [the inner Melbourne and Mooroolbark extracts](city-stormwater.md) to check features around a registered pin, including a pin with no confirmed lot. Both layers return whole geometries in longitude, latitude order. An optional summary on `GetProperty` supplies the source release and counts. With no coverage, the summary is absent, the corresponding layer count is null and a layer request returns 422. A covered pin with zero matches returns an empty collection.

```sh
foot="$base/properties/b865485a-4e90-4bcd-9caf-9494a9d02754"
curl -fsS "$foot" | jq '{stormwater, surroundings}'
curl -fsS "$foot/layers/stormwater" | jq '.features[].properties.stormwater | {key,distanceM,upstream,downstream}'
curl -fsS "$foot/layers/surroundings?limit=100" | jq '.features[].properties.surrounding | {layer,ufi,pfi,relation,distanceM,nearestPoint}'
```

- `stormwater` covers City of Melbourne pits and drainpipes within 60 m. `properties.stormwater` includes a local key, source attributes, distance to the closest point and that point's `nearestLon` and `nearestLat`. When a named pit can be located, `endpointGapM` measures the shorter distance to either end of the line. This cannot confirm connectivity or flow.
- `surroundings` covers approved ground parcels, ground road casements and transport lines within 120 m. The two extracts have separate versions. At 27 Cambridge Road the district search returns 106 nearby features, including parcel PFI `3228117`. City of Melbourne stormwater is unavailable there. `properties.surrounding` identifies each record by `layer` and `ufi`. Use `relation` and `surroundings.atPin` before rounding distance. Several features can contain or touch the same pin.
- For a nearby feature the layer can include `properties.surrounding.nearestPoint` with WGS84 `lon` and `lat`. Draw the distance line from the selected address to that point and label it with the supplied `distanceM`. Omit the line when the endpoint is absent. Pins on or inside the feature have no separate endpoint. At 27 Cambridge Road the first road casement is 6.95 m from the local pin.
- `stormwater.version` and `surroundings.version` identify the source extract across pins. Use the top-level `layerVersion` for pagination within one address.

### Find a road or trail with one request

`GetProperty` and the MCP tool `get_property` return [up to four nearest records, as on the unfiltered plan](city-stormwater.md#find-the-closest-road-or-trail). The result describes the address pin. It can differ for a second pin on the same site.

```sh
curl -fsS "$base/properties/32db808e-1bd3-454c-a020-8512ee05b6e5" |
  jq '.surroundings | {radiusM, nearestTransport}'
```

- At 27 Cambridge Road the nearest `roadCasement`, `trail`, `unnamedRoad` and `namedRoad` are 6.95, 9.69, 22.046 and 35.888 metres from the pin. The named road is Cambridge Road, UFI `51137562`. Keep `layer` with `ufi` to identify a feature.
- At 281A Cambridge Road (`vicmap-addr-173026800`), `nearestTransport` is `{}`. The checked 120 m search returned 11 parcels and no matching transport features. Missing `surroundings` means there is no verified coverage.
- An omitted type within `nearestTransport` has no match in the search. If the pin falls inside a road casement, its distance is zero and `nearestPoint` is absent. At 1 Palmyra Way both a road and a trail are named Palmyra Way. Read the field and UFI before using the distance.
- Each API page carries the full pin summary, even when the nearest record falls on a different page. Use `get_property_layer` with `layer="surroundings"` for geometry. The GeoJSON from the **Parcels and roads** panel in the app recalculates the counts, `atPin` and `nearestTransport` for the exported subset.

## Read service areas

Use `GetProperty` to read `serviceAreas`, then `GetPropertyLayer` with `layer="providers"` for [the local electricity and water map](service-areas.md). Explorer includes **GeoJSON layers → Utility service areas** in **Use this data via API or MCP**.

```sh
curl -fsS "$property" | jq '.serviceAreas.areas[] | {name, role, relation}'
curl -fsS "$property/layers/providers?limit=100" | jq '.features[] | .properties.serviceArea'
```

The corresponding MCP call is

```json
{"name":"get_property_layer","arguments":{"key":"32db808e-1bd3-454c-a020-8512ee05b6e5","layer":"providers","limit":100}}
```

- `layers.providers.count` includes every area in the window. Filter `relation` by role. `inside` covers the registered address pin, `boundary` puts the pin on a published edge and `nearby` misses it. Keep multiple matches and gaps. No relation establishes a physical connection.
- Each feature is a WGS84 MultiPolygon with `properties.addressUuid` and `properties.serviceArea`. The pair `layer` and `id` identifies a record within a version. `serviceAreas.bounds` gives west, south, east and north. The summary covers the whole window even when the features span several pages. Check `uuid` and `serviceAreas.version` on every page and follow `page.nextOffset`.
- Missing coverage, an unreadable file or an invalid checksum omits `serviceAreas`. The JSON count is `null` and the layer request returns HTTP 422 or Connect `FailedPrecondition`. A verified window can have no match at the pin while still containing nearby areas.

## Read nearby survey marks

[GetProperty](#connect-and-openapi) and MCP `get_property` include an optional `surveyMarks` object. Use the same address key as for the terrain request. For example, run this after [First read](#first-read).

```sh
curl -fsS "$property" | jq '.surveyMarks | if . == null then "Unavailable" else
  {version, terrainVersion, radiusM, marks: [.marks[] |
    {ufi, name, distanceM, heightAhdM, terrainAhdM, groundToMarkM, heightTechnique, heightClass, smesSymbol}]} end'
```

```json
{"name":"get_property","arguments":{"key":"32db808e-1bd3-454c-a020-8512ee05b6e5"}}
```

At 27 Cambridge Road, PM 68 (`ufi=52351907`) is 211.44 m from the address pin. The published mark is 111.62 m AHD. The historical ground estimate at that location is 111.37 m AHD. The mark's offset is unknown. [Compare the source records](ground-elevation.md#compare-survey-marks-with-the-terrain) or [install and verify the snapshot](ground-elevation.md#install-and-check-the-marks).

- `marks` lists qualifying points within `radiusM`, ordered by the displayed distance and UFI. `lon` and `lat` use GDA2020. `eastingM` and `northingM` are the original MGA2020 zone 55 values. Preserve `number` as a nine-character string.
- `heightClass` is `estimated`, `levelled` or `level-adjusted`, derived from `smesSymbol`. Older snapshots omit both fields. Keep an absent class unknown. `heightTechnique` describes how the mark height was obtained. Horizontal adjustment is independent of the height class.
- `terrainAhdM` is sampled independently at each mark. `surveyMarks.terrainVersion` identifies the grid used, including when the address has no lot profile. A missing matching release suppresses the sample. At `vicmap-addr-51341104`, PM 249 has an estimated ground height of 111.77 m AHD while the property’s `elevation` is empty.
- An empty list means no qualifying marks in a covered window. An absent `surveyMarks` means unavailable. The importer checks the source pages and the reader verifies the local checksum. The pin must be at least 265 m inside the snapshot to allow for the 250 m search and the difference between feature and adjusted positions.
- `heightAhdM` is the published mark height. `terrainAhdM` and `terrainVersion` describe a separate grid lookup. Missing estimates, `groundToMarkM` and `verticalUncertaintyM` stay unknown. The raw offset retains its published sign. No offset is applied.
- `source`, `credit`, `licence`, `fetched` and `version` identify the Position extract. `heightDate` and `positionDate` refer to publication of those individual values. The [`survey` property layer](#compare-tree-outlines-and-survey-points) contains historical tree points.

## Compare tree outlines and survey points

Read `trees` and `survey` separately with [GetPropertyLayer](#connect-and-openapi). The first returns aerial polygons. The second returns historical locations on the lot and its mapped strip. A current crown has no guaranteed one-to-one relationship with a historical point. Always follow `page.nextOffset` until it is null.

```sh
site="$base/properties/vicmap-addr-51696510"
curl -fsS "$site/layers/trees?limit=100" |
  jq '.features[].properties | {label, area, height, notes}'
curl -fsS "$site/layers/survey?limit=100" |
  jq '{page, records: [.features[].properties | {kind, height, radius, facts}]}'
```

```json
{
  "name": "get_property_layer",
  "arguments": {"key": "vicmap-addr-51696510", "layer": "survey", "limit": 100}
}
```

At 121–123 Taylor Road the tree layer includes a 5,534.38 m² canopy patch. Its height is absent because the model cannot support one height across this outline. The survey contains 43 records, with 22 positions inside this shape. Match survey records by their **Survey ID** fact. The nearest trunk and the number of trees present today remain unknown. See [the 3D controls and data source](property-explorer.md#compare-aerial-outlines-with-historical-tree-heights).

## Review dated photos

Start with [the comparison at Hull Road](site-explorer.md#compare-dated-photos). The optional archive is read locally. Ordinary calls to `GetProperty` and `QuerySites` skip archive access. The [property request](../../proto/property/v1/property.proto), [history fields](../../proto/property/v1/evidence.proto) and [district filters](../../proto/property/v1/sites.proto) generate the HTTP and Connect contract.

```sh
base=http://127.0.0.1:18091
curl -fsS "$base/api/v1/sites?minPhotoPercent=80&overview=ids"
curl -fsS "$base/api/v1/sites?photoReview=paving"
curl -fsS "$base/api/v1/properties/vicmap-addr-50999175?includeHistory=true"
curl -fsS -H 'Content-Type: application/json' -H 'Connect-Protocol-Version: 1' \
  --data '{"photoReview":"paving"}' "$base/property.v1.PropertyService/QuerySites"
curl -fsS -H 'Content-Type: application/json' -H 'Connect-Protocol-Version: 1' \
  --data '{"key":"vicmap-addr-50999175","includeHistory":true}' "$base/property.v1.PropertyService/GetProperty"
```

The same reads over MCP use `query_sites` and `get_property`.

```json
[
  {"name":"query_sites","arguments":{"min_photo_percent":80}},
  {"name":"query_sites","arguments":{"photo_review":"paving"}},
  {"name":"get_property","arguments":{"key":"vicmap-addr-50999175","include_history":true}}
]
```

- `minPhotoPercent` accepts 0 to 100 inclusive. Zero still requires at least one shared pixel. Coverage is the fraction of whole-lot pixel centres valid on both dates, including land outside a drawing. The filter compares the unrounded number. For example, the interface rounds 27 Cambridge Road to 6.61%. The exact fraction is 1,594 / 24,116, so it passes 6.60 and misses 6.61.
- `photoArchive` gives district counts and a version. For later pages pass `snapshot`, `photoVersion` and `cursor` from the same search. A review version includes the current comparison results. Start again after changing filters. A missing archive or version mismatch returns 422. Ordinary property reads remain available. A single property with no verified pair has `history.unavailable` on an opted-in read.
- `photoCoverage` has two acquisition records, `sampledM2`, `sharedM2` and `litM2`. Overlapping tiles compete on shared area. One pair supplies the result. Six of the 104 sites here are visible in both pairs. `photoPercent` maps matched representative IDs to percentages for `overview=ids`, `map` or `control`.
- `photoReview` takes `flagged`, `roof`, `canopy`, `paving` or `other`. A category selects whole lots. The review still includes every point, including other contexts on a matching site. Combine with `minPhotoPercent` to demand more complete coverage. On this snapshot the paving query finds 216–218 Hull Road. Its six patches total 30.9 m², including 4.9 m² in mapped paving.
- Request `overview=ids` with a review filter for map points across **all** matching sites, even when `limit=1`. The keys in `photoReviews` are the same representative IDs used for `photoPercent`. Each value matches `photoCoverage.review` on the corresponding row. The `map` and `control` overviews also include the point sets. Ordinary paged responses keep the map empty. Use the original index in `spots` plus one when linking to a review point. The second point at Hull Road remains point 2 after filtering for paving.
- For the same set of points, pass `photoCoverage.review.addressUuid` to `GetProperty` with `includeHistory=true`. Check `history.version` against `photoCoverage.review.version`. Each `spot` carries a longitude, latitude, current outline category and area. The point is a pixel inside the patch, close to its centroid. The response contains no photo bytes, private file paths or asset URLs.
- `history.areas` provides the lot and four disjoint contexts. Roof outlines take priority over tree crowns, then paths and paving. The rest is `other`. `flaggedM2` is absent when no usable pixels remain. Zero means the comparison ran and no patch passed the threshold.

[Registration checks](../../src/lib/history/read.ts) require distinct acquisition dates, IDs and source pixels, at least six accepted alignment windows, reported coverage of at least 35% and a held-out residual of at most two pixels. Reports must match the saved image, grid dimensions, PNG checksums and coverage masks. [The comparison](../../src/lib/history/measure.ts) excludes brightness outside 50–240 of 255, corrects the median scene colour offset and allows for local displacement in both directions. A patch needs a root-mean-square RGB difference of at least 35 over a connected area of at least 4 m² within the same outline category. Seasonal colour, shadows and perspective can produce flags. These measurements do not establish completed works or confirm a mapped building still exists.

### Check the local archive

The reader expects `data/roof-review-loop/multidate/stacks/<stack>/report.json` and the corresponding aligned PNGs, masks and saved `data/scenes/<scene>` reference. The [existing registration pipeline](../../scripts/ml/scene_stack.py) produces these records. The [independent check](../../scripts/ml/verify_history.py) uses two locally installed stacks, `ae850f977bb18b12` and `56f299a6cbcb3cc5`. It rebuilds the masks and connected patches with Shapely, NumPy and OpenCV. Run the full check against the service using the same local files.

```sh
node scripts/test-history.mjs
node scripts/test-survey-marks.mjs
ADDR_PROPERTY_API_URL=http://127.0.0.1:18091 ADDR_EXPECT_HISTORY=1 \
  scripts/ml/.venv/bin/python -m scripts.ml.verify_history --all
ADDR_EXPECT_HISTORY=1 task verify:properties WEB_PORT=3008
```

To check the empty state, use a separate installation with the optional archive, utility snapshots and private study absent. Run `ADDR_EXPECT_STANDARD=1 task verify:properties WEB_PORT=3008`. Never remove a working archive just to test the empty state.

## Compare sunlight on a roof

Ask for both studies to map the same roof facets. Neither study adds work to a mesh-only request. Use the same UUID for the [interactive example](site-explorer.md#compare-roof-sunlight).

```sh
curl -fsS "$property/model?rainMm=1&includeSun=true" > /tmp/addr-cambridge-roof.json
jq '.sunlight | if .unavailable != "" then .unavailable else {
  july_m2: ([.facets[].winter.areaM2[8:][]] | add),
  july_no_crowns_m2: ([.facets[].winter.withoutTreesM2[8:][]] | add)
} end' /tmp/addr-cambridge-roof.json
```

The generated Connect method is `GetPropertyModel` with `key`, `rainMm` and `includeSun`. The MCP equivalent is `get_property_model(key="32db808e-1bd3-454c-a020-8512ee05b6e5", rain_mm=1, include_sun=True)`. Omit `rainMm` when only sunlight is needed.

- Each `sunlight.facets` entry refers to the same triangles and uses the same order as `catchment.facets`. The UI numbers facets from one. Triangle IDs start at zero and index triples in `groups.roof`. `bearing` is downhill, clockwise from north, or null on a flat plane. Pitch is in degrees.
- `summer` means 15 January and `winter` means 15 July. `hours` gives the area-weighted mean direct sun between 8 am and 5 pm Melbourne time. `withoutTreesHours` repeats it without crown obstruction. The roof study uses 541 sun positions per day with half weight on each endpoint. `sampleMinutes` is 1. A separate ground study uses hourly samples.
- `areaM2[i]` is the **sloped** area receiving at least `i / 2` and less than `(i + 1) / 2` hours. The last band is exactly nine hours. Mean hours use the ungrouped measurements, so computing a mean from band edges would undercount them. `withoutTreesM2` uses the same samples without trees. Each array has 19 entries adding to `surfaceM2`. Sum from index 8 for at least four hours. A facet with a three-hour mean may have qualifying patches. Rain calculations use horizontal plan area instead.
- At 27 Cambridge Road the installed model gives 312.81 m² in July and 363.98 m² with crowns removed. This uses 7,803 sample positions on 11 planes, 24 candidate roof models and 66 opaque crowns in the surrounding grid. Read `warnings` for the 23 roofs using typical heights and six skipped crowns. A surface can block light even if it misses all ground cell centres. Light rays stop at 40 m horizontally. Terrain, the selected roof and other buildings still cast shade when trees are off.
- Check `sunlight.unavailable` before using the numbers. At 34 Kipling Avenue incomplete terrain leaves `facets` empty, while the shell and rain calculation remain available. An address without a usable closed shell returns a failed precondition. Keep unobserved heights, missing neighbours, cloud cover, roof fixtures and installation constraints in mind. This estimate cannot predict energy yield.

`task verify:properties` checks the live response against an independent projection of the same triangles in [the roof light check](../../scripts/ml/verify_roof_light.py). The two Cambridge Road cases use 25,263 and 42,554 independent sample points. The largest differences across 30 facets were 0.0097 h in mean exposure and 0.543 m² across all thresholds, rounded up. Repeating the check at hourly intervals overestimated July area with at least four hours of sun by about 12 m² at number 27 and 20 m² at number 237. Agreement measures numerical consistency. It cannot verify a roof or tree height in the field.

## Read heat and station wind

[Install and check the optional archives](heat-and-wind.md#install-and-verify). Use `GetSiteAssessment` and `QuerySites` for the historical heat layer and `GetStationWind` for station measurements. `ExploreHeat` models shade at a site. `ExploreWind` measures the open fraction of sampled sightlines by bearing.

```sh
base=http://127.0.0.1:3008
curl -fsS "$base/api/v1/properties/29790/assessment" | jq '{version:.heatIndex.version, heat:.site.heat}'
curl -fsS "$base/api/v1/sites?minHeatC=8&blockTreesBelow=15&canopyBelow=10&limit=10"
curl -fsS "$base/api/v1/properties/28756/station-wind?hour=15&minAirC=30"
curl -fsS "$base/api/v1/properties/29790/station-wind?rainDate=2022-10-26" | jq '.timeline[7:9]'
curl -fsS -H 'Content-Type: application/json' -H 'Connect-Protocol-Version: 1' \
  --data '{"key":"28756","hour":15,"minAirC":30}' "$base/property.v1.PropertyService/GetStationWind"
curl -fsS "$base/api/v1/properties/28756/scenarios/wind?bearing=45&trees=true&series=true"
```

### Heat searches

- `heatScope=all` includes gaps. `mapped` and `unmapped` test the selected registered pin. `multiple` and `partial` use the whole lot. Any heat filter returns `heatIndex` with the source hashes and `results[].heat` with the chosen `addressId`. `overview=map` also returns `heatBlocks` for display. Use the original service geometries for spatial work.
- `heatBlock` selects one 11-digit 2016 ABS mesh block at the chosen pin. `minHeatC` is an inclusive lower bound on historical surface temperature excess over non-urban native vegetation. `blockTreesBelow` and `canopyBelow` are exclusive percentages for the **block** and **lot** respectively. Missing readings fail a threshold. Keep `snapshot` and `heatVersion` from the first page when paging or exporting a heat selection.
- A street filter chooses the first linked address on that street. Otherwise the first pin represents the shared site. An exact assessment uses its requested pin. Check `site.heat.pinStatus` and `site.heat.coveragePercent` separately. At `vicmap-addr-51340551` there is no block at the pin, yet the two entries in `shares` cover 33.93% of the lot.
- A missing heat installation leaves ordinary assessments usable. Asking for the layer, a stale version or an unknown block returns 422. `heatScope=unmapped` combined with a reading threshold or block code returns 400.

### Station observations

- The [station contract](../../proto/property/v1/station_wind.proto) accepts `year` (2020–24), `season` (all, summer, autumn, winter, spring), `hour` (0–23 in Australia/Melbourne) and `minAirC` (−40 to 55). Omit `hour` for all hours. The browser starts at 15. Set `version` from a prior response to pin the archive. Missing coverage, an uninstalled layer or a stale version returns 422. A valid selection with no observations returns zero counts and omits `air`.
- For each station, `scheduled = missing + rejected + missingAir + belowMinimum + count`. The middle two air exclusions apply only with a temperature filter. `count` includes `calm` plus all eight sector counts. Divide a sector count by `count` when it is positive. The speed fields count hours in km/h bands (0, 10), [10, 20), [20, 30) and [30, ∞). Station `air` summarises checked readings among the included hours.
- Compare `pairs[].sameSector` against `bothDirectional`. The two stations must pass their own filters at the same instant. The [worked example](heat-and-wind.md#test-observed-wind-directions) pairs 1,717 observations at 3 pm. Distances use the address pin and Bureau GPS positions. `location` retains the separate CSV metadata.
- Pass a sector’s `bearing` to `ExploreWind` with `series=true`. At 28 Central Avenue, `series.points[1]` has `at=45`, `withTrees=35.81` and `withoutTrees=77.51`. These are modelled open paths. No station speed is transferred to the property.

### Match observations to a gauge interval

Send `rainDate=2022-10-26` to `GetStationWind` for the [October storm replay](heat-and-wind.md#replay-a-storm-hour). The date must be a real gauge day ending at 09:00 AEST. Use `rainPeriods` for complete weather windows. `first` and `last` delimit the five-year seasonal sample. `GetRainfall` with `includeMonth=true` also returns `weatherPeriods` for the intersection of both installed archives. The request is independent of the rain download and requires no gauge ID. Combining a day with a specific season, year, hour or minimum temperature returns 400. A date outside the available period returns 422.

- Match `GetRainfall` by `uuid`, `addressPfi`, `snapshot` and date. Pin each archive with its own `version`. `timeline[0]` gives the opening reading. Only steps 1–24 contribute to the summaries. The `gaugeTime` of each endpoint must match the corresponding rain interval's `end`, with `localTime` denoting the same instant on the Melbourne clock.
- For gauge hour 8 use `timeline[7]` and `timeline[8]`. Match `readings[].stationId` to `stations[].id`. Ferny Creek (`94872099999`) shows 130° then 320°. Use `fromDegrees` only for `directional` winds. `calm` has zero speed. `missing` and `rejected` have no speed or direction. A checked `airC` can survive rejection of the wind pair.
- Use `location.bureauId`, `location.inferred`, `location.note` and `location.url` to check station identity for the requested date. The [2011 historical match](heat-and-wind.md#earlier-and-later-recordings) differs from the current site. Select by station ID within each response. Order may change with distance.
- These are station readings at the endpoints. They do not give the hourly maximum wind, an hourly average or the conditions at a house.

The equivalent read-only MCP calls use snake case. The UI’s **Use this data via API or MCP** selector includes **Station wind observations** with the active filters and source version.

```json
[
  {"name":"get_site_assessment","arguments":{"key":"29790"}},
  {"name":"query_sites","arguments":{"min_heat_c":8,"block_trees_below":15,"canopy_below":10,"limit":10}},
  {"name":"get_station_wind","arguments":{"key":"29790","rain_date":"2022-10-26"}},
  {"name":"get_station_wind","arguments":{"key":"28756","hour":15,"min_air_c":30}},
  {"name":"explore_property_scenario","arguments":{"key":"28756","scenario":"wind","bearing":45,"trees":true,"series":true}}
]
```

## Replay recorded rain

The [optional gauge archive](site-design.md#install-and-verify-the-gauges) is served by the same Connect-Go property service. The request messages and OpenAPI annotations live in [rainfall.proto](../../proto/property/v1/rainfall.proto) and [property.proto](../../proto/property/v1/property.proto). The generated catalogue includes `rainfall`. The property response advertises `links.rainfall` for matching district sites. Availability depends on the installed files.

After the [first read](#first-read), try the same observed event over the whole lot and the selected roof. This example uses `jq`. The address is an input to the local service only.

```sh
site="$base/properties/vicmap-addr-50999467"
event=$(curl -fsSG "$site/rainfall" --data-urlencode 'date=2022-10-26' \
  --data-urlencode 'gauge=229249A' --data-urlencode 'includeMonth=true' --data-urlencode 'includePeaks=true')
printf '%s' "$event" | jq '{start,end,version,roofUuid,gauges,peaks,reading:.hours[7]}'
ref=$(printf '%s' "$event" | jq -er '.hours[7].rainRecord')
roof=$(printf '%s' "$event" | jq -er '.roofUuid')
curl -fsSG "$site/design" --data-urlencode "rainRecord=$ref" \
  --data-urlencode 'lossMm=10' | jq '.rain | {rainMm,grossL,existing,recorded}'
curl -fsSG "$base/properties/$roof/model" --data-urlencode "rainRecord=$ref" \
  | jq '{uuid,source,sharedRoof,catchment}'
```

- `date` is the **ending** day at 09:00 AEST. Defaults are 26 October 2022 and the nearest installed station. `periods` lists the available ranges. `gauges` contains the daily values sorted by distance to the selected address pin. `includeMonth=true` adds the selected station’s daily checks to `month`. `version` pins the gauge archive separately from the site `snapshot`.
- `includePeaks=true` adds `peaks.coverage` (archive days, checked rain days and days with level samples by year), `peaks.days`, `peaks.hours` and `peaks.levels`. Each list ranks up to five different gauge days in the installed periods. Times mark the end of each rain interval or the exact level sample. Reopen `date` with the same `gauge` and `version`, then read `hours[hour - 1]`. Creek highs can come from days with unusable rain. Check for a `rainRecord` before modelling.
- `gauges[].cumulativeMm` aligns with `hours` for all 24 intervals at checked stations. A held or missing day has an empty array. A true zero is numeric. To switch gauges, request the same `date` and `version` with the other `gauge` and select the same hour.
- `hours[7]` is the eighth interval. Its end is 25 October at 17:00 AEST. `rainMm` is 41.8 mm during the hour and `throughMm` is 45.4 mm since 09:00. `highM` is the highest accepted creek sample in the hour relative to this gauge. `highAt` is the observation time. Gaps are left empty.
- Pass `rainRecord` unchanged. Only `checked` days issue these references, including checked zeros. A missing reference cannot be treated as a zero. Passing both `rainRecord` and `rainMm`, even zero, is invalid. Missing archives, changed versions, dates outside coverage and withheld records give HTTP 422. With no observation, manual rainfall remains available.
- `GetSiteDesign` returns `rain.recorded.steps` through the chosen hour. Every row is a cumulative balance. Use the final row for the selected amount. Summing the rows would count earlier rain more than once. `existingRunoffL` and `proposedRunoffL` require supported building data. `overflowL` describes only the new roof after tank capture. The optional terrain grid describes one event at the selected total.
- `rain.recorded.comparisons` repeats the final site balance for each checked gauge at the same hour. Each row has a station ID, name, distance and `balance`. The 25 October example at 17:00 returns 45.4, 75 and 22.4 mm. Read each row as an alternative input with the original sketch, retention and storage settings. The range describes those stations only. No other gauge is substituted automatically.
- For `GetPropertyModel`, pass `roofUuid` as the key to reproduce Site Design’s roof. At 27 Cambridge Road that selects the verified saved correction, 11 faces and 14,598 L before losses. Requesting the district UUID directly keeps the district aerial outline. `catchment.recorded` carries the source. Its `steps` and `comparisons` are empty because the model has no site storage calculation. `catchment.facets` includes triangle indices and gross litres per face. The roof calculation and site calculation have different coverage and should never be added together.

The same sequence works in MCP. First call `get_rainfall` with the following arguments.

```json
{
  "name": "get_rainfall",
  "arguments": {
    "key": "vicmap-addr-50999467",
    "date": "2022-10-26",
    "gauge": "229249A",
    "include_month": true,
    "include_peaks": true
  }
}
```

Pass the returned `hours[7].rainRecord` as `rain_record` to `get_site_design` with the original key or to `get_property_model` with the returned `roofUuid`. **Use this data via API or MCP** on [Recorded rain](http://127.0.0.1:3008/explore?view=design&address=29790&tool=storms&rainDate=2022-10-26&gauge=229249A&through=8) supplies complete calls, including the sketch where applicable. Keep the returned credits and licences when exporting. The [method and sources](site-design.md#check-a-reading-before-applying-it) describe the quality checks.

### Read creek flow

[Install the optional discharge archive](site-design.md#install-and-check-creek-flow). The same `GetRainfall` request returns `flow` for the selected station and `hours[].flow` for the 24 intervals. MCP uses `get_rainfall` with the same key, date and gauge. The example below reopens a complete winter day.

```sh
curl -fsSG "$base/properties/28374/rainfall" --data-urlencode 'date=2022-08-23' \
  --data-urlencode 'gauge=229249A' --data-urlencode 'includePeaks=true' |
  jq '{flow, hour: .hours[14] | {end, rainMm, highM, flow}}'
```

- The 15th hour runs from `2022-08-22T23:00:00+10:00` to midnight. The WaterML hourly discharge stamp marks the start. `flow.meanM3s` on that hour is 6.827 m³/s. The same field on the daily `flow` object is 2.26 m³/s. Neither reading measures runoff on the lot.
- Use a numeric mean only when `status` is `checked`. `missing`, `quality`, `incomplete` and `mismatch` have no usable numeric mean. Only a complete set of 24 verified hours can support a daily mean. On 26 October 2022, 20 flow hours passed. `hours[7].flow.quality` is 110 and that hour has no usable mean. The checked `rainRecord` stays available.
- `flow.version` identifies discharge independently. Compare it when reusing results. `version` pins rain and level only. `flow.sources` gives the three discharge XML links and checksums for the selected year. If the archive or matching station is unavailable, the optional flow messages are absent or null. These cases cannot be treated as zero.
- With `includePeaks=true` (`include_peaks` in MCP), `flow.checkedDays` counts complete days and `flow.highs` ranks up to five different days by their highest hourly mean. `at` gives the end of the hour. The row's `status` describes rainfall eligibility so that a user can tell whether that hour also supports a site test.

## Compare a proposal

[Site design](site-design.md) uses `GetSiteDesign`. Its [Protobuf messages](../../proto/property/v1/design.proto) define the inputs and limits. Omit both `polygon` and the surface settings for the existing site. For a 24 m² example at 34 Kipling Avenue, pass an array of 3–64 WGS84 longitude and latitude pairs as a JSON string in HTTP or Connect. The outline must be simple and stay within the lot. No geometry is saved.

```sh
base=http://127.0.0.1:18091/api/v1
curl -fsSG "$base/properties/vicmap-addr-50998367/design" \
  --data-urlencode 'polygon=[[145.32306355970695,-37.787804906274246],[145.32309104159316,-37.78775557773024],[145.32304943327827,-37.787741097275905],[145.32302195139206,-37.78779042581992]]' \
  --data 'rainMm=30&lossMm=10&storageL=500&heightM=3&season=winter&hour=15'
```

The equivalent MCP tool accepts the coordinates directly. Omitted rain, loss, height, season and hour use the same defaults as the request above.

```json
{
  "name": "get_site_design",
  "arguments": {
    "key": "vicmap-addr-50998367",
    "polygon": [[145.32306355970695,-37.787804906274246],[145.32309104159316,-37.78775557773024],[145.32304943327827,-37.787741097275905],[145.32302195139206,-37.78779042581992]],
    "storage_l": 500
  }
}
```

On the installed release, `rain.changeL` is about −260 L. `sun.shadowM2` describes open ground in the proposal's shadow alone.

Add `outletPercent=50` (`outlet_percent` in MCP) to discharge the remaining 220 L from halfway around the drawn roof edge. The accepted range is 0–100, measured by distance in the submitted vertex order. Both ends refer to the first corner. Omit the field to distribute rain under new cover. An outlet requires a valid proposal. The response includes `rain.outlet.lon`, `lat`, `releasedL` and `routed` when building coverage is known. The released litres already count towards proposed runoff. Without terrain, `routed` is false and the boundary flow is unknown.

For repeat reads, supply the returned `snapshot`. A changed release returns 422. A self-intersection or off-site footprint returns 400. Set `detail=true` for the assessment, available terrain and clipped paths. `utilities.available=false` means the records are unavailable, even if `contacts` is empty. See the [local-only switches and caveats](site-design.md#run-and-check-locally) before enabling either optional dataset.

### Compare surface storage

Supply `surfacePolygon`, `surfaceType` (`paving` or `garden`) and `surfaceRetentionMm` (0–1,000 mm) together. The depth is the total storage available for direct rain on one patch of exposed land. The same depth gives identical results for either label. The roof is optional. Both outlines use the same simple WGS84 ring format as the [roof example](#compare-a-proposal).

At 34 Kipling Avenue this patch is 3 m along the first edge of the example roof. Run the request once without a roof and once with the roof.

```sh
base=http://127.0.0.1:18091/api/v1
garden='[[145.32307730065006,-37.78778024200224],[145.32310478253626,-37.78773091345823],[145.32306317422137,-37.7877164330039],[145.32303569233517,-37.78776576154792]]'
roof='[[145.32306355970695,-37.787804906274246],[145.32309104159316,-37.78775557773024],[145.32304943327827,-37.787741097275905],[145.32302195139206,-37.78779042581992]]'
compare_garden() {
  curl -fsSG "$base/properties/vicmap-addr-50998367/design" \
    --data-urlencode "surfacePolygon=$garden" \
    --data 'surfaceType=garden&surfaceRetentionMm=40&rainMm=30&lossMm=10&storageL=0&detail=true' "$@" |
    jq '.rain | {changeL, surface, proposed}'
}
compare_garden
compare_garden --data-urlencode "polygon=$roof"
```

Connect uses the same camelCase keys and JSON strings for the outlines. MCP `get_site_design` takes `surface_polygon` and optional `polygon` as arrays of numeric pairs, with `surface_type="garden"` and `surface_retention_mm=40`. Set `rain_mm=30`, `loss_mm=10`, `storage_l=0` and `detail=true` for this example.

- **Surface only.** All 24 m² are open. Of 960 L capacity, 720 L fill from the event. The same ground previously retained 240 L. Both `rain.surface.changeL` and `rain.changeL` are about −480 L.
- **Half under the roof.** The 12 m² exposed portion holds 360 L. The surface alone saves 240 L compared with the same roof and tank. The total `rain.changeL` is about zero because adding that roof increases runoff by 240 L. Preserve fractional litres in calculations.
- **Read the balance.** `rain.surface.retainedL` is part of `rain.proposed.groundLossL`. `excessL` is the direct rain left for terrain routing. The patch accepts no runoff from neighbours, downpipes or other cells. Use `appliedM2` and `excludedM2` to reconcile `drawnM2`. A fully covered patch has zero exposed area. Unsupported building coverage returns null measures. Detailed responses include `rain.surface.applied` as a WGS84 Polygon or MultiPolygon only for nonempty exposed geometry.

### Inspect utility layers

Use `GetSiteDesign` or `get_site_design` with `key=vicmap-addr-424921909` for [1 Starboard Close](site-design.md#inspect-service-records-and-community-mapping). Add `detail=true` for clipped WGS84 paths. Compact responses keep selected attributes and source IDs and return empty path arrays.

```sh
curl -fsS "$base/properties/vicmap-addr-424921909/design?detail=true" |
  jq '.utilities | {available, partial, sources, observations: [.observations[] | {layer, sourceId, distanceM}]}'
```

- Join `utilities.records` and `utilities.observations` to `utilities.sources` by `layer`. Only provider records can contribute to `proposal.contacts`. Keep the two collections separate. Community mapping is incomplete and carries its own credit and reuse terms.
- Each source reports its original CRS, search radius, download date, any known map date, credit, reuse terms, limitations and expected SHA-256. Compare these checksums separately from `snapshot`, which pins the district assessment. A changed or missing community file reports `available=false` on its layer. If the local reader is disabled or the core package fails verification, all three collections are empty.
- Each attribute preserves the raw `field` and `value` with a display `label`. Treat sizes, quality and status as provider codes. Omitted fields, zero matches and unavailable layers cannot establish clearance. Coordinates have no vertical component. Respect the [local-only settings](site-design.md#run-and-check-locally) and provider restrictions.

### Read public Vicmap Hydro

Use the same `QuerySites` and `GetSiteDesign` Connect methods for the [public water layers](vicmap-hydro.md). The five public source files work independently of any local Melbourne Water or utility snapshot. `waterContext=hydro` requests only the public water inventory in the `water` field. Other fields of the design still reflect the installed release.

```sh
matches=$(curl -fsS "$base/sites?hydroLayer=waterbodies&maxHydroDistanceM=0&overview=ids&limit=1")
echo "$matches" | jq '.totals.sites, .hydroMatches["51696510"]'
version=$(echo "$matches" | jq -er '.hydroIndex.version')
curl -fsS "$base/properties/vicmap-addr-51696510/design?waterContext=hydro&hydroVersion=$version" |
  jq '.water | {addressId, hydroArea, hydroOutline, records: [.nearby[] | select(.layer == "waterbodies")]}'
```

MCP `query_sites` pages through matching addresses. Read `hydroIndex.version` from the first page and supply it as `hydro_version` on subsequent pages and in `get_site_design`. A first request for the district and a separate direct lookup look like this.

```json
{
  "name": "query_sites",
  "arguments": {"hydro_layer": "waterbodies", "max_hydro_distance_m": 0, "limit": 6}
}
```

```json
{
  "name": "get_site_design",
  "arguments": {"key": "vicmap-addr-51696510", "water_context": "hydro"}
}
```

- The boundary distance is in metres, from 0 to 150 inclusive. Supply `hydroLayer` when filtering by distance or pinning the catalogue. `hydroLayer=hydrants` and `maxHydroDistanceM=30` returns 4,814 sites. Other [query values and search counts](vicmap-hydro.md#search-across-the-district) include streams, drains, dams and tanks. `waterLayer` is reserved for the separate local Melbourne Water search. Supply both to intersect the results.
- Look up `hydroMatches` by the representative address PFI. `count` includes all matching features. `sourceId`, `distanceM` and `vicmap` describe the nearest one. For ties at zero distance, use `sourceId` to locate the record in `water.nearby`. `vicmap` includes the source PFI, UFI, type code, quality ID and creation date. A zero quality ID is a supplied code.
- A design returns every group within 150 m. Apply the district layer and distance to `water.nearby` when reproducing a selection. WGS84 `paths` are clipped for display. Polygon `sitePart` values describe the individual intersections. `water.hydroArea` gives the combined area in m², percentage of the complete lot and number of contributing records. `water.hydroOutline` is present only for a positive area. At 121–123 Taylor Road, the two records cover 6,338.74 m² or 40.15% of the lot. An edge touch has zero distance and zero area.
- For a positive `distanceM`, `water.nearby[].distanceLine` is a two-point WGS84 GeoJSON LineString, ordered from the lot boundary to the full feature. At [27 Cambridge Road](vicmap-hydro.md#try-two-properties), hydrant 77486038 is 34.78 m away. The gap uses local GRS80 scales at the midpoint of the segment. A zero distance omits the segment. Use `paths` to draw the asset itself.
- Invalid layer, distance or version syntax returns 400. A changed version or unavailable extract returns 422. Repeat the search against the new release before continuing. A zero-match search is a successful response. The catalogue records the download date, links, checksums, attribution and limits. The water inventory cannot establish the presence of flooding, pipe depths or a connection.

### Read a drainage map

Use `waterContext=summary` for area and distance measurements. Use `map` for their clipped WGS84 geometry. Both work independently of `detail` and `includeCells`. Omit this option to skip the extra spatial joins. These are options on the existing `GetSiteDesign` RPC.

```sh
curl -fsS "$base/properties/vicmap-addr-425155761/design?waterContext=summary" |
  jq '.water | {available, partial, addressId, catchments, nearby}'
```

```json
{
  "name": "get_site_design",
  "arguments": {"key": "vicmap-addr-425155761", "water_context": "map"}
}
```

- Check `water.available` before reading shares. `partial` reports when the window extends beyond the local extract. Check each `water.sources[].available` as well. Join assets by `layer` and `sourceId`. Source dates, checksums, links, restrictions and attribution travel with the result.
- `utilities.catchment` describes the requested pin. In `water.catchments`, `atPin` identifies the same record while `areaM2` and `percent` cover the entire site. At [6–10 Kipling Avenue](site-design.md#compare-catchments-across-a-site), Brushy Creek (Upper) contains the pin and covers 30.38% of the site. The largest share is 32.61% in Mooroolbark Drain.
- `nearby[].distanceM` uses the shortest horizontal distance to the whole registered site, including holes and separate pieces. The [same distance method](vicmap-hydro.md#measure-and-export) applies to both water maps. A distance of zero includes touches. In `map` mode `distanceLine` gives the two endpoints for positive gaps. It is absent in `summary`. Each catchment geometry is clipped to the site, and asset paths to the rectangular 150 m search window. Draw disconnected paths separately.
- The [GeoJSON download](site-design.md#export-drainage-to-gis) uses this same response. In nearby mode join disconnected lines from a single feature as `MultiLineString` parts. Never join the endpoints with a new segment.
- Mapped proximity cannot prove a physical connection or establish flow, capacity or flood risk. The local layers are independent of the simulated rain balance, planning controls and study outlines.

### Search by drainage

With the [local files](site-design.md#run-and-check-locally) enabled, use `QuerySites` or MCP `query_sites`. The [district map](site-explorer.md#find-sites-by-drainage) exposes `drainageIndex` with `overview=map`. Filtered responses also include this index. Source IDs, dates and checksums identify the maps used for the measurements.

```sh
curl -fsS "$base/sites?catchmentSplit=multiple&limit=1" | jq '.drainageIndex'
curl -fsSG "$base/sites" --data-urlencode 'streetName=KIPLING AVENUE' \
  -d catchmentCode=5560 -d waterLayer=mw_retarding_basins -d maxWaterDistanceM=30 |
  jq '{totals: .totals.sites, streetMatches, drainageMatches}'
```

```json
{
  "name": "query_sites",
  "arguments": {
    "street_name": "KIPLING AVENUE",
    "catchment_code": "5560",
    "water_layer": "mw_retarding_basins",
    "max_water_distance_m": 30
  }
}
```

- Site `423893630` has four shares. `streetMatches` identifies address `425155761` on Kipling Avenue. Read `drainageMatches["423893630"].nearby` for one retarding basin within 30 m. Match its layer and source ID `113` to [the address map](#read-a-drainage-map). Keep distinct IDs for the address, site and asset.
- `catchmentCode` selects any positive overlap. Use the four-digit string, including leading zeroes. Of 23 mapped codes, 15 overlap registered sites. A valid code outside the sites, such as `0409`, returns no results. An unknown code returns 422.
- `catchmentSplit=multiple` requires at least two positive shares. `aboveOne` requires at least two shares strictly above 1%. These tests are independent of the chosen code. The shares always describe the whole site, even inside a drawing.
- `waterLayer` can select `mw_waterways`, `mw_retarding_basins`, `mw_wetlands_lakes`, `mw_waterway_structures` or `any`. The last requires all four files. `maxWaterDistanceM` is inclusive, defaults to 150 m and requires a layer. Zero includes touching or overlapping. Without `waterLayer` there is no proximity test and no `nearby` result.
- Pin `drainageIndex.version` as `drainageVersion` along with `snapshot` on subsequent pages. Use `drainage_version` in MCP. A missing required source or stale version returns 422. Match keys cover the page, or all matches with `overview=ids`, `control` or `map`. The map and single-address analysis both use the [same source geometries](site-design.md#drainage-coverage-and-accuracy).

### Search by provider line

Use `QuerySites` with `utilityLayer`, or call MCP `query_sites` with `utility_layer`. This requires the [local utility snapshot](site-design.md#run-and-check-locally). An unfiltered `overview=map` response exposes `utilityIndex.options` only when the file is enabled, verified and matched to the register. Each option gives the source, credit, reuse terms, limitations and counts before filters. Regular queries omit this block unless a layer is selected.

```sh
curl -fsSG "$base/sites" --data-urlencode "streetName=Kipling Avenue" \
  --data 'utilityLayer=mw_drains_survey_2021&utilityInset=retained&limit=1' |
  jq '{sites:.totals.sites, digest:.utilityIndex.sha256, matches:.utilityMatches}'

curl -fsS "$base/properties/vicmap-addr-50998367/design" |
  jq '.utilities.records[] | select(.layer=="mw_drains_survey_2021" and .sourceId=="5253660") | {insideM,inset}'
```

```json
{"name":"query_sites","arguments":{"street_name":"Kipling Avenue","utility_layer":"mw_drains_survey_2021","utility_inset":"retained","limit":1}}
```

1. The query above returns four sites. The first record is at 34 Kipling Avenue. Look up `utilityMatches` by the string form of `addresses[0].id` on each row. `lines` counts distinct provider records with positive interior length. Find `firstSourceId` on the same layer in `get_site_design` using the row’s address UUID. The first ID favours a retained crossing, then source ID order. Matches cover one page unless you request the HTTP or Connect `ids`, `control` or `map` overview.
2. Omit `utilityInset` for any crossing. `retained` means at least one line has at least `minLineM` (1 m) inside a `2 m` inset. `below` means the inset exists and every line falls short. `unavailable` means no inset fits. A null `insetLines` differs from zero. Use `utility_inset` in MCP.
3. Pin `utilityIndex.sha256` as `utilityDigest` or `utility_digest` on subsequent requests and retain the same filters. Unknown layers, an inset or digest without a layer, or an incompatible cursor return HTTP 400. A missing snapshot or changed digest returns 422. An installed layer with no crossings returns 200 and zero sites.
4. District search returns site counts and source IDs. Inspect geometry separately with `detail=true` on a single design. Nothing in this search establishes clearance, rights, asset depth or connection. Keep provider material local and read the layer terms before reuse.

The local 13 December 2026 release covers 9,917 sites. A source line can cross several sites. One site may appear on multiple rows in this table.

| Provider line key | Sites | Retained | No inset |
| --- | ---: | ---: | ---: |
| `vic_easements_approved` | 5,530 | 4,498 | 1 |
| `vic_easements_proposed` | 36 | 20 | 0 |
| `mw_drains_survey_2021` | 113 | 41 | 0 |
| `vic_watercourses` | 21 | 19 | 0 |
| `yvw_sewer_pipes` | 3,672 | 1,319 | 0 |
| `yvw_sewer_branches` | 6,968 | 671 | 6 |
| `yvw_water_pipes` | 57 | 35 | 0 |
| `yvw_water_service_lines` | 930 | 10 | 0 |
| `yvw_recycled_pipes` | 1 | 1 | 0 |
| `yvw_recycled_service_lines` | 0 | 0 | 0 |
| `ga_power_lines` | 3 | 2 | 0 |

Run `task map:check-utility-lines` with the [development dependencies](../../scripts/ml/requirements-dev.txt) installed. The check rebuilds intersections independently from the original GeoJSON and site geometries in MGA2020 zone 55 (EPSG:7855). It compares the source IDs, lengths inside the inset against the threshold, first record and site counts for 26,434 line and site pairs. Seven pairs have no usable inset. This verifies the map calculation against the supplied records. Survey accuracy remains unknown.

### Search by sewer check

The optional local [Yarra Valley Water snapshot](https://www.yvw.com.au/help-advice/develop-build/access-asset-gis-information) supports `QuerySites`, `GetSiteDesign` and the read-only MCP tools `query_sites` and `get_site_design`. Start the [local reader](site-design.md#run-and-check-locally) with `ADDR_LOCAL_UTILITIES=1`. A district map returns `sewerReviewAvailable`. Without the opt-in or a matching file, a sewer query returns HTTP 422. An ordinary query does not include the matches.

```sh
curl -fsSG "$base/sites" --data-urlencode "streetName=Cambridge Road" \
  --data 'sewerReview=inside&limit=3' |
  jq '{sites:.totals.sites, archive:.sewerArchive, matches:.sewerMatches}'

curl -fsS "$base/properties/vicmap-addr-50998938/design" |
  jq '.utilities | {levelMethod, branch:(.records[] | select(.sourceId=="SEWERBRANCHES.125857160") | {relation,levelCheck})}'
```

1. Use `sewerReview=flagged` for any flag, `inside` for at least one inside, or `outside` for flags only on the boundary or nearby. `incomplete` selects unfinished comparisons separately. Use `sewer_review` in MCP. You can combine this with a street, planning code or map selection.
2. Read `sewerMatches` with the representative ID at `results[i].addresses[0].id`. Each entry counts the matching records inside, on the boundary and nearby, prioritising the interior in `firstLayer` and `firstSourceId`. Incomplete searches return counts for incomplete checks only. The map, ID and control overviews include all selected sites. Other responses cover the current page. Use `sewerArchive.version` as `sewerVersion` (MCP `sewer_version`) with the same filters, district snapshot and cursor.
3. Call `get_site_design` with that address UUID. Match both layer and source ID. At 131 Cambridge Road, `levelCheck` reports `agrees`, `outside_limit` and `review=true`. The source arithmetic can agree even where the ground differs. `review=false` can also mean missing evidence. Always read both statuses.

Only the three sewer layers receive a `levelCheck`. The reader checks the full source record before clipping a path to the map window. Branches use a 2 m search radius. Access points and pipes use 30 m. `utilities.levelMethod` records the assumptions, tolerances and terrain version used.

| Record | Source comparison | Ground comparison |
| --- | --- | --- |
| Access point | One recorded cover level | Compare at the point |
| Branch | Compare invert plus depth to the recorded surface with a tolerance of 0.02 in source units | Check both possible ends. `mixed` means only one is within 5 m |
| Pipe | Require one unique access point within 0.01 m of each end and distinct points at the two ends. Compare invert plus estimated depth to each cover, testing both orders with the same rounding tolerance | Check both covers. A difference over 5 m at either end flags the pipe |

These are screening choices. The coordinate tolerance matches rounded GIS endpoints and says nothing about installed position. GDA2020 describes the source map. Metres AHD is an unconfirmed assumption for comparison with [historical Vicmap ground](https://discover.data.vic.gov.au/dataset/vicmap-elevation-1-5-contours-relief). Nonpositive entries or arithmetic disagreements trigger review before terrain sampling. Clipped, missing, unmatched or ambiguous records and unavailable ground remain incomplete. No raw invert, cover or depth values are exposed. The checks cannot establish connectivity, flow direction, clearance or a physical fault.

Run `task map:check-service-levels` to compare the reader with separate decimal arithmetic, a spatial point index and independent interpolation on the original tiles. On 13 December, 2,667 records had a nonpositive entry, 61 had conflicting fields, 112 exceeded the terrain limit and four branches had mixed results. These 2,844 flags, 984 incomplete checks and 26,234 comparisons within limits account for all 30,062 records. `ADDR_LOCAL_UTILITIES=1 node scripts/test-design.mjs --district` checks the site joins and first-record order. Nearby records can repeat across lots. Keep outputs local and observe the provider's reuse terms.

### Check site constraints

Use [the optional planning index](site-explorer.md#optional-planning-index) for mapped codes, cadastral records and street edges. These requests use the same Connect service as the app.

```sh
base=http://127.0.0.1:18091/api/v1
curl -fsS "$base/properties/29790/design?setbackM=2&streetSetbackM=6&detail=true"
curl -fsS "$base/properties/28374/design?setbackM=2&streetSetbackM=6&avoidCodes=SBO"
curl -fsS "$base/sites?planningCode=SBO&minControlPercent=1&geometry=all&limit=2"
```

The equivalent MCP arguments for the second request are below.

```json
{
  "name": "get_site_design",
  "arguments": {
    "key": "28374",
    "setback_m": 2,
    "street_setback_m": 6,
    "avoid_codes": "SBO"
  }
}
```

`planning.available` distinguishes missing evidence from a checked empty intersection. Each mapped code appears once in `planning.controls`. Pieces spanning councils, gazette dates or names retain their individual source records in `parts`. `detail=true` includes their clipped geometry, linked parcel shapes, available boundary lines, identified street edges and remaining sketch geometry. A null `remaining` can also mean an empty area. Check `remainingM2`. Original fieldnote coordinates carry the GDA94 suffix. Keep them separate from WGS84 geometry.

Each `planning.streetEdges` entry carries a `method`, the road name, a Vicmap Transport `roadId` and the source `reservePfis`. The `profile` method uses a matched frontage. The `roadReserve` method also returns `boundaryPfis` for the corroborating parcel alignment. Both use the original site path for setbacks. Add `detail=true` to inspect its geometry. The [5 Milton Court example](site-design.md#check-planning-and-boundaries) has 12 vertices. Neither method establishes access or a kerb location.

`repairedSourceIds` identifies original features repaired before clipping on each control and its parts. Large features can require repairs outside the selected site. A linked parcel with `sourceRepaired` underwent the same check before comparison with the registered outline. Read `cadastreStatus` before using any lines. A withheld parcel still has identifiers and measurements.

Setbacks default to zero and accept 0–100 m. The larger distance applies on identified street edges. `avoidCodes` accepts distinct comma-separated codes mapped on that property. The response divides the whole site into `envelope.setbackAreaM2`, `avoidedAreaM2` and `remainingM2`. At 34 Kipling the example leaves 233.6 m². With `polygon` also read `proposalOutsideM2`, `nearestEdgeM`, `nearestStreetM` and each control’s `proposalM2`. Missing distances stay null. The all-edge calculation works without planning data. An unavailable street edge, unavailable code or changed `planningVersion` returns 422. These are sketch assumptions only. See the [worked examples and limits](site-design.md#check-planning-and-boundaries).

### Compare added and existing shade

At 27 Cambridge Road, this 3 m proposal casts about 65 m² of shadow at 4 pm on 15 July. The model estimates 36 m² of new shade and 29 m² already in shade.

```sh
curl -fsSG "$base/properties/29790/design" \
  --data-urlencode 'polygon=[[145.31245616149,-37.79042778015],[145.31251419735,-37.79045608366],[145.31253807118,-37.79042550404],[145.31248003532,-37.79039720053]]' \
  --data-urlencode 'hour=16' --data-urlencode 'season=winter'
```

`sun.impact.addedM2` plus `sun.impact.overlapM2` equals `sun.shadowM2`. The `treeM2` part of the overlap counts ground shaded by crowns alone. If `impact` is absent, keep the difference unknown. Check `shade.unavailable` when the proposal has a shadow but surrounding evidence is incomplete. Verified district aliases share the matched local model in `shade.uuid`. The top-level UUID still identifies the requested address.

Review source counts and limitations in `shade.evidence`. Set `detail=true` for all 16 hourly masks in `shade.samples` when supported. Each `cells` string is aligned to `terrain` in row-major order. `S` means direct sunlight, `T` means shade from tree crowns alone, `B` means the roof or terrain blocks the sun and `-` indicates an unassessed cell. Partial cells use only their open area. The masks describe the site before the proposal. Compact responses omit the masks. The district snapshot identifies the site register. Roof or crown corrections can change the shade result independently of that snapshot.

### Rebuild a design map

Request `includeCells=true` on the same design URL, `includeCells: true` on `GetSiteDesign` or `include_cells: true` in `get_site_design`. It is off by default, independent of `detail`. Keep the request, `uuid`, `sitePfi`, `snapshot`, `cells.elevation` and `cells.credit` together. A 422 on a pinned request means the current release cannot replay those inputs.

```sh
curl -fsSG "$base/properties/29790/design" \
  --data-urlencode 'polygon=[[145.31245616149,-37.79042778015],[145.31251419735,-37.79045608366],[145.31253807118,-37.79042550404],[145.31248003532,-37.79039720053]]' \
  --data 'season=winter&hour=16&includeCells=true' > cambridge.json

jq '.cells | {valid: ([.areaM2[] | select(. > 0)] | length),
  runoffL: ((.proposed.leavingL | add) + (.proposed.remainingL | add)),
  shadowM2: (.shadow.shadedM2 | add)}' cambridge.json
```

On the checked release this gives 1,443 cells, 29,549.61 L of runoff and 65.04 m² of proposal shadow. Round only the final displayed values. Small transfers can vanish if rounded per cell.

**Locate the cells.** Each array contains `rows × cols` entries. Start at the north-west grid corner. For zero-based index `i` use these WGS84 centre coordinates.

```js
const row = Math.floor(i / cells.cols), col = i % cells.cols
const lon = cells.origin.lon + (cells.west + (col + 0.5) * cells.step) / cells.metresLon
const lat = cells.origin.lat + (cells.north - (row + 0.5) * cells.step) / cells.metresLat
```

Keep `areaM2[i] > 0`. This weight is the area inside the site, including partial cells whose centres lie outside. Do not filter those points again by the lot polygon. `step` is in metres. `west` and `north` are metre offsets from `origin`.

**Read the model.** A missing `cells` means no supported map or no request. A missing `proposed` or `shadow` means there is no map for that part of the comparison. Preserve zeros, including a dry event.

- `existing` and `proposed` contain `east` and `north`, the signed sums of outgoing litres times the step to each neighbour in grid columns and northward rows. Use `atan2(east, north)` for bearing clockwise from north in radians. Skip zero vectors. Only `leavingL` and `remainingL` are additive volumes. Their sums give `edgeL` and `remainingL` respectively. These arrows give no speed or timing.
- `shadow.shadedM2` is the open portion of each cell shaded by the sketch. Sum it once. `shadow.classes` has one character per cell. `N` means newly shaded, `T` previously shaded by trees alone, `B` already shaded by terrain or a roof, `?` proposal shadow with unknown baseline and `-` no proposal shade. `T` is a subset of the overlap. A `-` says nothing about sunlight outside the proposal's shadow.
- [Export cells](site-design.md#export-the-maps) in the app writes the same results as GeoJSON centre points. Its `inputs` are the typed request fields. Add the address key and `includeCells` to request the grid again.

## Select sites

With `overview=map`, each outline has an `addressPin` using the same 10⁻⁷ degree units as its rings. Divide both integers by 10,000,000 to recover longitude and latitude. This is the representative registered address. Use the selected `addresses` entry for a linked address. A bounding box centre can fall outside a curved site or between disconnected pieces. For the optional [sewer review](#search-by-sewer-check), colour the whole lot and keep the address point separate from any utility geometry.

[Site explorer](site-explorer.md) uses `QuerySites` and `GetSiteAssessment`. Both are defined in the [property service](../../proto/property/v1/property.proto) and use the [site messages](../../proto/property/v1/sites.proto). The 1.8.0 catalogue at `/api/v1` describes 28 operations. The standalone server exposes 25 read-only MCP tools. The three scenario methods share one tool and the OpenAPI document has a resource.

```sh
curl -fsS "$base/properties/vicmap-addr-50998375/assessment"
curl -fsS "$base/sites?flood=planning&minGrade=10&canopyBelow=10&strip=estimated&limit=5"
curl -fsS "$base/sites?ground=lotOnly&geometry=lot&limit=5"
curl -fsSG "$base/sites" --data-urlencode "streetName=Cambridge Road" \
  --data "minGrade=10&canopyBelow=15&overview=ids&limit=20"
curl -fsS "$base/sites?minStripWidth=26.5&limit=5"
curl -fsSG "$base/sites" --data-urlencode 'bbox=145.31,-37.79,145.32,-37.78' --data 'limit=5'
curl -fsSG "$base/sites" --data-urlencode 'polygon=[[145.31,-37.79],[145.32,-37.79],[145.32,-37.78]]' --data 'geometry=all' --data 'limit=5'
```

Use the same filters with MCP. Provide `polygon` as a list of coordinate pairs, or `bbox` as a comma-separated string.

```json
{
  "name": "query_sites",
  "arguments": {
    "flood": "planning",
    "min_grade": 10,
    "canopy_below": 10,
    "strip": "estimated",
    "limit": 5
  }
}
```

- One row represents an exact site outline. Use `addresses[0].uuid` as the representative. A local search alias is included only after matching identifiers, address, pin and exact outline. A local record without one matching district outline returns 422 for assessment.
- The default page size is 25 and the maximum is 250. Carry `release.version` as `snapshot` and `nextCursor` as `cursor` on the same selection until there is no cursor. A mismatched cursor returns 400. A changed release returns 422. Restart from the first page after a release change. Keep MCP pages small for geometry-heavy responses.
- Supply one simple WGS84 exterior ring or one box in west, south, east, north order. A positive lot intersection admits the whole site. Filters apply to the whole site. `results[].within` and `totals.within` measure only the drawn area. The seven area fields cover land, planning, study, either flood source, supported footprints, estimated strips and possible paving. Null means missing evidence. `totals` covers every page and merges overlaps independently per layer. Never sum row areas to obtain a district total.
- `geometry=lot` includes whole lot geometry on that page. `geometry=all` includes contributing evidence layers and trail lines. The GET and Connect options `overview=ids`, `overview=map` and `overview=clips` return the matching representative identifiers or compact display geometry across all pages. Use original GeoJSON geometry for measurements. The display rings use integer longitude and latitude in 10⁻⁷ degrees.
- When installed, `planning.options` lists district codes and counts before filtering. Set `planningCode` to one exact code and optionally `minControlPercent` to a whole-site percentage from 0 to 100 inclusive. The corresponding `query_sites` arguments are `planning_code` and `min_control_percent`. Each result has a `planningMatch` giving code, union area, percentage, `repairedSourceIds` and a flag for coverage below 1%. The older `planningM2` and flood totals measure flood controls only.
- `overview=control` requires a code and returns IDs, preview clips and `controlPercent` keyed by representative address ID. `geometry=all` returns the full-precision clipped `control` layer on each page. To reproduce a search or design use `planning.version` as `planningVersion` (`planning_version` on MCP) alongside the separate district `snapshot`. Changing the code or threshold invalidates a cursor. A missing index leaves ordinary queries available and rejects code filters.
- `streetName` matches a full registered name including the street type, ignoring case and repeated spaces. Get the available names from `streetNames` with `overview=map`. Spelling and street type come from the district register. An unknown name returns 422. A known name with no matching measurements returns an empty page. The browser can expand recognised type abbreviations before querying.
- A site can have addresses on several streets. When `addresses[0]` is on a different street, `streetMatches` maps its ID to the first address on the requested street. For a Kipling Avenue search, `streetMatches["423893630"]` points to `425155761` at 6–10 Kipling Avenue. Display the returned name, longitude and latitude and open its UUID. Continue to join layers, counts and geometry by the representative ID. The overrides cover the page, or all matching sites for `overview=ids`, `control` and `map`. An unfiltered query has no overrides.
- For the [Cambridge Road question](site-explorer.md#describe-a-selection), call `query_sites(street_name="Cambridge Road", min_grade=10, canopy_below=15, limit=20)`. Keep the units and inequality directions explicit. Results include 15 sites. The street applies to any entry in `addresses`, and `matchedIds` still uses the first address PFI for each site. Exported `linked_streets` lists the distinct street names.
- To reproduce the sunlight comparison, take the first matching address on each site. Prefer its verified `local.uuid` when present, otherwise use its district `uuid`. Call `get_property_model` with `include_sun=True`. For a four-hour threshold, add `winter.areaM2[8:]` for each facet within that single roof. Keep unavailable and failed requests separate. `sharedRoof` marks a recorded link to other addresses. A false flag cannot establish exclusive ownership. Avoid summing roof areas across units.
- `ground=lot` includes every complete lot grid. `lotOnly` isolates the extra grids without surrounding terrain, `buffered` requires the surroundings, `slopeOnly` finds graded sites without a usable grid and `missing` finds sites without elevation. The counts describe the representative address. Sample counts sum per-site centres, so overlapping sites may include the same ground.
- `minStripWidth=26.5` (`min_strip_width` on MCP) finds 36 sites at or above the 27 Cambridge Road estimate. Width is the sum of measured strip segment areas divided by their combined frontage length. It excludes unmeasured sides. `stripComparison` uses all 5,502 measured district sites before filters and reports the median width, 4.25 m. The separate `stripM2` field merges overlaps within the site.
- The [optional study](site-explorer.md#optional-local-study) enables comparisons such as `flood=different` and `building=studyUnknown`. The standard release rejects study-dependent filters. In both releases `review=trees`, `review=tiny` and `strip=partial` surface evidence to check.

## Reading results

* The property response uses null for missing measures. A missing roof, survey or planning snapshot never establishes zero. An empty detection layer alone does not prove that an object is absent. Features may extend beyond a boundary, and shares range from 0 to 1. Keep source credits and the limitations with exports.
* GeoJSON is WGS84 longitude then latitude. Lengths are metres, areas are square metres and grade is rise divided by horizontal run times 100. AHD refers to Australian Height Datum. Heights above it are explicit fields, never an ellipsoidal GeoJSON Z. Profile samples include both endpoints at equal horizontal spacing. Survey observations and aerial estimates are separate.
* The street layer adds the sampled grid for each nature strip on that page. The frontage and road edge define the grid. Each row-major digit from 0 to 9 represents the fraction covered by a colour class in ninths. The original pixels are excluded.
* Every GET layer includes `sources` and `warnings` arrays. On the planning layer both are empty. Use `planning.sources` for the source layers, retrieval dates and checksums.
* Mesh points are metre triples east, north and up from the returned **building** origin. Face groups are flat triangle arrays of zero-based point indices. Add `baseAhd` to relative heights only when the base is known. A plan-only model can have an illustrative roof profile. Compare `profile`, `source`, `notes` and the selected footprint before using derived measurements.
* Grid offsets are east and north in metres from the returned **grid origin**. A lot export can use a district representative that differs from the requested address pin. For index `i` let `c = i % cols` and `r = floor(i / cols)`. The centre is `east = west + (c + 0.5) × step` and `north = grid.north − (r + 0.5) × step`. In scenario grids, cells outside the lot, in holes and under roofs for sun or wind are null. The [design maps](#rebuild-a-design-map) have their own area mask. Scenario area uses cell centres, so it can differ slightly from the exact plan area. Grid spacing describes sampling density. It cannot establish survey precision.
* GET failures use the generated `google.rpc.Status` shape with a numeric `code` and a top-level `message`. Clients using the previous `error.code` and `error.message` fields must update. Unknown or repeated parameters and invalid bounds return HTTP 400 (code 3), a missing record or route returns 404 (5), insufficient evidence for a standalone surface returns 422 (9), and an unavailable reader returns 503 (14). Native SDK calls return Connect errors.
* A known address can still have a scenario with `result: null` and `unavailable` explaining the gap, while independent planning evidence remains available. Responses are private and uncached.

## Three comparisons to try

### 7 Hyde Park Walk · water level

```sh
site="$base/properties/c4fd2bc1-740a-41cd-98a9-71cb846e561c"
curl -fsS "$site/layers/planning"
curl -fsS "$site/scenarios/flood?rise=0.25"
curl -fsS "$site/scenarios/flood?rise=0.50"
```

The pink hatching shows the intersection with published [Vicmap Planning overlays](https://discover.data.vic.gov.au/dataset/vicmap-planning-planning-scheme-overlay-polygon) and [zones](https://discover.data.vic.gov.au/en_AU/dataset/vicmap-planning-planning-scheme-zone-polygon). The builder recognises FO, LSIO, SBO, UFZ, FMZ, FMO, FMOM, FMOH and FMOVH and their numbered schedules. Unrecognised flood codes stop the import. It clips the features, keeps source identifiers and computes the **union** for the headline area. Individual feature areas may overlap. The clipper drops fragments below 0.01 m². Areas round to two decimal places. Percentages retain up to six decimal places for filtering, with extra precision at the endpoints to distinguish tiny clips from zero or full coverage. Decimal precision does not imply survey accuracy. Both layers and a complete lot inside the study window are required. An empty list with complete coverage means no retained overlap with the checked controls on the retrieval date. Check [Melbourne Water's explanation of flood controls](https://www.melbournewater.com.au/building-and-works/flooding-information-and-advice/flood-planning-controls-explained) for authoritative guidance.

The blue cells answer a separate hypothetical question. The flood calculation uses bare ground, so its roof and tree evidence counts are null. Raise a horizontal water surface 0–5 m above the estimated low point of the lot. Starting at the outside edge of the surrounding terrain grid, enter lower cells through shared sides. This leaves disconnected hollows dry until the water clears a path. Depth is the difference from bare ground, including under buildings. Positive grid values, including those below 1 cm, count towards the reached area. Zero means dry and null is outside the sampled lot. The model has no rainfall, drainage system, retaining walls, vegetation hydraulics, channel capacity, probability or arrival time. It cannot determine flood safety, flood level certificates or building compliance.

### 16 Cambridge Road · sunlight

```sh
site="$base/properties/976f665f-0322-468d-b136-e29b4643b951"
curl -fsS "$site/scenarios/heat?season=summer&hour=15&trees=true"
curl -fsS "$site/scenarios/heat?season=summer&hour=15&trees=false&series=true"
```

The duration grids weight the first and last hourly samples by one half, representing nine hours from 08:00 to 17:00 in Melbourne. At 16 Cambridge Road, crowns add at least three hours of shade to 564 of 732 m² on the January example and 513 m² in July. These are modelled hours with opaque crowns.

Change `hour` between 8 and 17 in Melbourne time. The two representative dates are 15 January (AEDT) and 15 July (AEST). [NOAA solar geometry](https://www.gml.noaa.gov/grad/solcalc/solareqns.PDF) provides the sun direction. Each open cell is tested against the slope, 3D roofs and estimated crown volumes within 40 m. A clear cell reports direct illumination relative to a surface facing the sun. A blocked cell has zero direct sun. `treeShadeM2` counts only the additional area shaded by trees. [Shade is one contributor to heat exposure](https://www.epa.gov/heatislands/benefits-trees-and-vegetation). The calculation has no temperature, evaporation, material, cloud or reflected radiation model.

### 28 Central Avenue · wind exposure

```sh
site="$base/properties/2d0850bc-1aa4-47b9-b7cf-c748f395bbc7"
curl -fsS "$site/scenarios/wind?bearing=315&trees=true"
curl -fsS "$site/scenarios/wind?bearing=45&trees=true&series=true"
```

`bearing` is the direction the wind comes **from**, clockwise from north. The arrows point downwind. Each open cell samples 28 upwind sightlines from 1.5 m above ground, at seven bearings within ±30° and four elevations from 0° to 15°. The calculation checks terrain, roof faces and crown volumes over 40 m. `openPercent` is the mean share of unobstructed directions. `treeScreenPoints` is the decrease in openness in percentage points with crowns enabled. It treats crowns as opaque while preserving clearances below branches. [Real shelter varies with vegetation structure and porosity](https://agriculture.vic.gov.au/farm-management/soil/erosion/effective-shelterbelt-design). This geometric comparison cannot estimate speed, gusts, turbulence or wind loads.

All three scenarios use [historical Vicmap ground data](https://www.land.vic.gov.au/maps-and-spatial/spatial-data/vicmap-catalogue/vicmap-elevation). Landscaping, recent development, missing objects and uncertain heights affect the result. Sun and wind require a full lot canopy scan. The comparison covers the selected lot and includes estimated screens in its surroundings. Disabling crowns changes the calculation without editing the source.

## Test a planting

Use `ExploreHeat` and `ExploreWind` with the same `planting` value. Their GET bindings accept a JSON list encoded as a single query value. Connect accepts this JSON string directly. This example keeps all existing trees.

```sh
site="$base/properties/30288"
trees='[{"lon":145.311376994,"lat":-37.790938718,"heightM":8,"diameterM":6,"baseM":2}]'
curl -fsSG "$site/scenarios/heat?season=summer&hour=15&series=true" --data-urlencode "planting=$trees"
curl -fsSG "$site/scenarios/wind?bearing=315&series=true" --data-urlencode "planting=$trees"
```

The MCP tool `explore_property_scenario` takes a list of objects. Omit `include_grid` for compact results.

```json
{"key":"30288","scenario":"heat","series":true,"include_grid":true,"planting":[{"lon":145.311376994,"lat":-37.790938718,"height_m":8,"diameter_m":6,"base_m":2}]}
```

- Supply one to eight WGS84 points. Each snaps to a distinct open ground cell within the lot. The model tests each ray against an opaque ellipsoid with total height 1.5–45 m, diameter 2–30 m and crown base between zero and the top, exclusive of the top. Sizes are in metres above the trunk's sampled ground. Footprints, service lines, planting permissions and future growth require separate review.
- `canopy.matches` lists eligible [Vicmap Tree Urban](https://discover.data.vic.gov.au/dataset/vicmap-vegetation-tree-urban-point) identifiers and original and historical heights. Set `historicalHeights=true` (`historical_heights` in MCP) to substitute 2017–18 heights for matched crowns in both comparisons. A spatial match cannot establish whether the same tree survives. This option returns 422 on a supported model with no matches. Vicmap © State of Victoria (DTP), CC BY 4.0.
- `canopy.planted` returns the snapped coordinates and zero-based cell index. With crowns enabled, `canopy.impact.retainedGrid` gives existing readings on the same cells as `result.grid`. For 16 Cambridge Road at 3 pm, 31 previously sunny square metres change to shade. At 315° the share of open paths falls by 2.73 percentage points. `trees=false` omits the impact and shows the no-crown grid.
- With `series=true`, compare `points[].retained` with `withTrees` for the planting effect. `withoutTrees` remains available. `duration.newShade` gives extra shade in hours beyond the existing trees. `duration.oneHourNewM2` is 68 at this site. `duration.addedShade` still compares all crowns with none. The compact MCP result omits every grid.
- `task verify:properties` checks numerical agreement at 16 and 27 Cambridge Road. The independent check intersects ray segments with cell boxes and solves a quadratic for each proposed crown, including overlapping crowns. It shares ground, baseline geometry and solar directions with the model. It cannot validate actual shade or weather.

## Reproduce a map area

Read `release.metresLon` and `release.metresLat` from the assessment, or `assessment.release` on a detailed design. For a local metre frame, subtract a common longitude and latitude from each coordinate and multiply the two differences by those factors. The GeoJSON coordinates stay in longitude and latitude. The following optional check uses Shapely 2.1 and pyproj to compare the register's scale with an ellipsoidal measurement of the same outline. Run it against the local service.

```python
import json
from urllib.request import urlopen
from pyproj import Geod
from shapely import orient_polygons
from shapely.geometry import shape

with urlopen("http://127.0.0.1:18091/api/v1/properties/29790/assessment") as response:
    assessment = json.load(response)
site, release = assessment["site"], assessment["release"]
lot = orient_polygons(shape(site["lot"]))
plan = lot.area * release["metresLon"] * release["metresLat"]
ellipsoid, _ = Geod(ellps="WGS84").geometry_area_perimeter(lot)
print(round(plan, 2), round(ellipsoid, 2))
```

For the December release this prints `1342.86 1340.43`, in square metres. Use the full scale values in calculations. The text shown under **Sources and model assumptions** rounds them for display.

## Rebuild and verify

Edit the Protobuf files under [proto/property/v1](../../proto/property/v1). Use `google.api.http` for routes, `buf.validate` for request constraints, `gnostic.openapi.v3` for the document, operations, defaults and field descriptions, and [metadata options](../../proto/property/v1/metadata.proto) for units, grouping and example sites.

Buf runs the [Connect OpenAPI plugin](https://github.com/connectrpc/protoc-gen-connect-openapi) locally through [buf.gen.yaml](../../buf.gen.yaml). The [Go tool module](../../tools/protobuf/go.mod) pins it alongside the Go and Connect-Go generators. pnpm supplies the TypeScript generators. The first run downloads any missing modules and the imports pinned in [buf.lock](../../buf.lock). Keep generated files together and rebuild the server and app after changing the contract.

```sh
pnpm install --frozen-lockfile
go -C tools/protobuf mod download
task generate:properties
task check:properties
```

Use the existing [property registers, scene captures and comparison indexes](property-explorer.md#reproduce-the-indexes) and [elevation release](ground-elevation.md#rebuild-the-local-estimates). The repository omits local source imagery, large extracts and private model state. Search can still work with a partial installation. The end-to-end verification uses the study data for Mooroolbark, Ringwood and Docklands.

To reproduce the examples, keep the matching snapshots under `data/scenes` and the [saved roof fits](../../src/lib/address-scene-roof.ts) under `data/roof-review-loop/address-surfaces-v1`. Missing scans can leave a crown without a height at 27 Cambridge Road. At 28 Central Avenue the 45° wind example gave 35.81% open sightlines with trees and 77.51% without. Omitting the saved roof fits changed those results to 35.90% and 77.79% on the same terrain.

```sh
# Fetch both complete district windows only when a fresh snapshot is needed
task map:planning -- --refresh
# Recompute lot intersections offline after a register change
task map:planning
task property:analysis
# Optional public planning and boundary sources, then the offline build
task map:constraint-sources
task property:constraints
task map:check-constraints
# Deterministic checks without the app or real property data
node scripts/test-scenarios.mjs
node scripts/test-history.mjs
node scripts/test-sites.mjs
node scripts/test-design.mjs
node scripts/test-study-expected.mjs
scripts/ml/.venv/bin/python -m pytest -q scripts/ml/tests/test_{flood_planning,site_analysis,site_constraints,property_mcp,study_expected}.py
# Check both Connect encodings, HTTP, MCP and Chrome against the running app
task verify:properties WEB_PORT=3008
# Regenerate the three miniature diagrams if the examples change
node scripts/scenario-previews.mjs
```

For a local installation with all the public layers, the extra checks below require the [two Vicmap extracts and City stormwater](city-stormwater.md#rebuild-and-verify), [service areas](service-areas.md#install-and-check), [survey marks](ground-elevation.md#install-and-check-the-marks), [tree heights](property-explorer.md#compare-aerial-outlines-with-historical-tree-heights), [Vicmap Hydro](vicmap-hydro.md), [weather](heat-and-wind.md) and [gauge archives](site-design.md#explore-recorded-rain). Set `ADDR_SOFTWARE_GL=0` to use hardware rendering for the map journeys on a Mac or `1` for SwiftShader.

```sh
export ADDR_EXPECT_SERVICE_AREAS=1 ADDR_EXPECT_SURVEY_MARKS=1 ADDR_EXPECT_TREE_SURVEY=1 ADDR_EXPECT_HYDRO=1
export ADDR_EXPECT_HEAT=1 ADDR_EXPECT_WIND=1 ADDR_EXPECT_STREAMFLOW=1 ADDR_EXPECT_RAINFALL=1
export ADDR_EXPECT_MOOROOLBARK_CONTEXT=1 ADDR_EXPECT_SURROUNDINGS=1 ADDR_EXPECT_STORMWATER=1
task verify:properties WEB_PORT=3008
task verify:platform:nearby WEB_PORT=3008
task verify:pin-checks WEB_PORT=3008
task map:check-pins WEB_PORT=3008 -- --live
task verify:elevation WEB_PORT=3008
task verify:service-areas WEB_PORT=3008
task verify:map-layers WEB_PORT=3008
```

For a standard release, run `ADDR_EXPECT_STANDARD=1 task verify:properties WEB_PORT=3008` against a reader started without `ADDR_LOCAL_UTILITIES` or `ADDR_LOCAL_FLOOD_STUDY`. The check fails if the reference sites return either local source. It scans all 9,917 sites for private study geometry and measures, verifies that a study-only search returns 422, and checks the source credits on the mapped code downloads when the planning index is installed. The [local evidence instructions](site-design.md#run-and-check-locally) explain the optional data paths. The expectation flag only changes the verifier.

By default the HTTP and MCP checks look for wind and rain archives on the machine running the tests. If the reader has no wind archive, set `ADDR_EXPECT_WIND=0` to check the unavailable response. Use `ADDR_EXPECT_RAINFALL=0` for a missing rain archive. These settings let you test a separate, smaller installation without moving any files.

The refresh downloads fixed study windows. It does not send an address to the provider. It checks coordinate system, counts, ordering, codes and SHA-256 manifests before replacing the local pointer and SQLite release. Files live under `data/vicmap/planning` and `data/property-register/planning.sqlite`. Attribution for the transformed Vicmap data and sample diagrams is © State of Victoria, Department of Transport and Planning, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain the individual source terms for other providers.
