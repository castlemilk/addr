# addr

Explore Australian suburbs and properties. Compare markets and neighbourhoods,
select an address, inspect its site in 3D, and use Fieldwork to review evidence.

- [Explore suburbs](http://127.0.0.1:3008/suburbs) covers 15,329 geographic
  localities. The [suburb intelligence guide](docs/design/suburb-intelligence.md)
  explains the separate release, sources, partial address coverage and rollback.
- [Local brief](http://127.0.0.1:3008/brief) puts nearby notices, housing figures
  and public discussions on one page. Save a property, street or suburb in this
  browser to [see what changed](docs/design/updates.md#check-a-local-brief) on your next visit.
- [Weekly digest](http://127.0.0.1:3008/brief/weekly) brings together the last seven
  days for your saved places. Choose a reminder day, hide council-wide news or
  [try the 30-day pilot](docs/design/local-brief-pilot.md). These choices stay in this browser.
- [Community](http://127.0.0.1:3008/community) has public discussions for
  Australia, states and territories, suburbs, streets and registered properties. The
  [community guide](docs/design/community.md) covers posting, avatars and moderation.
  [Community illustrations](docs/design/community-illustrations.md) follow each
  locality down to its streets and properties. Open a banner to see the full print.
  [Browse the public image gallery](https://addr-images.ben-ebsworth.workers.dev/)
  or [download a sample and verify it](deploy/images/README.md).
  In [Mooroolbark](http://127.0.0.1:3008/community?place=21755), expand a **Q&A preview**,
  edit both sides of the conversation and publish it under one profile. Choose from six
  [writing personas](docs/design/community.md#write-a-qa-with-personas) or use the
  [optional local AI](docs/design/community.md#optional-local-ai) to draft their replies.
- [Location updates](http://127.0.0.1:3008/community?view=updates&place=21755) bring
  news, council notices, legislation, public works and [government data](http://127.0.0.1:3008/community?view=updates&place=21755&kind=data)
  into the same tree. Run `task updates -- refresh --due` to populate or refresh the local archive.
  The [updates guide](docs/design/updates.md) covers sources, filters, imports and recovery.
- [Topics](http://127.0.0.1:3008/community?view=topics&place=21755) turns recent updates
  into editable questions. Check the original sources, start a thread or join the discussion
  already under way in that place.
- Try [Mooroolbark → Cambridge Road](http://127.0.0.1:3008/suburbs/vic/mooroolbark?street=CAMBRIDGE+ROAD#properties).
  Choose 27, open its report and save it for [comparison](http://127.0.0.1:3008/reports).
  Use **Screen development sites** to test a project in the installed district.
- [Everything addr does](http://localhost:3008/everything) lists each feature with a link, then lets visitors compare two layers over
  an [illustrated site](docs/design/addr-illustrations.md). With the [local data installed](docs/design/city-stormwater.md#rebuild-and-verify),
  **Examples** opens a [registered site](http://127.0.0.1:3008/everything?example=parcels#nearby),
  [two pins for one address](http://127.0.0.1:3008/everything?example=pins#nearby) or
  [council drains](http://127.0.0.1:3008/everything?example=drains#nearby). Follow each plan into Explorer or 3D.
- [Search for 2 Newman Road](http://127.0.0.1:3008/?q=2+Newman+Road). The initial results show both source records, even before the page scripts load.
  In [Nearby](http://127.0.0.1:3008/explore?address=28826&addressUuid=60aa7490-c2a0-4154-ab05-732cedc0a658&nearby=1),
  choose **Shared** to inspect the four records found around both pins, follow one into 3D or download the filtered GeoJSON.
  See [pin checks in HTTP, Connect and MCP](docs/design/property-api.md#check-an-address-pin).
- Open [property scenarios](http://localhost:3008/everything#scenarios) to change a water
  level, compare tree shade or turn the wind on three Mooroolbark sites.
  The simulations explore geometry. They cannot forecast weather or flood risk.
- Compare [neighbourhood heat and tree cover](http://127.0.0.1:3008/explore?view=sites&theme=heat&focus=site&site=vicmap-addr-50999467) with shade at an address. In [Wind at 28 Central Avenue](http://127.0.0.1:3008/explore?view=scenarios&scenario=wind&address=28756&bearing=45), choose a bearing from three stations and see how trees and terrain screen the site. [Install and check both optional archives](docs/design/heat-and-wind.md#install-and-verify) with `task map:heat` and `task map:wind`.
- [Try a planting](docs/design/site-explorer.md#try-a-planting) at 16 Cambridge Road. Compare new shade through the day and upwind sightlines from eight directions, then download the readings or reopen the same trees by link.
- Open [Site explorer](http://localhost:3008/explore?view=sites) to inspect a lot, draw an area, combine filters and download CSV or GeoJSON. The [site guide](docs/design/site-explorer.md) covers terrain availability, roof rainfall, flood evidence and the private local study. Build the offline index with `task property:analysis` after installing the source registers.
- [Describe a selection](docs/design/site-explorer.md#describe-a-selection) in **Filters**. Try “Cambridge Road with slope at least 10% and canopy below 15%”. Review the fields and apply them. [Compare roof sun](http://127.0.0.1:3008/explore?view=sites&panel=results&streetName=CAMBRIDGE+ROAD&minGrade=10&canopyBelow=15) checks the matching addresses on the current page.
- Try a 6 × 4 m extension at [34 Kipling Avenue](http://127.0.0.1:3008/explore?view=design&address=28374).
  [Site design](docs/design/site-design.md) compares utility crossings, rain, tank capture and shadow.
  [Explore public Vicmap Hydro](docs/design/vicmap-hydro.md) on the 3D map or in Site design. Try [hydrants near 27 Cambridge Road](http://127.0.0.1:3008/map?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&hydroLayers=hydrants) and [six sites touching mapped water areas](http://127.0.0.1:3008/explore?view=sites&hydroLayer=waterbodies&maxHydroDistanceM=0&panel=results). Run `task map:hydro` to install the optional public files.
  [Find sites by drainage](docs/design/site-explorer.md#find-sites-by-drainage) across the district, such as [sites within 30 m of a waterway](http://127.0.0.1:3008/explore?view=sites&theme=drainage&panel=results&waterLayer=mw_waterways&maxWaterDistanceM=30).
  [Compare drainage catchments](docs/design/site-design.md#compare-catchments-across-a-site) across the whole lot and inspect water features within 150 m using the local Melbourne Water layers.
  [Show parcels and roads near 27 Cambridge Road](http://127.0.0.1:3008/explore?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&nearby=1&siteOutline=1) or [compare both pins at 2 Newman Road in 3D](http://127.0.0.1:3008/map?address=28826&addressUuid=60aa7490-c2a0-4154-ab05-732cedc0a658&surroundings=all&pinDistance=1). [How the pin check works](docs/design/city-stormwater.md#compare-the-address-pin-with-its-site).
  [Inspect inner Melbourne stormwater, parcels and roads](docs/design/city-stormwater.md) at [301 Footscray Road](http://127.0.0.1:3008/explore?address=2001&addressUuid=b865485a-4e90-4bcd-9caf-9494a9d02754). Try **Nearby** at [818 Bourke Street](http://127.0.0.1:3008/explore?address=5018&addressUuid=006c38b1-3c5f-43ea-95f5-b676f1eaeb8c&nearby=1) to see how the pin relates to a mapped lot.
  [Check which electricity and water areas cover an address](docs/design/service-areas.md). Switch between roles at [27 Cambridge Road](http://127.0.0.1:3008/map?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&serviceArea=electricity) or [inspect a gap in Donvale](http://127.0.0.1:3008/map?address=13342&addressUuid=d87bea1b-524d-4a1c-9688-143554fcdd80&serviceArea=electricity).
  [Find service crossings](docs/design/site-explorer.md#find-service-crossings) across 11 provider layers, then follow a mapped line into the site plan. Try [survey drains on Kipling Avenue](http://127.0.0.1:3008/explore?view=sites&theme=utilities&panel=results&utilityLayer=mw_drains_survey_2021&streetName=KIPLING+AVENUE).
  With the optional local utility snapshot, [find sewer records to review](docs/design/site-explorer.md#find-sewer-records-to-review) and [check their source fields against historical ground](docs/design/site-design.md#review-sewer-levels).
  [Save an offline report](docs/design/site-design.md#save-a-site-report) with both plans and the inputs needed to reproduce them.
  Check [planning and boundaries](docs/design/site-design.md#check-planning-and-boundaries) at 27 Cambridge Road or [find sites by zone, overlay or protected area](docs/design/site-explorer.md#find-a-mapped-control).
  Follow the [roadmap](TODO.md) for evidence gaps and the next comparisons.
- [Explore recorded rainfall](http://127.0.0.1:3008/explore?view=design&address=28374&tool=storms&rainDate=2022-10-26&gauge=229249A&through=8)
  at 34 Kipling Avenue. Compare four nearby gauges, inspect creek levels and test the accumulated rain on the site or individual roof facets.
  [Build the local archive](docs/design/site-design.md#install-and-verify-the-gauges) with `task map:rainfall`.
  Add [hourly creek flow](docs/design/site-design.md#install-and-check-creek-flow) with `task map:streamflow`. Switch between [mean discharge and creek height](http://127.0.0.1:3008/explore?view=design&address=28374&tool=storms&rainDate=2022-08-23&gauge=229249A&through=15&creek=flow) at the same hour.
  [Replay the same hour at 27 Cambridge Road](http://127.0.0.1:3008/explore?view=design&address=29790&tool=storms&rainDate=2022-10-26&gauge=229249A&through=8#hour-weather) with [three nearby weather stations](docs/design/heat-and-wind.md#replay-a-storm-hour). Try the recorded bearings against the terrain and tree model.
  [Check how much gauges differ](docs/design/site-design.md#how-much-can-rain-vary-nearby) on days outside the examples.
- [Compare two photo dates](docs/design/site-explorer.md#compare-dated-photos) at [216–218 Hull Road](http://127.0.0.1:3008/explore?view=history&address=29531).
  On installations with a registered archive, [find the flagged sites](http://127.0.0.1:3008/explore?view=sites&panel=results&theme=photos&photoReview=flagged) or [repeat the search over the API](docs/design/property-api.md#review-dated-photos).
  Flags show where the photos differ in colour. A person still needs to inspect both dates.
- [Compare sun across the roof at 27 Cambridge Road](http://127.0.0.1:3008/explore?address=29790&layer=roofs&roofStudy=sun).
  Choose a face on the aerial image, vary the minimum hours, compare tree cover and [download the facet measurements](docs/design/site-explorer.md#compare-roof-sunlight).
- [Trace the street section at 27 Cambridge Road](http://127.0.0.1:3008/explore?address=29790&layer=elevation&section=1&runoff=1).
  Move from the road to the building, follow incoming paths in 3D or
  [compare two runoff windows](docs/design/ground-elevation.md#trace-water-arriving-from-outside).
- The [property API and MCP guide](docs/design/property-api.md) covers the
  [local catalogue](http://localhost:3008/api/v1), [OpenAPI 3.1 document](http://localhost:3008/api/v1/openapi.json),
  [twelve paged property layers](docs/design/property-api.md#read-or-download-a-whole-layer), district queries, 3D geometry, terrain and fourteen read-only tools. Connect-Go
  serves the API. Run `task serve:properties SERVER_PORT=18091` for the API
  alone, then `task mcp:properties WEB_PORT=18091` to use that service over stdio.
- The [property map](http://localhost:3008/map) searches the local register
  and active, numbered Mooroolbark Vicmap addresses. Try
  [27 Cambridge Road](http://localhost:3008/map?address=29790) or
  [32 Sheldon Avenue](http://localhost:3008/map?address=50998190&addressUuid=vicmap-addr-50998190&street=1).
  Open a [shared lookup](http://localhost:3008/?q=32+Sheldon+Ave) to see its matches without choosing an address.
  Type a street name, unit such as `1309/241 Harbour`, number range such as
  `188–190 Hull Rd`, or decimal latitude and longitude. Select a search result
  or click a house number to inspect the site. Dark circles group nearby points.
  **Copy link** keeps the selected address, elevation, flood, nature strip, LiDAR,
  public water layers, nearby drains, parcels, roads, service area and survey mark selection. **Compare area**
  opens the [property explorer](docs/design/property-explorer.md).
  A [shared address point](http://localhost:3008/map?lat=-37.81317329406738&lon=144.94316864013672)
  lets you page through the units or filter by unit and street number, such as
  `1309/241`. Existing links with map parameters on `/` redirect to `/map`.
- Turn on **Elevation** at [27 Cambridge Road](http://localhost:3008/map?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&elevation=1)
  to follow the fall from the street. Select **View profile** for point readings
  or **3D Studio → Slope view** for the building on the hill. The
  [terrain guide](docs/design/ground-elevation.md) explains how to install,
  check and interpret the historical Vicmap estimates.
  [Compare nearby survey marks](docs/design/ground-elevation.md#compare-survey-marks-with-the-terrain)
  with the ground estimate using `task map:survey-marks`.
  [Inspect LiDAR tree heights on Taylor Road](docs/design/property-explorer.md#compare-aerial-outlines-with-historical-tree-heights)
  alongside the photographic outlines and wetland.
- **Review analysed layers** opens the linked building in its saved scan.
  Switch between the aerial and 3D views, use **Filters** to explore objects
  or open **Tools** on a phone to edit an outline. **Map** returns to the
  selected address, including when a scan covers neighbouring properties.
- **Property record** brings the readings for one address together. **Check this feature**
  opens the selected feature's measurements. Use [Fieldwork property data](docs/annotation/property-data.md)
  to plan a visit, check evidence and share a reviewed observation.
- The [Fieldwork editor](#fieldwork-annotation-workspace) has a separate service and
  sign-in. Set `NEXT_PUBLIC_FIELDWORK_URL` before building to link to a self-hosted
  workspace. The default opens the hosted Fieldwork app.

The local and district registers overlap. The lookup skips district rows that
already have an exact local link. Several remaining records can describe the
same site. District identifiers stay separate from local editing and review IDs.
Run `task verify:lookup` against the running app and installed registers to check
the search, pin selection, history and mobile screens.

Address and place searches can use a local index. Aerial images, hosted
workspaces and optional services need access to their respective providers.

Built as a **Go 1.27 microservice** using **Buf v2** and **Connect-Go**, serving a **Connect-ES** Next.js frontend with embedded **SQLite R\*Tree & FTS5**.

---

## ⚡ Architecture & Tech Stack

```
   ┌─────────────────────────────────────────────────────────────┐
   │                   Next.js 16 + React 19                     │
   │               Connect-ES Typed Client                       │
   │         (MapComponent + Sidebar + Live Autocomplete)        │
   └──────────────────────────────┬──────────────────────────────┘
                                  │ Connect Protocol (HTTP/2 / h2c)
                                  ▼
   ┌─────────────────────────────────────────────────────────────┐
   │                 Go 1.27 Microservice (8085)                 │
   │           Connect-Go (connectrpc.com/connect)               │
   │  - errors.AsType[E] (Go 1.27 generic error extraction)      │
   │  - t.Attr structured testing attributes                     │
   │  - sync.WaitGroup.Go concurrent R*Tree lookups              │
   │  - new(expr) (Go 1.26 value-expression allocation)          │
   └──────────────────────────────┬──────────────────────────────┘
                                  │
                                  ▼
   ┌─────────────────────────────────────────────────────────────┐
   │           Embedded SQLite Store (australia_geo.db)          │
   │  - `places_rtree`: 7,800+ POIs with Haversine re-ranking    │
   │  - `addresses_rtree`: 10,000+ official G-NAF addresses      │
   │  - `places_fts` & `addresses_fts`: FTS5 full-text search    │
   └─────────────────────────────────────────────────────────────┘
```

---

## 🚀 Running the Services

### 1. Start the Go Microservice
`task build` builds the Go server, local Explorer reader and web app. Run it
from the repository root with the same `SERVER_PORT` as the Go server.

```bash
task build SERVER_PORT=8085 NEXT_PUBLIC_GEO_SERVICE_URL=http://localhost:8085
./bin/geoserver -port 8085 -db data/australia_geo.db
```
*Health Check:* `curl http://localhost:8085/healthz`

### 2. Start the Connect-ES Frontend
```bash
NEXT_PUBLIC_GEO_SERVICE_URL=http://localhost:8085 pnpm run start -p 3008
```
Open [http://localhost:3008](http://localhost:3008) in your browser.

---

## 🧰 Taskfile Workflow

All build, run, test, and lint workflows are available through [Task](https://taskfile.dev):

```bash
task setup          # Go modules + pnpm install + Python venv
task generate       # Buf lint, Go/TS clients, property OpenAPI and catalogue
task build          # Go server, local property reader and Next.js bundle

task test           # go test + pytest + tsc
task lint           # go vet + eslint + ruff

task mock           # all of addr on made-up data at :3108, apart from data/ and .env (docs/local-mock.md)
task mock:test      # every test, with one table at the end
task mock:browser   # every screen in Chrome at laptop and phone width, with pictures

task start          # ML generator + Go service + web UI in background
task status         # process state + health checks for all three services
task logs           # tail .run/*.log
task stop           # stop all background services
task restart        # stop + start
task dev            # ML + Go in background, Next.js dev server in foreground

task models         # download ONNX models, e.g. task models -- --presets hot-buildings
task tiles          # batch-build building tiles, e.g. task tiles -- --bbox 145.308,-37.797,145.320,-37.786 --zooms 16 --heights
task addresses      # extract per-address roof records, e.g. task addresses -- --bbox 145.308,-37.797,145.320,-37.786
task verify:ui      # headless Chrome smoke test: tiles, roof meshes, Deep 3D Studio (screenshots in /tmp/addr-verify)
task verify:journey # desktop and mobile search, outline inspection, sharing, 3D and scene selection
task verify:boundaries # synthetic CRM edits, touch drawing and save recovery
task verify:fieldwork-teams   # four disposable accounts, assignments, approval and revocation
task verify:fieldwork-records # disposable private review workflow against a running addr site
task verify:fieldwork-editing  # local browser fixtures for image, map and scene editing
task ml             # run the realtime tile generator in the foreground
```

Ports default to Go `8085`, ML `8090`, web `3008` and can be overridden per run:
`SERVER_PORT=9000 ML_PORT=9001 WEB_PORT=9002 task start`. PID files and logs live in `.run/`.
`task start` wires the Go service to the ML sidecar automatically via
`TILE_GENERATOR_URL`, so new tiles are generated on demand.

> **Data & models are local-only.** `data/` (tiles, geo DB, scenes, imagery
> caches — about 81 GB), ONNX/SAM3 weights, `bin/` binaries and external
> reference checkouts are gitignored and regenerated by the tasks below.
> Since 2026-11-20 the bulk of `data/` and the model weights live on the
> external drive `/Volumes/gamma-systems-1/addr/`, reached through symlinks, so
> **that drive must be mounted** before running the pipeline.
> See [docs/data-and-models.md](docs/data-and-models.md) for the layout,
> where each path now lives, producers, and what little is tracked
> (`data/imagery/*/provenance.json`).

---

## 🛰️ AI Building Tile Pipeline (2D Imagery → 3D Structures)

An offline Python pipeline (`scripts/ml/`) converts high-resolution aerial imagery
into **Google-Maps-style building footprints, tree canopies, and metric heights**,
written as gzip-compressed Mapbox Vector Tiles into an overlay MBTiles archive.
The existing Go microservice serves it unchanged at `/tiles/{z}/{x}/{y}.pbf`, and
the MapLibre style renders flat outlines at street zooms plus extruded volumes in
3D, with per-feature metadata popups (height, floors, footprint area, volume).

Pipeline stages:

```
aerial tiles (Google/ESRI) → building segmentation (ONNX, sliding window)
   → optional SAM3 text-prompt roof refinement → monocular depth (Depth Anything V2)
   → shared metric height calibration → roof model (eave/ridge/type/orientation)
   → vegetation (ExG) + depth canopy extraction → polygonization + simplification
   → OSM cadastre merge (IoU) → MVT/MBTiles (building + tree layers)
```

The MapLibre map renders building outlines at street zooms and, in 3D, the
`RealRoofLayer` builds real pitched-roof meshes from the tile footprints plus the
estimated eave/ridge/roof-type parameters (no procedural stock houses).

### 1. Install the pipeline environment

```bash
uv venv --python 3.12 scripts/ml/.venv
uv pip install --python scripts/ml/.venv/bin/python -r scripts/ml/requirements-dev.txt
```

### 2. Download pretrained models

```bash
# list available presets
scripts/ml/.venv/bin/python -m scripts.ml.fetch_models --list

# recommended: HOT fAIr DINOv3-S building footprints (aerial) + Depth Anything V2
scripts/ml/.venv/bin/python -m scripts.ml.fetch_models
```

| Preset | Model | Size | Notes |
| :--- | :--- | ---: | :--- |
| `hot-buildings` | HOT fAIr DINOv3-S (UPerNet) | 220 MB | Aerial building footprints, 256px window @ 192px stride |
| `geobase-unet` | GeoBase U-Net | 30 MB | Lightweight alternative |
| `ade20k-segformer` | SegFormer-B0 ADE20K | 15 MB | Generic classes (`building`, `house`), coarse |
| `sam3` | SAM 3 text-promptable (int8 ONNX) | 880 MB | Roof-outline refinement with prompts like `"house"` |
| `depth` | Depth Anything V2 Small | 95 MB | Monocular depth for per-building heights |

### 3. Build building tiles for an area

```bash
scripts/ml/.venv/bin/python -m scripts.ml.pipeline \
  --bbox 145.308,-37.797,145.320,-37.786 \
  --zooms 16 \
  --heights \
  --trees \
  --imagery-offset 3 \
  --simplify-px 0.75 \
  --min-area-m2 12 \
  --preview-dir data/previews \
  --geojson data/buildings.geojson \
  --out data/australia_tiles.mbtiles
```

Key options: `--zooms 15,16`, `--provider esri`, `--imagery-offset 3` (imagery
zoom = output + offset; z19 source imagery gives the tightest roof boundaries at
the cost of ~2-3x runtime), `--simplify-px 0.75` for finer polygon edges,
`--min-area-m2 12` to drop segmentation speckle, `--trees` to add the
depth-filtered canopy layer, `--sam3` to refine roof outlines with SAM 3 text
prompts (`--sam3-prompt house`, `--sam3-threshold 0.4`, `--sam3-min-iou 0.3`;
adds ~40 s/tile on CPU), `--sam3-trees` to also refine/complete canopies
(`--sam3-tree-prompt tree`), `--sam3-min-evidence 0.2` to drop detections with no
SAM3 support (measured: removes vegetation false positives but also ~50% of address
coverage — keep the default 0.0 unless reviewing a flagged area), `--no-osm` to skip the Overpass merge, `--heuristic`
for a model-free offline run, `--procedural` for synthetic imagery,
`--limit-tiles N` for quick samples. `--preview-dir` writes annotated QA images
showing each footprint colored by source (red = AI building, green = AI tree,
blue = OSM, purple = merged) with heights.

### 3b. Extract per-address roofs

Associates G-NAF address points with the extracted roof footprints and emits one
record per address (roof ring in metres, roof model, area, and a building kind):

```bash
task addresses -- --bbox 145.308,-37.797,145.320,-37.786
# or directly
scripts/ml/.venv/bin/python -m scripts.ml.addresses \
  --tiles data/australia_tiles.mbtiles \
  --db data/australia_geo.db \
  --bbox 145.308,-37.797,145.320,-37.786 \
  --out public/address-roofs.json --format json
```

The tool deduplicates tile-buffer copies of footprints, matches each address to
the containing/nearest footprint (default 12 m), counts distinct dwellings per
footprint, and classifies the building kind: `house`, `units`, `business`,
`school`, `industrial`, `civic`, `large` (large uses footprint area and dwelling
count; POI categories are only consulted with `--places` because the bundled
places feed contains mobile services registered at home addresses).
`public/address-roofs.json` is generated data (gitignored) and feeds the Deep 3D
Studio lookup; without it the studio falls back to live map tile features.

### 3c. Review SAM3 boundaries separately

SAM 3 can be run on its own to inspect and validate roof and canopy boundaries
before baking them into an archive:

```bash
task sam3:review -- --bbox 145.310669,-37.792422,145.316162,-37.788081 --zooms 16 --limit-tiles 1 --prompts house,tree
# equivalently
scripts/ml/.venv/bin/python -m scripts.ml.sam3_review \
  --bbox 145.310669,-37.792422,145.316162,-37.788081 --zooms 16 \
  --existing data/australia_tiles.mbtiles \
  --prompts house,tree --threshold 0.4 --out data/sam3-review
```

For every tile it writes:

- `preview_z_x_y.png` — imagery with the existing archive footprints in red
  (yellow where a SAM3 proposal would replace them), SAM3 mask outlines in
  green, and cyan detection boxes labelled with the prompt, confidence, and
  area. Inspect this to judge boundary quality.
- `sam3_proposals.geojson` — SAM3 polygons in WGS84 with `prompt`, `score`,
  `area_m2`, `match_iou`, and `status` (`replace` / `weak` / `extra`).
- `report.json` — per-tile and per-prompt `replace`/`extra`/`missed` counts plus
  the mean best IoU against the existing archive.

Reading the report: high `missed` counts with low mean IoU mean the archive
footprints do not line up with the imagery/SAM3 (offset, merged, or vegetation
blobs) — the preview shows exactly where. When the proposals look good, bake
them into a rebuild with `--sam3` (roofs) and `--sam3-trees` (canopies, prompt
`tree` by default) and regenerate `task addresses`.

### 4. Serve and view

Restart the Go microservice with the generated archive (see above), reload the
frontend, and enable **3D buildings** in **Layers**. The
`local-vector` source exposes a `building` layer with `height`, `min_height`,
`render_height`, `render_min_height`, `source`, `levels`, `area_m2`, `kind`,
`roof_type`, `eave_height`, `ridge_height`, and `ridge_angle`, plus a `tree`
layer (**Vegetation** toggle) with the same height fields. In 3D the roof mesh layer
constructs walls plus hipped/gabled/flat roofs from those parameters. Clicking a
rendered building or canopy shows estimated height, roof model, floors,
footprint area, and volume, labelled by provenance (AI / OSM / OSM+AI).

[Deep 3D Studio](http://localhost:3008/map?address=29790&studio=1) resolves the
selected address against `address-roofs.json`. If the selected unit has no extracted
roof, the viewer explains the gap and keeps the site imagery available. An
unlabelled map point can use a nearby record within 45 m or a mapped footprint.
The viewer identifies the source.

Drag to orbit, use **Top** to compare the roof with the aerial, or hide the model
to inspect the imagery. **Try a different roof** previews shape and height changes
in memory. **Restore extracted model** returns to the saved geometry. The model footprint
and the area estimated from a saved scene can differ. Optional vegetation and
surface relief are visual estimates. The vertical scale changes the rendering
without changing the source measurements.

Use **Tree crown outlines** to see the mapped crowns overlapping the lot, including
those with centres outside it. **Sun and shadows** lets you change the sun's
bearing and elevation. Select **Clay** to see the building's shadow without
the shadows in the photo. This is an illustrative preview for a single building.

### 5. Realtime generation (no pre-build required)

For areas without pre-built MBTiles, run the generation sidecar and point the Go
service at it. On cache and MBTiles misses the Go tile server proxies to the
sidecar, caches the result in its in-memory LRU, and serves it with
`X-Tile-Generated: ai`. Empty results are cached too, so empty areas are only
generated once. Generated tiles can optionally be persisted back into an
MBTiles archive for future runs. Tree canopy extraction is on by default
(`--no-trees` to disable); it requires `--heights`.

```bash
# Terminal 1: generation sidecar (models load once; LRU + neighbor prefetch)
scripts/ml/.venv/bin/python -m scripts.ml.server --port 8090 --heights

# Terminal 2: Go microservice with realtime fallback
./bin/geoserver -port 8085 -db data/australia_geo.db \
  -tiles data/australia_tiles.mbtiles \
  -tile-generator-url http://localhost:8090
```

Or via environment: `TILE_GENERATOR_URL`, `TILE_GENERATOR_TIMEOUT` (default 120s).

Realtime tuning:

| Flag | Effect |
| :--- | :--- |
| `--imagery-offset 1` (default) | 2.8s/tile at z16; use `2` for higher-fidelity footprints (~4x windows) |
| `--concurrency 2` | Parallel tile generations (CPU-bound; 2–4 typical) |
| `--no-prefetch` | Disable neighbor tile warming after each generation |
| `--no-trees` | Disable canopy extraction (trees are on by default) |
| `--persist-mbtiles PATH` | Write generated tiles into an MBTiles archive |
| `--seg-stride`, `--threshold`, `--min-area-m2` | Quality/latency trade-offs |

Observe generation with `curl localhost:8085/tiles/stats` (cache hit ratio plus
`generator` request/found/empty/failure counters).

---

## 🛠️ Protobuf & Buf Workflow

Buf v2 manages the services under [proto](proto). Edit the [property service](proto/property/v1/property.proto)
to change its Connect RPCs, HTTP routes, validation rules and OpenAPI annotations.
The [Connect OpenAPI plugin](https://github.com/connectrpc/protoc-gen-connect-openapi)
in [buf.gen.yaml](buf.gen.yaml) generates the property API document. All generators
run locally. [Go tools](tools/protobuf/go.mod) and [pnpm](package.json) pin their
versions. The other services keep their own Connect clients and stay outside
this catalogue.

```bash
task generate             # Regenerate every service
task generate:properties  # Regenerate only the property service and catalogue
task check:properties     # Compare fresh outputs with the working tree and test the handlers
```

Keep the generated Go bindings in `gen/go`, TypeScript clients in `src/gen`,
[embedded OpenAPI document](internal/property/openapi.json) and
[catalogue snapshot](src/gen/property/v1/catalog.json) together.
Explorer and MCP use the same catalogue returned by `PropertyService.GetCatalog`.

---

### Quality gate and build-time tile stats

Every build embeds `quality_json` in the archive metadata: per-tile building and
tree counts plus average area/height, so sparse or empty tiles are visible at a
glance (the demo bbox currently reports none below the sparse threshold).
`task perf` includes tile stats plus sparse-tile warnings, and
`task verify:quality` runs a CI-style gate over the latest perf/isolation
reports (defaults: average quality >= 97, C <= 3, D = 0, mostly-inside trees
<= 8, canopy-over-roof records <= 25, tree/tree overlaps <= 30). All checks
pass on the demo bbox. `task review:corrections` renders a contact sheet of
CRM-corrected addresses — it caught a bad early test correction over vegetation
(address 25902), which was deleted; corrections get reviewed too.

### Per-address quality measure

Every record carries an explainable quality score (0-100, grades A-D) with
reason flags: `canopy-light/moderate/obstructed`, `multi-canopy`, `crm-corrected`,
`point-inside-large`, `distant-address-point`/`far-address-point`, `clamped-eave`,
`tiny-footprint`, `large-for-house`, `small-for-kind`. Tiny single-address
footprints are classified as `outbuilding` rather than a dwelling.
`task perf` aggregates coverage, grade distribution, isolation and structural
metrics into `data/reviews/performance.json` and renders a worst-cases contact
sheet (`data/reviews/performance-sheet.png`); MCP exposes `performance_report`
and `review_queue` (worst-quality addresses first) so an agent can triage
without opening the map. Current demo bbox: 665 records, average quality 99.2,
grades A 664 / B 1 / C 0, coverage 0.534 (units share buildings).

### Roof meshes: cleaning and the TU Delft roofline port

Blobby detector rings produced jagged multi-gable meshes; `buildRoofSections`
now applies Douglas-Peucker simplification (studio: 1 m, min section 20 m2) and
falls back to a single fitted rectangle when decomposition yields too many
sections, so the studio renders one clean roof plane instead of spikes (the
trade-off is a roof that can overhang a concave wall outline).

`scripts/ml/rooflines.py` is a Python port of the TU Delft
Roofline-extraction-from-orthophotos pipeline (Gao et al. 2023): OpenCV LSD
line detection -> mean-shift regularization of segment angles and ordinates ->
ray propagation (each segment extends to its k-th intersection, clipped to the
footprint) -> planar partition of the footprint (shapely arrangement) ->
sliver coalescing -> per-face depth plane fits -> physical-scale coplanar
grouping -> plane reconciliation (shared vertices get one height, each part is
re-fitted to them, the footprint boundary is pinned to the eave) -> rooflines
between plane groups and triangulated per-plane LoD2 surfaces. `task rooflines
CLI_ARGS="--address-id 29790"` writes the partition debug render and a shaded
mesh preview; the `rooflines` MCP tool returns both. Measured on 27 Cambridge
(299 m2): 21 LSD segments -> 12 planar parts with reconciled pitches 10-47
degrees, 12 rooflines, ~full coverage (the 19-27 Cambridge blob renders as one
continuous multi-plane surface). Inputs follow the paper's split: rooflines come from the image
(`ortho.py` medians Google + ESRI imagery for cleaner edges), while
`pointcloud.py` unprojects the depth model into a dense cloud and uses it only
to estimate each part's height plane (robust metre-space least squares, MAD
inlier gating). `silhouette.py` snaps rings to image edges and flags merged
blobs via height drops for review. Gaps that remain: their kinetic event
scheduler (we use the k=1 stop rule) and a true photogrammetric cloud from
oblique imagery (ours is monocular, anchored between the record eave/ridge).

Applied to the records: `task addresses CLI_ARGS="--rooflines"` runs the
extraction per address (6 worker processes, ~10 min for the demo bbox) and
attaches a compact `rooflines` payload (part rings + per-vertex heights +
rooflines, ~1.3 KB/record; all 665 records, 4,847 planes, median pitch 16
degrees). The Deep 3D Studio renders the per-plane mesh for any address with a
partition. On the map it is opt-in (Map Enhancements -> "Rooflines
(experimental)"): making it the default exposed blobby detector rings and hid
the MapLibre prisms, which read as worse bounding boxes, so the map default
stays as before (tile prisms + detector meshes, `RealRoofLayer` only replacing
CRM-corrected footprints).

### Record suppression and slope-aware studio pads

- Confirmed false positives are suppressed via CRM address metadata
  (`status = "suppressed"`); `task addresses` excludes them from records
  (`--include-suppressed` keeps them for debugging). Four false positives
  (verge/leaf-litter patches) were suppressed: coverage 669 -> 665, average
  quality 99.1 -> 99.2, B-grade flags 5 -> 1.
- The studio carves a pad that follows the terrain slope, seats the roof mesh
  at the lowest ground point under the footprint, and sizes the wall skirt from
  the measured ground relief (plus 1 m), so buildings no longer float or clip
  on sloped sites.

### Human boundary editing and the training reference

The CRM panel's Boundaries list has an edit (pencil) action: vertices appear as
draggable handles, clicking an edge inserts a vertex, right-click removes one,
Enter saves and Escape cancels (map zooms to the feature on entry). Saved edits
go through the CRM API with the editor's key and authorship. `task
training:export` writes `data/training/corrections.jsonl` pairing each
correction with the extracted footprint it replaced (captured before the
override) plus context and authorship; the MCP `list_corrections` tool exposes
the same list. Latest examples: 27 Cambridge Road (extracted false positive 325.6 m2 ->
corrected 299.0 m2) and 30 Highland Crescent units (merged carport/garden
blob, canopy carved 136.8 -> 121.6 m2) via `scripts/ml/carve_canopies.py`.
Known gap: records can be overridden but not suppressed, so confirmed
false positives (e.g. 241 Hull Road patches in a road verge) stay B-grade
flags until suppression is added.

### Corrected roofs and terrain in the 3D views

- The map's `RealRoofLayer` now consumes `/address-roofs.json`: CRM-corrected
  records render their corrected roof and the stale extracted footprint they
  replaced (recorded as `suppressed_centroid`) is skipped, so corrections are
  visible on the map, not just in review renders. A headless hook
  (`window.__addrMap`) plus `scripts/map-shot.mjs` allow deterministic shots.
- The studio models real terrain: the ML generator exposes
  `GET /depth/{z}/{x}/{y}.json` (relative depth relief, 65x65), proxied by
  `/api/depth`; the studio samples it, blurs it to the low-frequency ground,
  carves the footprint flat at the local ground level, seats the roof mesh on
  it (walls get a skirt), and reports `Ground Level` in the metrics panel.
  The base imagery/depth zoom is z17 so the whole property and its gradient
  fit the frame.

### Isolation quality (roofs vs trees/obstacles)

Every record now carries isolation metrics from the tree layer:
`canopy_over_roof_m2`, `canopy_over_roof_share`, `overlapping_trees`, and an
`isolation` grade (`clean` < 2% canopy, `light` < 10%, `moderate` < 25%,
`obstructed` >= 25%). `task isolation` writes `data/reviews/isolation.json`
plus a diagnostic map (grey buildings, teal canopies, red conflicts) and the
MCP `isolation_report` / CLI tooling surface the worst addresses. Current
demo-bbox state: 653 clean / 11 light / 5 moderate / 0 obstructed records,
262/670 canopies touching a building, 5 trees mostly inside one, 19 tree/tree
overlap pairs.

Cross-tile conflicts are resolved after the build by
`scripts/ml/refine_conflicts.py` (auto-run by `tiles --trees`, also `task
refine`): canopies >=60% inside a building are subtracted from it, never
dropping a building below 25% of its area, and the tool verifies its own
re-encode round-trip (encoder/decoder y conventions differ; see
`wgs84_to_mvt_local`). Measured: mostly-inside trees 11 -> 5, records with
canopy over roof 13 -> 9, zero coverage lost. The per-tile
`--carve-contained-trees` remains opt-in and off by default (it lost 6
legitimate buildings; superseded by the global refinement).

### Duplicate footprints

Both the pipeline and `load_buildings` run `dedupe_footprints` (prefers
structured roofs, then larger area; drops IoU > 0.3 overlaps and > 0.8
containment). Measured on the demo bbox: 2,610 → 2,519 buildings, 50 → 0
overlapping pairs, 81 → 11 nested centroids, 13 records materially improved,
zero address coverage lost.

### Closing the review loop

`scripts/ml/addresses.py` applies CRM roof corrections when regenerating records
(`--apply-crm`, on by default): overrides stored via the CRM API replace the
record's ring/centroid/area and set `boundary_source: "crm"`. The flow is:
render review images → correct the boundary (map draw mode or CRM API) →
`task addresses` → re-render and confirm.

Two measured negative results from the 2026-09 loop: dropping detections with
vegetation overlap >0.7 (`--max-building-vegetation`) removes 85 records and
does not catch the known false positives (they score 0.26–0.35); a clamped
minimum eave (`<=2.5 m`) flags 16% of records including many real dwellings.
Both remain available as review aids but are not defaults.

## 🔎 Per-Address Review (CLI + MCP)

`scripts/ml/address_review.py` resolves an address and gathers its extracted
record, CRM state, tile context, and renders:

- `data/reviews/<address_id>/site.png` — satellite imagery with the extracted
  roof (red), canopies (teal), CRM overrides (orange/green/blue), neighbouring
  footprints (grey), address pin, and scale bar
- `data/reviews/<address_id>/3d.png` — the Deep 3D Studio view of the extracted
  roof mesh (via the `/map?lat=&lon=&studio=1` deep link and `scripts/studio-shot.mjs`)
- `metadata.json` — the full record + CRM metadata/overrides/POIs

```bash
task review:address -- --address "27 CAMBRIDGE ROAD"
task review:address -- --lat -37.79044 --lon 145.31252
```

The same capabilities are exposed over MCP (stdio) as the `addr-review` server
(`scripts/ml/mcp_server.py`, configured in `.opencode/opencode.json`):
`search_addresses`, `address_metadata`, `site_image`, `image_3d` — each image
tool returns the PNG content plus its saved path. Restart opencode after config
changes to load the server.

The server uses [OpenAI MCP Extensions](https://github.com/openai/mcp-extensions)
for composer mentions and an **Address reviews** sidebar/thread view. Search
addresses or saved scenes in the mention picker; references resolve through
`resources/read` at `addr://addresses/{address_id}` and `addr://scenes/{scene_id}`.
The embedded view searches the same catalogue, shows saved model records, and
adds selected references to the composer. These reads never run inference or
change annotations, approvals, or training labels. Existing tools remain usable
by standard MCP clients.

Install the Python dependency with `task setup:ml`, then build the embedded app
with `pnpm build:mcp` (after `pnpm install`). Reconnect the MCP client to discover
the new tools and UI entrypoints. Clients need support for the corresponding
extensions to display the mention picker and sidebar view. The authenticated
Fieldwork annotation MCP endpoint also exposes project/item mentions and JSON
resources; see [the MCP integration guide](docs/mcp-extensions.md).

### Roof-box proposals (drawn feedback)

When a roof is still wrong, draw the fix instead of describing it: open
**Address CRM** for the address and click **Propose box**, then
press-drag-release a rectangle over the true roof (live area readout; Esc
cancels). It saves as a CRM OBJECT feature labelled `roof-box proposal`
— visible dashed-magenta on the map and in site reviews — without touching
the committed extraction. The agent side measures it:

```bash
scripts/ml/.venv/bin/python -m scripts.ml.proposal show --address "27 CAMBRIDGE ROAD"
# areas, IoU vs the record ring, centroid shift, adopt/adjust/reject verdict

CRM_TOKEN=<key-with-crm.roof.write> scripts/ml/.venv/bin/python -m scripts.ml.proposal apply --address-id 29790
# (CRM_TOKEN optional on local -crm-noauth servers)
task addresses   # regenerate the record from the promoted ring, then re-render
```
The MCP `proposal_feedback` tool returns the same verdicts (`site_image`
shows the magenta box). Headless check:
`node scripts/box-draw-test.mjs` asserts local-dev auto-auth plus a 4-corner
`window.__addrProposal` with no page errors.

## 🏢 Per-Address CRM & RBAC

The Go service exposes `crm.v1.CrmService` for editing per-address records:
metadata (status, owner, tags, notes), boundary overrides (roof / tree /
object) and POIs. Every RPC requires a bearer API key whose scopes are derived
from roles:

| role | scopes |
| --- | --- |
| `viewer` | `crm.read` |
| `editor` | read + `crm.address.write`, `crm.roof.write`, `crm.tree.write`, `crm.object.write`, `crm.poi.write` |
| `admin` | all of the above + `crm.users.read`, `crm.admin` |

Keys may further restrict a principal (e.g. a contractor key with only
`crm.roof.write` + `crm.read`). The interceptor fails closed: unknown
procedures and missing scopes are rejected, and feature writes check the scope
for the specific kind. Keys are stored as SHA-256 hashes; the secret is shown
once at creation.

```bash
task crm:user -- --name alice --roles editor     # create a user
task crm:key  -- --user alice --label laptop     # mint a key (printed once)
task crm:list                                    # users + key prefixes
task crm:key  -- --user alice --scopes crm.read,crm.roof.write   # restricted key
```

Local development needs no keys: `task start` runs the Go service with
`-crm-noauth`, so Address CRM signs in as local admin automatically (edits are
audited as `local`). Keys above are for deployments or for exercising RBAC
locally — restart the server without the flag to require them again.

Open **Address CRM** from the address card. Sign in under **CRM access** if
required. Use the shortcuts to reach the address details, boundaries or places.
To draw, place points on the map, then select the first point or **Finish** to
save. Backspace removes the last point and Escape cancels the drawing.

The pencil opens a boundary on the aerial. Choose the building part or interior
gap, then drag or nudge individual points. You can switch to the street map,
undo or redo, and retry a failed save with the draft still open. Overrides are
stored in `crm_features` in SQLite. The tile archive stays unchanged.

## 🧪 Testing the Go Microservice

`task test` runs all suites: Go unit/integration tests, the Python ML pipeline
tests (`scripts/ml/tests`, including per-address association/classification),
and `tsc`. `task lint` runs `go vet`, ESLint, and ruff.

End-to-end UI verification runs the production bundle in headless Chrome,
switches to satellite, waits for vector tiles, opens the Deep 3D Studio, and
fails on page errors or missing tile requests:

```bash
task verify:ui                 # screenshots written to /tmp/addr-verify
APP_URL=http://localhost:3008 CHROME_PATH="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" node scripts/verify-map.mjs
```

Tests adhere to `skunkworq-skills/go-best-practices` using Go 1.27 `t.Attr` structured attributes:

```bash
go test -v ./...
```

Output:
```
=== RUN   TestHaversineDistance
=== ATTR  TestHaversineDistance tier unit
=== ATTR  TestHaversineDistance component spatial
--- PASS: TestHaversineDistance (0.00s)
=== RUN   TestStoreQueries
=== ATTR  TestStoreQueries tier integration
=== ATTR  TestStoreQueries db sqlite
--- PASS: TestStoreQueries (0.02s)
```

---

## 🔌 Connect RPC Endpoints

All endpoints support standard Connect, gRPC, and JSON over HTTP POST:

### 1. Reverse Geocode (GPS $\to$ POI & Address)
```bash
curl -s -X POST http://localhost:8085/geo.v1.GeoService/ReverseGeocode \
  -H "Content-Type: application/json" \
  -d '{"latitude": -33.8848, "longitude": 151.1960}'
```
*Response in ~1.3 ms:*
```json
{
  "query": { "latitude": -33.8848, "longitude": 151.196 },
  "matchType": "poi_and_address",
  "place": {
    "name": "Zigi's Wine Bar",
    "category": "wine_bar",
    "addressText": "8 Shepherd St",
    "distanceMeters": 7.1
  },
  "address": {
    "fullAddress": "202-206 BROADWAY, Chippendale NSW 2008",
    "distanceMeters": 86.9
  },
  "executionTimeMs": 1.29
}
```

### 2. Elastic Autocomplete & Typo-Tolerant Search
Full-text search features bidirectional Australian street abbreviation expansion (e.g., `rd` $\leftrightarrow$ `road`, `st` $\leftrightarrow$ `street`) and Damerau-Levenshtein edit-distance typo tolerance:

```bash
# Exact street match
curl -s -X POST http://localhost:8085/geo.v1.GeoService/Search \
  -H "Content-Type: application/json" \
  -d '{"query": "27 cambridge road", "limit": 1}'

# Abbreviation match (rd -> road)
curl -s -X POST http://localhost:8085/geo.v1.GeoService/Search \
  -H "Content-Type: application/json" \
  -d '{"query": "27 cambridge rd", "limit": 1}'

# Typo tolerance (transposition "cambrdige" -> "cambridge")
curl -s -X POST http://localhost:8085/geo.v1.GeoService/Search \
  -H "Content-Type: application/json" \
  -d '{"query": "27 cambrdige road", "limit": 1}'

# Prefix autocomplete as you type
curl -s -X POST http://localhost:8085/geo.v1.GeoService/Search \
  -H "Content-Type: application/json" \
  -d '{"query": "27 camb", "limit": 1}'
```

All 4 queries accurately resolve to `27 CAMBRIDGE ROAD, Mooroolbark VIC 3138` with top ranking score.

### 3. Database Statistics
```bash
curl -s -X POST http://localhost:8085/geo.v1.GeoService/GetStats \
  -H "Content-Type: application/json" \
  -d '{}'
```

---

## 📊 Benchmarks & Performance Evaluations

Benchmarks were conducted on an Apple Silicon M5 Max with Go 1.27 using the new `b.Loop()` iterator API (`go test -bench=. -benchmem -benchtime=2s`).

### 1. Lookup Latency & Memory Evolution

| Benchmark Scenario | Baseline (Mutex + Ad-hoc Queries) | Optimized (HashTrieMap `sync.Map` + Prepared Stmts + Proto Cache) | Latency Improvement | Allocation Reduction |
| :--- | :--- | :--- | :--- | :--- |
| **Store Hot ReverseGeocode** | `156,200 ns/op` (101 KB) | **`57.6 ns/op`** (240 B) | **2,711x faster** | 3,013 $\to$ 1 alloc (**99.97%**) |
| **Store Parallel ReverseGeocode** | `31,400 ns/op` (Lock contention) | **`18.4 ns/op`** (Zero lock overhead) | **1,706x faster** | Contention eliminated |
| **Service Hot ReverseGeocode** | `1,215 ns/op` (3,672 B) | **`262.8 ns/op`** (264 B) | **4.6x faster** | 30 $\to$ 3 allocs (**90%**) |
| **Service Parallel ReverseGeocode** | `757.7 ns/op` (1,650 B) | **`206.2 ns/op`** (264 B) | **3.7x faster** | 13 $\to$ 3 allocs (**77%**) |
| **Service Cold ReverseGeocode (DB)** | `156,000 ns/op` | **`134,140 ns/op`** (Prepared R*Tree) | **14% faster** | SQL parsing bypassed |
| **End-to-End HTTP Roundtrip** | `27,064 ns/op` (24,249 B) | **`20,800 B/op`** (225 allocs) | Scalable HTTP/2 pipeline | 252 $\to$ 225 allocs |

### 2. Key Profiling Discoveries & Architectural Optimizations

1. **`sync.Map` vs `sync.RWMutex` in Go 1.24+**:
   - In Go 1.24+, `sync.Map` is rebuilt on a concurrent **HashTrieMap** providing lock-free reads and segmented shard-level writes without write-amplification or dirty-map promotions.
   - For spatial coordinate caching (quantized 64-bit integer grid keys), `sync.Map` outperforms `sync.RWMutex` under multi-core parallel workloads by **1,700x**, dropping parallel lookups to **18.4 ns**.
2. **SQLite Virtual Memory (`mmap_size`)**:
   - `pprof` analysis revealed that 54% of CPU execution during uncached spatial queries was consumed by Darwin `fcntl` advisory locks and `syscall.rawsyscalln` reads.
   - Enabling `_pragma=mmap_size(268435456)&_pragma=query_only(1)` maps the database directly into virtual memory pages, eliminating read syscalls.
3. **Prepared Statements on Spatial R\*Tree & FTS5**:
   - Preparing `placesStmt`, `addrsStmt`, `placesFts`, and `addrsFts` at startup eliminates repeated query parsing and SQLite VDBE bytecode compilation per request.
4. **Service-Level Protobuf Response Caching**:
   - Connect-Go handlers previously reconstructed nested `*geov1.Place` and `*geov1.Address` structs on every request (30 allocations per hot hit).
   - By caching pre-built `*geov1.ReverseGeocodeResponse` pointers in a bounded service `sync.Map` keyed by `(cell uint64, radius uint32)`, hot hits perform a shallow copy and only instantiate the exact query coordinate (reduced from 30 allocs to 3 allocs, 262.8 ns).
5. **Exact Slice Pre-Allocation**:
   - Replaced dynamic `append()` on empty slices with `make([]*geov1.Place, len(places))` across `ReverseGeocode`, `Search`, `GetNearby`, and `GetStats`, preventing slice header relocations.


### Training boundary review

Open `/reviews` to manage captured roofs, CRM corrections and the benchmark cohort. Review the outline against imagery, flag boundary/ridge/vegetation issues, and save feedback before approving a reference. `task verify:reviews` checks the workspace and feedback API; `task training:export` produces geometry-paired audit data with explicit training eligibility and boundary metrics. See [the review workflow and validation notes](docs/roof-training-review.md) for provenance rules, model limitations and local port configuration.

### Scene object review

Open `/scenes` for swipe review, editable object outlines, roof apex feedback,
layer comparisons, grouping and estimated 3D previews. Filter by class, status or
search and use **Next image** to continue the same review across captures. Links
retain the selected object; progress separates unresolved work from confirmed
and rejected detections. **Groups** supports selecting related objects across
layers, renaming or removing groups, and inspecting their members together in
3D. Group changes preserve outline approvals and physical parent relationships.
`task scene:extract`
proposes objects from captured address images or geographic bounds. Use
**Review scene area** on the main map, or `/scenes/new`, to capture a 10–250 metre
area for detection and annotation. `task scene:training` exports
reviewed class/outline labels. See [scene review](docs/scene-review.md) for the
workflow, provenance rules, verification and remaining modelling work.
The training screen compares saved estimates with checked layers by class and
split. `task scene:evaluate` prints the same baseline; dataset exports retain
the report as `evaluation.json`. These checks quantify outline/detection errors
against reviewed imagery and do not measure 3D accuracy or train new weights.

For neighbourhood expansion, `task scene:house-batch` freezes the current
reference and extracts additional address captures without replacing existing
reviews. Add `--self-review --repair` to independently check the new roofs and
try bounded surface repairs. `task scene:self-review` can audit an existing
batch or selected scenes, producing a linked defect queue with preserved inputs
and candidate comparisons. See [roof self-review](docs/roof-self-review.md) for
commands, repair gates and the distinction between model checks and training labels.

### Fieldwork annotation workspace

Run `task fieldwork:local` to start the [property queue](http://127.0.0.1:3094/annotations?properties=1),
the property API and addr on loopback. Follow the [property data guide](docs/annotation/property-data.md)
to record assignments, observations and dated corrections across the 17 dimensions.
The [property record](docs/design/property-api.md#read-maintained-property-data) keeps the source
and any explicitly shared, approved check side by side. Use [Data quality](http://127.0.0.1:3094/annotations?properties=1&quality=1)
to inspect cross-register matches and gaps. Review the aerial and model before
[applying a correction](docs/annotation/property-data.md#check-a-roof-apply-a-correction-and-roll-it-back).
[Model accuracy](http://127.0.0.1:3094/annotations?properties=1&benchmark=1)
compares two releases against the same independent field measurements.
[Team workspaces](deploy/annotation/SHARED-WORKSPACES.md) use a separate authenticated service.

[Fieldwork](https://fieldwork-annotations.ben-ebsworth.workers.dev) is the general
image and global map annotation workspace, deployed to Cloudflare with Neon
PostgreSQL. It shares a Go/Connect API across the mobile React editor, CLI and
revision-checked MCP read/write tools. Mooroolbark is loaded with its source
imagery, saved reviews and analysis. See the [handover](docs/annotation/handover.md)
for login and final validation, the [sync guide](docs/annotation/sync.md) for
resumable uploads and incremental feedback retrieval, and the
[parity report](docs/annotation/mooroolbark-parity.md) for verification evidence.

Select a mark and use **Focus** to fit it in the canvas or **Isolate** to hide
other marks. Toggle **Marks** to compare with the source image. In the image
editor, hold Space to pan while drawing. Finish a polygon with Enter or by
selecting its first point. Drag a midpoint to add a vertex, or Shift-drag to
move the edge. Select a vertex to edit its coordinates, nudge it with the arrow
keys or remove it with Backspace. From a focused vertex, Page Up and Page Down
move between points. Home and End jump to the first and last points. Tab moves
to the next midpoint when visible, then to the point editor. Escape cancels a
drag. Save with Ctrl/Cmd+S.

On a phone, expand the canvas from the item header. Use two fingers to zoom
and pan the image without changing a mark. Open the inspector for
labels, review notes and item navigation. Original predictions and preserved
revisions remain read-only. Human decisions and agent assessments are separate.

The [research guide](docs/roof-model-loops/README.md) covers the Melbourne
benchmark, proposed 600-site sample, archived inputs, replay commands and the
last recorded model decision.

Scene reviewers can compare the saved ridge and valley drawing with an optical
proposal on the original aerial. The repeatable checks cover the Cambridge model
house, the saved roof inventory and five building uses. [Coverage, measured
accuracy and the independent Fieldwork check](docs/roof-model-loops/README.md#roof-network-review).
