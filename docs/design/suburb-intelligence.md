# Australian suburb and property discovery

Buyers can follow [Australia](http://127.0.0.1:3008/suburbs) → [Victoria](http://127.0.0.1:3008/suburbs/vic) → [Mooroolbark](http://127.0.0.1:3008/suburbs/vic/mooroolbark) → [Cambridge Road](http://127.0.0.1:3008/suburbs/vic/mooroolbark?street=CAMBRIDGE+ROAD#properties) → [27 Cambridge Road](http://127.0.0.1:3008/reports/32db808e-1bd3-454c-a020-8512ee05b6e5). Choose **Inspect in 3D** for the roof, **Save property** for a browser-local shortlist or **Download** for an offline HTML report. [Saved](http://127.0.0.1:3008/reports) compares two to four properties.

Developers can open **Screen development sites** from a supported suburb or street, combine filters, inspect the adjacent parcels, and follow **Site design** to test setbacks, exclusions, a proposed footprint, height, shadows, water and a cost scenario. These are screening estimates. Check the title, access, survey, utility records, planning scheme and relevant authorities before relying on a proposal.

Use **Discuss** on any of these pages to [start a thread or find local discussions](community.md). Posts are public contributions. They stay separate from the evidence, downloaded reports and private Fieldwork records.

## Coverage in the 15 December 2026 local release

| Evidence | Included | Interpretation |
| --- | ---: | --- |
| ABS 2021 geographic Suburbs and Localities (SALs) | 15,329 | NSW 4,542, VIC 2,944, QLD 3,233, SA 1,696, WA 1,699, TAS 776, NT 303, ACT 136 |
| 2021 Census | 15,329 | 14,669 household incomes and 12,508 weekly rents. Missing readings stay unknown. |
| Amenities, connectivity, elevation and hazards | 15,329 records each | 15,307 elevation medians, 4,617 flood planning shares and 14,552 bushfire shares. Source coverage and definitions vary. |
| Planning or heritage records | 13,324 | 10,091 numeric zoning coverage readings. See the individual scheme, source, control and vintage. |
| Councils | 566 | The profile shows the dominant council and its share. 541 website references are installed. |
| Official house medians | 25,599 periods in 1,192 SALs | 9,125 Victorian annual observations and 16,474 South Australian quarterly observations. |
| Listing indicators | 247 SALs | Observed for-sale counts of at least three, dated to the extract. Coverage is partial. |
| Address records | 42,531 in 19 SALs | 32,179 local records and 10,352 active numbered Vicmap entries. Deduplicating 3,775 verified pairs leaves 38,756 addresses with 23,414 distinct mapped parcels. |
| District site screening | 9,917 sites | Mooroolbark, SAL 21755. A request for a different district fails with HTTP 422. |
| Authorised comparable transactions | 0 | No property estimate or real-world accuracy result is available in this release. |

The 19 SALs are Balmain East, Chippendale, Pyrmont and Ultimo in NSW, and Croydon, Docklands, Donvale, Heathmont, Kilsyth, Melbourne, Mitcham, Mooroolbark, Ringwood, Ringwood North, Southbank, Vermont, Vermont South, Wantirna and West Melbourne in Victoria. Even a locality with an installed register can be sparse. Balmain East has one address. Mooroolbark has 11,011. The site register and combined register cover different populations.

## Inputs and reuse

The app and property service read an independent SQLite release. Neither runtime contacts Shorted. The importer reads the sibling checkout's `web/public/geo` files and `services/house-price-collector/data`, the two addr property registers, the address database and the optional Melbourne heat layer. [Source credits and allowed fields](../../scripts/suburbs/evidence.py) are stored alongside the release, including input hashes, provider, licence, vintage and record count. Keep the credits with exports. Check individual source terms before distribution.

- The [ABS ASGS allocation workbooks](https://www.abs.gov.au/statistics/standards/australian-statistical-geography-standard-asgs/edition-3-july-2021-june-2026/access-and-downloads/allocation-files) join 368,286 Mesh Blocks to SALs and Postal Areas. A locality can have several [approximate postcodes](https://www.abs.gov.au/statistics/standards/australian-statistical-geography-standard-asgs/edition-3-july-2021-june-2026/non-abs-structures/postal-areas). Confirm delivery details with Australia Post. Keep leading zeroes.
- The [ABS digital boundary files](https://www.abs.gov.au/statistics/standards/australian-statistical-geography-standard-asgs/edition-3-july-2021-june-2026/access-and-downloads/digital-boundary-files) provide SAL 2021 GDA2020 polygons and official areas. Full polygons check register pins. Display copies are simplified in degrees, with tolerance reported in the profile. State topologies supply neighbours and map previews. 223 previews that failed geometry checks use simplified ABS replacements. These display boundaries are unsuitable for survey work.
- The [SQL projection](../../scripts/suburbs/official.sql) and [independent import checks](../../scripts/suburbs/sources.py) accept selected 2021 Census and SEIFA fields, licensed house medians and the aggregate listing count. Sixteen non-spatial Census codes are excluded. There are 464 Victorian and 43 South Australian observations without a SAL link, spanning 47 market regions. They remain outside the profiles. No name-based price matching occurs.
- [Victorian house medians](https://discover.data.vic.gov.au/dataset/victorian-property-sales-report-median-house-by-suburb-time-series) use annual observations, latest December 2025. [Metropolitan Adelaide sales](https://data.sa.gov.au/data/dataset/metro-median-house-sales) use quarters, latest September 2026. An individual series can end earlier. Growth compares the exact same period a year earlier. Gaps stay blank. Compare dates, frequencies and preliminary flags before drawing conclusions.
- NSW sale prices are excluded. The [publisher’s PSI terms](https://www.nsw.gov.au/housing-and-construction/land-values-nsw/how-to-find-property-sales-information) restrict commercial use and derivatives despite the conflicting database tag. Raw portal valuations, sale histories, asking prices, listing details and identifiers are outside the projection. Suburb medians never supply individual sales or valuations.
- Enter a state or territory name or abbreviation to open that area. Search a locality by name, alias or approximate postcode. Both `3138 Mooroolbark` and `Mooroolbark 3138` lead to SAL 21755. Within-state slug collisions receive the SAL suffix. Neighbourhood comparisons use shared topology edges. Similar localities must have complete measurements in the same state. Distance is the sum of squared differences in log(1 + population), weekly household income divided by 1,000, and amenity score divided by 100.
- The [installed link resolver](../../src/lib/records/links.ts) determines whether an address pair can be merged. A street name, a nearby pin or a shared lot is insufficient evidence. Both UUIDs still resolve. An individual pin can represent hundreds of units. When selecting one from the map, choose the unit in the list. At high zoom, the map loads outlines for parcels with matching visible pins, up to 500 at a time. The selected outline loads independently.

## Build, verify and release locally

Use the repository's Node version, pnpm packages, Go toolchain, Task and Python environment. Install `scripts/ml/requirements-dev.txt` in the project virtual environment. The importer uses Shapely and pyshp. The full repository tests also exercise optional [local training dependencies](../../scripts/ml/training/requirements-local.txt). Keep the public source cache separate from Fieldwork and private transaction files.

```sh
# Rebuild the input cache. Download once, then omit --download for offline runs.
task suburbs -- prepare --download

# Choose one source of the allowlisted JSON Lines projection.
task suburbs -- export --file /path/to/official.jsonl
# When authorised, read it through the sibling project's guarded read-only command.
task suburbs -- export

# Build without switching readers, inspect the returned hash and manifest, then activate.
version=$(task -s suburbs -- stage | jq -er .version)
cat "data/suburbs/releases/$version.json"
task suburbs -- verify --version "$version"
task suburbs -- activate --version "$version"
task suburbs -- verify
```

The example uses `jq` to read the 64-character digest printed by **stage**. Inspect the manifest and compare its counts with the preceding release before activating. The `--shorted`, `--register`, `--geo` and `--directory` options override the default paths. `ADDR_SUBURBS_DIR` selects the same release directory for the CLI, Next and the property worker. Mount it at runtime. The default is `data/suburbs`. The raw cache in `sources/` is only required by the builder. Regenerate it after a change to the topology inputs or geometry decoder.

`task suburbs -- refresh` stages and activates from the inputs already on disk. Refresh the export first when new observations are needed. A single writer builds a temporary file, checks SQLite integrity and foreign keys, reconciles coverage, verifies the geographic indexes and map chunks, checks the reference suburb and hashes the finished database. Switching `current.json` is atomic. Readers open the active file read-only, and reject an obsolete version with 422. Restart that selection without its previous offset, cursor or version.

A candidate cannot lose an installed SAL. The release guard rejects more than 2% loss in tracked counts or individual register coverage, a missing previously installed market source or an older market vintage. A failed import leaves the active release usable. To recover, keep the previous release and run

```sh
task suburbs -- rollback
task suburbs -- verify
```

Rollback validates the previous file and switches the pointer back. It does not require Shorted, the inputs or a server restart. `task suburbs:recovery` exercises rejected input, incomplete refresh, digest failure, coverage loss, switch and rollback in a temporary directory. It requires two installed versions. Pass a second staged hash after `--` if there is no previous pointer.

For local verification, rebuild the property reader with the Go service and the frontend. Use `task dev` for the integrated app or the [standalone API instructions](property-api.md#first-read). Use a fresh production build on a separate local port for browser acceptance. Keep unverified utility and flood-study data disabled unless the installation has permission to use those layers.

```sh
task check:properties
task test
task lint
task verify:ui WEB_PORT=3008
task verify:suburbs WEB_PORT=3008
task verify:suburbs:coverage WEB_PORT=3008
```

The coverage audit reads every summary, profile and detailed boundary, reconciles national totals and checks route uniqueness, neighbour links and individual annual changes. The suburb acceptance task targets the loopback app and its Go proxy. It walks every installed identity and all seven HTTP, Connect and MCP operations, runs a bounded mixed read load, and verifies map clicks, unit reload, return navigation, report downloads, 3D, development filters and private review on disposable data. The browser uses Chrome and a fresh profile. Set `SHOT_DIR` for local screenshots. Keep property imagery and test downloads local. The fixed regression values below describe this release and should be reviewed against the source after a refresh.

## Reference checks

1. Search `3138`, select Mooroolbark on the map, and check the 2021 population of 23,059, weekly household income of $1,994 and weekly rent of $400. The 2025 official house median is $880,000 with 2.33% growth. These values describe the suburb.
2. Choose Cambridge Road, then 27. Confirm `32db808e-1bd3-454c-a020-8512ee05b6e5` and the linked `vicmap-addr-50999467`. Look for 1,342.7 m² land, 35.2 m frontage, 9.73% slope and 27.24% canopy. Small area differences between the registers follow the source projections. The report compares properties with distinct mapped parcels within 500 m and the available suburb measurements.
3. Open the report and 3D view. Check 321.5 m² plan area, 377.6 m² roof surface and 11 faces. The corrected roof has a 4.8 m peak, 2.7 m eaves, 31.6° mean pitch and recorded gabled form and terracotta material. Review the captured images, seasonal light, service areas including Yarra Valley Water, GRZ1, DDO8 and the flood layer. Zero mapped flood-planning overlap does not establish safety. Check the stated reason for missing comparables.
4. Return through the suburb link. Street, property search, exact UUID, map position and prior national filters survive. Check [Docklands](http://127.0.0.1:3008/suburbs/vic/docklands?street=HARBOUR+ESPLANADE&q=1309#properties) with Unit 1309 at 241 Harbour Esplanade. It shares a pin with 539 other addresses. Also test [Richmond](http://127.0.0.1:3008/suburbs?q=Richmond) and [Perth](http://127.0.0.1:3008/suburbs/wa/perth) for inter-state ambiguity and unavailable planning.
5. In Site explorer, combine 1,200–1,500 m² lot area, minimum 30 m frontage and 35 m depth, at most 10% grade and 20% building coverage, 1,000 m² remaining, 3,000 m² combined, Cambridge Road, GRZ1 and DDO8. Only 27 qualifies. One pair with 29 exceeds 3,075 m². Each pair is evaluated separately. Shared edges must match exactly for at least 2 m in total. Gaps, overlapping lots and edges with different intermediate vertices are excluded.
6. Depth is area divided by the longest named frontage. A corner candidate has at least two named roads. Remaining land subtracts only mapped footprints. Unknown measurements fail filters that require them. Cost uses footprint × storeys × construction rate, plus contingency on construction, acquisition and other entered costs. Gross proceeds equal dwelling count × sale per dwelling. Neither calculation assumes approval or infers a sale value. Keep finance, taxes and other costs in the entered assumptions.

## Optional authorised comparables

Use a separately authorised source with explicit rights to use, display and redistribute the selected evidence in addr. Check the licence before import. The matching approval file records the operator's decision and exact input hash. It cannot establish legal rights. The source check also refuses known portal and Shorted identifiers. Store both inputs outside the served tree. The accepted CSV header, in order, is

```csv
id,sal_code,uuid,label,sold_on,price,type,land_m2,building_m2,lon,lat,split
```

The approval JSON has exactly six string fields. `sha256` is the digest of the original CSV bytes, `source` names the publisher, `licence` and `attribution` contain its reuse terms and credit, `permittedUse` must equal `addr-comparable-redistribution`, and `asOf` is a non-future ISO date. Use `task suburbs -- stage --transactions "$csv" --approval "$approval"` and the same validation and activation sequence. An authorised release retains comparable labels, sale dates, prices, characteristics, sources and the resulting evidence. Review access to that release accordingly.

Each row must refer to an installed address and single parcel within the specified SAL. Supply coordinates within 25 m of the registered pin, a house, townhouse, apartment or unit classification, and positive land and building areas. Use `train` for a dated sale, `test` for an independently held-out sale, and `subject` for a valuation request without a sale date or price. A parcel can supply at most one sale across both sales sets. All test sales in a locality and dwelling type must be later than its training sales and within 90 days of the extract. Test prices remain outside the published database.

The [matcher and holdout evaluation](../../scripts/suburbs/valuation.py) use the same fixed criteria. Candidates must be from a different parcel in the same SAL and of the same type, 1–365 days earlier, within 2 km, and within 20% of each subject area. Select up to 12 nearest sales, preferring newer observations at equal distance. At least five matches are required. The proposed interval is the unadjusted median ±15%. These are initial screening assumptions, with no claim of calibrated confidence.

A range requires at least 20 tested holdout sales, at least 80% test coverage, median absolute percentage error at or below 10%, and at least 80% of tested prices inside their intervals. Recheck the evidence date on every read and withhold a range after 90 days. Comparables and failure reasons can still be inspected. [Synthetic tests](../../scripts/ml/tests/test_suburbs.py) exercise leakage, bad dates and locations, poor coverage, price errors and uncertainty. They provide no real-world accuracy claim.

## Monitoring and privacy

- The [Fieldwork suburb dashboard](../annotation/property-data.md#review-suburb-evidence) shows coverage, source vintage and the latest import outcome. `last-refresh.json` holds bounded status and duration. `history.jsonl` is the local audit trail. The Go property service records method, status and duration in milliseconds without addresses, request bodies or search terms.
- The property and map APIs have no access to the shortlist, local project budget or private suburb review notes. The shortlist and scenario inputs use browser storage. Other people sharing that browser profile can see them. Reopening comparisons asks for ordinary individual property reads. Reports omit imagery, interactive controls, scripts, private notes and project economics from the HTML download.
- An agent can append a separate assessment in Fieldwork. Only human reviewers can approve observations. Approval changes the private verification overlay. A new public snapshot still goes through the importer and release checks.
