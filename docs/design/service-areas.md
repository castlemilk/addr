# Electricity and water service areas

Open [27 Cambridge Road](/explore?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5) and choose a role in **Overview → Service areas**. The address pin lies in the AusNet distribution area, Yarra Valley Water retail area, Melbourne Water metropolitan area and Southern Rural Water rural area. These are approximate jurisdictions. A mapped area cannot confirm which services reach the building or locate any wiring, pipes or easements.

## Read the map

- Open **Service areas** in the address panel. Select one role at a time. Colour identifies the organisation, dashed lines mark published boundaries and shading stops at the edge of the local window. **View area** fits that window. **Back to pin** returns to the address at the previous tilt and bearing.
- Check **At pin**, **On edge** and **Nearby**. A nearby area appears in the same download window and misses the pin. No distance threshold is implied. Where two distributors cover a pin, both remain visible. Where neither does, the app leaves the result open.
- **Copy link** retains the selected role. **All areas as GeoJSON** includes the window, all roles and source details, even when only one role is displayed. **Hide area** clears just this overlay.
- [Check the address pin against its site](city-stormwater.md#compare-the-address-pin-with-its-site) before using service areas. At 2 Newman Road the local address point lies 263.2 m outside the site. **View Vicmap pin** opens another record and recomputes area membership at its coordinates.
- For individual assets and surveyed routes, use [Site design → Services](site-design.md#inspect-service-records-and-community-mapping). For City of Melbourne pits and pipes, see [Stormwater, parcels and roads](city-stormwater.md). For physical water features use [Vicmap Hydro](vicmap-hydro.md). The service areas do not change those layers or the runoff calculations.

| Try a pin | Result in the 14 December 2026 download |
| --- | --- |
| [4 Morack Road, Vermont](/map?address=10001&addressUuid=510152ed-3e70-4ea5-965b-9509cf382858&serviceArea=electricity) | United Energy at the pin. AusNet nearby. Switch to water retailer to see Yarra Valley Water at the pin and South East Water nearby. |
| [8 Chaim Court, Donvale](/map?address=13342&addressUuid=d87bea1b-524d-4a1c-9688-143554fcdd80&serviceArea=electricity) | No electricity match. Use **View area** to see the gap between United Energy and AusNet. |
| [43A Heads Road, Donvale](/map?address=13473&addressUuid=14ed15b6-dd55-4082-bcf5-15b83a2d1518&serviceArea=electricity) | Both electricity areas contain the pin. |
| [301 Footscray Road, Docklands](/map?address=2001&addressUuid=b865485a-4e90-4bcd-9caf-9494a9d02754&serviceArea=retail) | Greater Western Water at the pin, South East Water nearby. |
| [5–7 Macarthur Street, Ultimo](/map?address=1&addressUuid=8363bb4f-c80e-4a2e-9311-162a752bf044&serviceArea=electricity) | No coverage in the local Victorian file. The other property details still work. |

## Install and check

Run from the repository root with the Python environment and the local address registers. Only the first command refreshes the two public source files.

```sh
task map:service-areas
scripts/ml/.venv/bin/python -m scripts.ml.service_areas
task map:check-service-areas
# With the local app and property service running
task map:check-service-areas WEB_PORT=3008 -- --live
task verify:service-areas WEB_PORT=3008
```

The [importer](../../scripts/ml/service_areas.py) requests both complete EPSG:4326 layers via the [Victorian open data WFS](https://opendata.maps.vic.gov.au/geoserver/wfs?service=WFS&request=GetCapabilities&version=2.0.0). It validates the response counts, identifiers, role names and coordinates. Each version records the returned timestamps, source URLs and SHA-256 digests. A response time says when the file was served. It gives no date for surveying an individual boundary.

- [Electricity Distributor](https://spatial.planning.vic.gov.au/gis/rest/services/electricity_infrastructure/MapServer/9) uses `electricity_distributor` with `pfi` and `energy_distributor`. The five state records describe distribution areas. Check the [Victorian distributor guide](https://www.energy.vic.gov.au/about-energy/find-your-energy-distributor) for the difference between a distributor and a retailer. Reuse terms for this boundary file remain unverified. Keep this installation local.
- [Water Corporations](https://discover.data.vic.gov.au/dataset/water-corporations) uses `water_corp` with `watercorp_id`, `watercorp_name` and `watercorp_type`. The state file has 20 records. © State of Victoria, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). addr clips the geometry and classifies address pins.

The local index under `data/vicmap/service-areas` covers 144.90° to 145.40° E and 37.90° to 37.70° S. It uses half-open 0.01° cells with 0.004° of extra area on each side. A pin always lies strictly inside its corresponding window. The renderer skips the four artificial edges when drawing boundary lines. One United Energy source polygon is invalid outside the study area. The importer requires the local clip to equal the local result of repairing the original geometry. A difference stops the build.

The [independent check](../../scripts/ml/verify_service_areas.py) compared the TypeScript results with statewide source geometries and checked 4,334 nonempty clips in 1,000 windows. All 40,531 Victorian address records agreed, including 10,352 numbered district records. Records from the two registers can share a location. The electricity results included 57 unmatched records and two overlaps. Unavailable data has a separate [API response](property-api.md#read-service-areas).
