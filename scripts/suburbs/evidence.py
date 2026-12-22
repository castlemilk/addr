"""Join public layers by SAL. Keep the field list here deliberately closed."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict

from .geometry import STATES, words
from .sources import ABS, HERE, ROOT, VG, check, digest, parse

CREDITS = {
    "amenities": (
        "OpenStreetMap contributors, Source: ACARA, Geoscience Australia · Shorted counts",
        "ODbL (derived counts), ACARA terms, CC BY",
        "2026-08",
        "https://www.openstreetmap.org/copyright",
    ),
    "archetypes": (
        "Shorted neighbourhood classification from local amenities",
        "Derived classification",
        "2026-08",
        "",
    ),
    "nbn": (
        "NBN Coverage Footprints · area sample",
        "CC BY 4.0",
        "2024",
        "https://data.gov.au/",
    ),
    "elevation": (
        "Geoscience Australia SRTM DEM-S, one second",
        "CC BY 4.0",
        "v1.0",
        "https://www.ga.gov.au/",
    ),
    "hazards": (
        "Geoscience Australia DEA Water Observations v2.1.0, state mapping",
        "CC BY 4.0, SA and TAS CC BY 3.0 AU",
        "2026-09",
        "https://knowledge.dea.ga.gov.au/",
    ),
    "lga": ("ABS ASGS · council allocation by Mesh Block", "CC BY 4.0", "2024", ABS),
    "councils": (
        "ABS Local Government Areas and Census dwellings",
        "CC BY 4.0",
        "2024 / 2021",
        ABS,
    ),
    "websites": (
        "Wikidata council websites",
        "CC0 1.0",
        "2026-09-23",
        "https://www.wikidata.org/",
    ),
    "planning": (
        "State planning schemes and heritage registers",
        "CC BY per record",
        "2026-09",
        "",
    ),
    "postcodes": (
        "ABS Postal Areas and Suburbs and Localities by Mesh Block",
        "CC BY 4.0",
        "2021",
        ABS,
    ),
    "boundaries": (
        "ABS ASGS Edition 3 · Shorted overview and addr simplified boundaries",
        "CC BY 4.0",
        "2021",
        ABS.rsplit("/", 1)[0] + "/digital-boundary-files",
    ),
    "census": (
        "Australian Bureau of Statistics · Census and SEIFA",
        "CC BY 4.0",
        "2021",
        "https://www.abs.gov.au/census/find-census-data/datapacks",
    ),
    "vg_vic": (
        "Valuer-General Victoria · annual house medians",
        "CC BY 4.0",
        "",
        "https://www.land.vic.gov.au/valuations/resources-and-reports/property-sales-data",
    ),
    "vg_sa": (
        "SA Valuer-General · metropolitan quarterly house medians",
        "CC BY",
        "",
        "https://data.sa.gov.au/data/dataset/metro-median-house-sales",
    ),
    "listings": (
        "Shorted · observed listings, minimum three",
        "Public aggregate counts only",
        "",
        "https://shorted.com.au/housing",
    ),
    "heat": (
        "Cooling and Greening Melbourne · Victoria DTP, dates disputed",
        "CC BY 4.0",
        "2018 layer",
        "https://www.planning.vic.gov.au/guides-and-resources/Data-spatial-and-insights/cooling-and-greening-melbourne-map",
    ),
    "addresses": (
        "addr registers · G-NAF, Vicmap © State of Victoria (DTP), NSW Spatial Services and addr estimates",
        "G-NAF EULA, Vicmap CC BY 4.0 and individual register terms",
        "",
        "",
    ),
}

HAZARDS = {
    "NSW": ("NSW EPI Flood · lodged maps only", "NSW RFS Bush Fire Prone Land"),
    "VIC": (
        "Vicmap Planning LSIO, FO and SBO",
        "Victorian Designated Bushfire Prone Area",
    ),
    "QLD": (None, "Queensland Fire Department Bushfire Prone Area"),
    "SA": ("PlanSA Code flood overlays", "PlanSA Code bushfire overlays"),
    "WA": (None, "WA DFES OBRM-026"),
    "TAS": (
        "Tasmanian Planning Scheme flood-prone areas",
        "Tasmanian Planning Scheme bushfire-prone areas",
    ),
    "NT": (None, None),
    "ACT": ("ACT modelled 1% AEP extent", "ACT Bush Fire Prone Area 2026"),
}
ALLOWED = {
    "amenities": """schoolsTotal supermarketsTotal colesCount woolworthsCount aldiCount igaCount pubsBars
        parksCount librariesCount hospitalsCount gpCount pharmacyCount nearestSupermarketKm nearestTrainKm
        nearestHospitalKm distToCoastKm schoolsGov schoolsCatholic schoolsIndependent schoolsPrimary schoolsSecondary
        nearestSecondaryKm amenityDensityScore""",
    "nbn": "tech score",
    "elevation": "sampledCellCount elevationMinM elevationMedianM elevationMaxM landShareBelow1m landShareBelow2m landShareBelow5m",
    "hazards": "sampledCellCount waterObservedSharePct permanentWaterSharePct floodPlanningSharePct bushfireProneSharePct",
    "lga": "lga share overlaps",
    "councils": "areaSqkm centroidLat centroidLon displayName dwellings kind name state stateCode",
    "websites": "qid website",
    "planning": """dominantZoneFamily heritageItemCount heritageSharePct heritageSource licence nswFsrMappedPct
        nswFsrMedian nswHeightMappedPct nswHeightMaxM nswHeightMedianM nswMinLotMappedPct nswMinLotMedianM2
        nswResidentialSharePct planningInstruments zoneSharesPct zoningCoveragePct zoningSource""",
}
ZONES = {
    "res_low",
    "res_medium_high",
    "centre_mixed",
    "industrial",
    "rural",
    "conservation",
    "open_space",
    "infrastructure",
    "water",
    "other",
}


def credit(name, count, sha, vintage=None):
    label, licence, date, url = CREDITS[name]
    return {
        "id": name,
        "attribution": label,
        "licence": licence,
        "vintage": vintage or date,
        "url": url,
        "count": count,
        "sha256": sha,
    }


def validate_layer(key, entry):
    if key == "archetypes":
        check(
            entry
            in (
                "bushland",
                "urban-skyline",
                "inner-terraces",
                "parkland",
                "coastal-beach",
                "leafy-suburban",
            ),
            "Unrecognised character classification",
        )
        return
    check(
        isinstance(entry, dict) and set(entry) <= set(ALLOWED[key].split()),
        "Unexpected fields in " + key,
    )
    if key in ("amenities", "nbn", "elevation", "hazards", "councils"):
        check(set(entry) == set(ALLOWED[key].split()), "Missing source field in " + key)
    if key == "nbn":
        check(
            (
                entry["score"] is None
                or type(entry["score"]) in (float, int)
                and 0 <= entry["score"] <= 100
            )
            and (entry["tech"] is None or isinstance(entry["tech"], str)),
            "Invalid connectivity",
        )
    if key == "elevation" and entry["elevationMedianM"] is not None:
        check(
            -500
            < entry["elevationMinM"]
            <= entry["elevationMedianM"]
            <= entry["elevationMaxM"]
            < 3000,
            "Inconsistent elevation",
        )
    for name, value in entry.items():
        if value is None:
            continue
        if name == "sampledCellCount":
            check(type(value) is int and value >= 0, "Invalid sampled area")
        if (
            name.startswith("landShareBelow")
            or name.endswith("Pct")
            and name != "zoneSharesPct"
        ):
            check(type(value) in (float, int) and 0 <= value <= 100, "Invalid " + name)
        if key == "amenities":
            check(type(value) in (float, int) and 0 <= value < 1e8, "Invalid amenity")
            if name == "amenityDensityScore":
                check(value <= 100, "Invalid amenity density")
    if key == "planning":
        check(
            entry.get("licence") in ("CC-BY", "CC-BY-4.0", "CC-BY-3.0-AU"),
            "Unsupported planning licence",
        )
        check(
            entry.get("dominantZoneFamily") is None
            or entry["dominantZoneFamily"] in ZONES,
            "Invalid zone family",
        )
        check(
            all(isinstance(x, str) for x in entry.get("planningInstruments", [])),
            "Unexpected planning control",
        )
        coverage, shares = (
            entry.get("zoningCoveragePct"),
            entry.get("zoneSharesPct", {}),
        )
        check(
            not shares
            or (
                coverage is not None
                and coverage >= 50
                and set(shares) <= ZONES
                and all(0 <= s <= 100 for s in shares.values())
                and abs(sum(shares.values()) - coverage) < 0.01
            ),
            "Invalid zoning mix",
        )
        if coverage is not None and coverage < 50:
            check(
                all(
                    entry.get(k) is None
                    for k in (
                        "dominantZoneFamily",
                        "heritageSharePct",
                        "heritageItemCount",
                    )
                ),
                "Unmeasured planning coverage",
            )
        for name in ["Height", "Fsr", "MinLot"]:
            if entry.get("nsw" + name + "MappedPct", 0) < 50:
                check(
                    not any(
                        k.startswith("nsw" + name)
                        and not k.endswith("Pct")
                        and entry[k] is not None
                        for k in entry
                    ),
                    "Control mapped below threshold",
                )
    if key == "lga":
        check(
            0 <= entry["share"] <= 1
            and all(
                set(x) == {"lga", "share"} and 0 <= x["share"] <= 1
                for x in entry.get("overlaps", [])
            ),
            "Invalid council shares",
        )
    if key == "websites" and entry.get("website"):
        check(re.match(r"^https?://", entry["website"]), "Invalid council link")


def layers(shorted, localities, manifest):
    geo = shorted / "web/public/geo/insights"
    collector = shorted / "services/house-price-collector/data"
    paths = {
        k: geo / f"suburb-{k}.json"
        for k in ("amenities", "nbn", "archetypes", "elevation", "hazards", "lga")
    }
    paths.update(
        councils=geo / "lga-facts.json",
        planning=collector / "suburb-planning.json",
        websites=collector / "wikidata-lga.json",
    )
    data = {}
    for key, file in paths.items():
        raw = file.read_bytes()
        entries = parse(raw)
        if key == "websites":
            check(entries["licence"] == "CC0-1.0", "Unsupported website licence")
            entries = entries["councils"]
        if key == "planning":
            check(
                entries.keys() <= localities.keys() and len(entries) >= 13324,
                "Lost planning records",
            )
        elif key == "councils":
            check(len(entries) >= 566, "Missing council records")
        elif key != "websites":
            check(entries.keys() == localities.keys(), f"Unmatched locality in {key}")
        for entry in entries.values():
            validate_layer(key, entry)
        data[key] = entries
        manifest["sources"].append(
            credit(key, len(entries), hashlib.sha256(raw).hexdigest())
        )
    heat = ROOT / "data/observations/mooroolbark/heat/heat.json"
    readings = {}
    if heat.exists():
        check(
            digest(heat) == heat.with_suffix(".sha256").read_text().strip(),
            "Urban heat archive changed",
        )
        for row in parse(heat.read_bytes())["suburbs"]:
            readings[words(row["code"])] = {
                k: row[k]
                for k in (
                    "code",
                    "sourceId",
                    "treePercent",
                    "vegetationPercent",
                    "excessC",
                )
            }
        manifest["sources"].append(credit("heat", len(readings), digest(heat)))
    for code, loc in localities.items():
        flood, fire = HAZARDS[loc["state"]]
        hazards = data["hazards"][code]
        check(
            (flood or hazards.get("floodPlanningSharePct") is None)
            and (fire or hazards.get("bushfireProneSharePct") is None),
            "Unsupported statutory hazard",
        )
        bridge = data["lga"][code]
        lga = bridge["lga"]
        check(lga in data["councils"], "Unknown council")
        loc.update(
            amenities=data["amenities"][code],
            connectivity=data["nbn"][code],
            character=data["archetypes"][code],
            elevation=data["elevation"][code],
            hazards=dict(hazards, floodSource=flood, bushfireSource=fire),
            planning=data["planning"].get(code),
            council=dict(
                bridge, **data["councils"][lga], **data["websites"].get(lga, {})
            ),
            heat=readings.get(words(loc["name"])) if loc["state"] == "VIC" else None,
        )
    return data["councils"]


def markets(path, localities, manifest):
    from .sources import check_row

    census, observations, listings = {}, defaultdict(dict), {}
    counts, excluded = Counter(), Counter()
    dates, unmatched = defaultdict(list), []
    with path.open() as stream:
        for line in stream:
            row = check_row(parse(line))
            source, code = row["source"], row["sal_code"]
            counts[source] += 1
            if source in VG and not code:
                excluded[source] += 1
                unmatched.append(row)
                continue
            if source.startswith("abs") and code[1:] in ("9494", "9797"):
                excluded["nonSpatial"] += 1
                continue
            check(code in localities, f"Unknown locality in {source}")
            if source == "shorted_listing_count":
                check(code not in listings, "Duplicate listing aggregate")
                listings[code] = row
                dates["listings"].append(row["snapshot_date"])
                continue
            check(
                row["state_code"] == localities[code]["state"],
                f"State mismatch for SAL {code}",
            )
            if source in VG:
                check(
                    row["period"] not in observations[code],
                    f"Conflicting median for {code}",
                )
                observations[code][row["period"]] = row
                dates[source].append(row["period"])
            else:
                check(code not in census, "Duplicate Census record")
                census[code] = row
    check(census.keys() == localities.keys(), "Census coverage regression")
    check(all(dates[k] for k in VG), "Missing Valuer-General market source")
    checksum = digest(path)
    manifest.update(
        official=dict(counts),
        excluded=dict(excluded),
        marketLocalities=len(observations),
        marketRows=sum(len(v) for v in observations.values()),
    )
    manifest["sources"].append(credit("census", len(census), checksum))
    for k, periods in dates.items():
        manifest["sources"].append(credit(k, len(periods), checksum, max(periods)))
    for code, loc in localities.items():
        series = []
        for date, item in sorted(observations.get(code, {}).items()):
            before = observations[code].get(str(int(date[:4]) - 1) + date[4:])
            growth = (
                round(100 * (item["value"] / before["value"] - 1), 2)
                if before
                else None
            )
            series.append(
                {
                    "period": date,
                    "value": item["value"],
                    "source": item["source"],
                    "licence": item["source_licence"],
                    "fetchedAt": item["fetched_at"],
                    "frequency": item["period_freq"],
                    "preliminary": item["is_preliminary"],
                    "growth": growth,
                }
            )
        loc.update(census=census[code], market=series, listings=listings.get(code))
    return unmatched


def load_geo(inputs, shorted, folder, manifest):
    hashes = parse(inputs.execute("SELECT manifest FROM inputs").fetchone()[0])
    check(
        hashes["decoder"] == digest(HERE / "geometry.py"),
        "Rebuild the boundary cache with this decoder",
    )
    for state in STATES:
        name = f"{state}.topojson"
        check(
            hashes[name] == digest(shorted / "web/public/geo/suburbs" / name),
            "Rebuild changed " + state,
        )
    check(
        hashes["SAL_2021_AUST_GDA2020_SHP.zip"]
        == digest(folder / "SAL_2021_AUST_GDA2020_SHP.zip"),
        "Detailed boundary source changed",
    )
    locs = {r[0]: parse(r[1]) for r in inputs.execute("select sal,info from shape")}
    postcodes = parse((folder / "postcodes.json").read_bytes())
    check(
        postcodes["areas"].keys() == locs.keys() and len(locs) == sum(STATES.values()),
        "Postal Area coverage changed",
    )
    for file in ("SAL_2021_AUST.xlsx", "POA_2021_AUST.xlsx"):
        check(
            digest(folder / file) == postcodes["sha256"][file],
            "Postal Area inputs changed",
        )
    for code, loc in locs.items():
        areas = postcodes["areas"][code]
        loc["postcodes"] = sorted(areas, key=lambda p: (-areas[p], p))
        check(
            loc["postcodes"]
            and all(re.fullmatch(r"\d{4}", p) and areas[p] > 0 for p in areas),
            "Bad postal area",
        )
    manifest.update(
        geography=hashes,
        allocations=postcodes["sha256"],
        geographicLocalities=len(locs),
        previewReplacements=sum(loc["fallback"] for loc in locs.values()),
    )
    manifest["sources"].extend(
        [
            credit("boundaries", len(locs), digest(folder / "boundaries.sqlite")),
            credit("postcodes", len(locs), digest(folder / "postcodes.json")),
        ]
    )
    return locs
