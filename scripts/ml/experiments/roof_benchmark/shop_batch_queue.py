"""Group the remaining shops on a verified physical roof into nearby review batches."""

import argparse
import csv
import hashlib
import re
from itertools import combinations
from pathlib import Path

from shapely.geometry import shape

from scripts.ml import fieldwork_review as fw
from scripts.ml.experiments.roof_benchmark.shop_batch import read
from scripts.ml.experiments.roof_benchmark.stair_access import local_metres


def unit_order(unit):
    parts = tuple((0, int(t)) if t.isdigit() else (1, t) for t in re.findall(r"\d+|\D+", unit))
    return parts, unit


def review_waves(rows, frozen, verified, addresses, parcels, size, start=None, escalations=None):
    by_unit = {r["unit"]: r for r in rows}
    roof = frozen["roof"]["id"]
    covered = set(verified["afterEstimateUnits"])
    if size < 1:
        raise ValueError("A wave must contain at least one shop")
    if (
        len(by_unit) != len(rows)
        or len({str(r["officialAddressId"]) for r in rows}) != len(rows)
        or set(by_unit) != set(frozen["shops"])
        or verified["registeredUnits"] != len(rows)
        or verified["fromCursor"] != frozen["cursor"]
        or verified["origin"] != frozen["origin"]
        or set(verified["beforeEstimateUnits"]) != set(frozen["priorEstimateUnits"])
        or covered != set(frozen["priorEstimateUnits"]) | set(verified["newEstimates"])
        or not covered <= by_unit.keys()
    ):
        raise ValueError("The registered inventory and the verified publication must match")
    for unit, row in by_unit.items():
        if row.get("roofId") and row["roofId"] != frozen["shops"][unit]["id"]:
            raise ValueError("Mismatched source roof portion for Unit " + unit)
    for unit, saved in verified["newEstimates"].items():
        if saved["roofSourceId"] != frozen["shops"][unit]["id"]:
            raise ValueError("Publication belongs to a different roof portion for Unit " + unit)

    pending = set(by_unit) - covered
    if start is not None and start not in pending:
        raise ValueError("The requested first unit must be waiting for an estimate")
    address_ids = {str(f["properties"]["OBJECTID"]): f for f in addresses}
    lots = {}
    for f in parcels:
        props = f["properties"]
        if props["parv_status"] == props["parcel_status"] == "A" and props["parv_z_level"] == "G":
            lots.setdefault(props["parcel_spi"], []).append(f)
    pins, grounds, neighbours = {}, {}, {u: {} for u in by_unit}
    for unit, row in by_unit.items():
        address = address_ids[str(row["officialAddressId"])]
        if str(address["properties"]["pfi"]) != str(
            frozen["shops"][unit]["metadata"]["addr"]["pfi"]
        ):
            raise ValueError("Registered address differs from Fieldwork for Unit " + unit)
        if not address.get("geometry"):
            continue
        pin = shape(address["geometry"])
        if pin.is_empty or pin.geom_type != "Point":
            continue
        pins[unit] = pin
        ground = lots.get(row.get("registeredLot"), [])
        if len(ground) == 1:
            g = shape(ground[0]["geometry"])
            if g.is_valid and g.covers(pins[unit]):
                grounds[unit] = g
    metric = local_metres(pins[min(pins, key=unit_order)].coords[0]) if pins else None
    points = {u: metric(p) for u, p in pins.items()}
    for a, b in combinations(grounds, 2):
        edge = grounds[a].boundary.intersection(grounds[b].boundary)
        metres = metric(edge).length if not edge.is_empty else 0
        if metres >= 0.5:
            neighbours[a][b] = neighbours[b][a] = round(metres, 2)

    waves = []
    while pending:
        seed = (
            start
            if not waves and start
            else min(pending, key=lambda u: (not by_unit[u].get("leadUrl"), unit_order(u)))
        )
        group = [seed]
        pending.remove(seed)
        while pending and len(group) < size:
            next_unit = min(
                pending,
                key=lambda u: (
                    not any(v in neighbours[u] for v in group),
                    points[u].distance(points[seed])
                    if u in points and seed in points
                    else float("inf"),
                    unit_order(u),
                ),
            )
            group.append(next_unit)
            pending.remove(next_unit)
        shops, ordinary = [], []
        for u in group:
            row = by_unit[u]
            flags = []
            if u not in points:
                flags.append("Locate the registered address on the source map")
            if (
                u not in grounds
                or not row.get("roomWayId")
                or "|" in row["roomWayId"]
                or row.get("status") == "check-address-and-room"
            ):
                flags.append("Resolve the registered ground lot or obtain a numbered shop plan")
            if row.get("lotNumber") and u != row["lotNumber"]:
                flags.append(f"Check street unit {u} against registered lot {row['lotNumber']}")
            if (escalations or {}).get(u):
                flags.append(escalations[u])
            if not flags:
                ordinary.append(u)
            shops.append(
                {
                    "unit": u,
                    "addressPfi": int(
                        address_ids[str(row["officialAddressId"])]["properties"]["pfi"]
                    ),
                    "registeredLot": row.get("registeredLot") or None,
                    "sourceItemId": frozen["shops"][u]["id"],
                    "leadUrl": row.get("leadUrl") or None,
                    "researchNote": row.get("priorityReason") or None,
                    "sharedGroundEdgesM": dict(
                        sorted(neighbours[u].items(), key=lambda n: unit_order(n[0]))
                    ),
                    "coveredNeighbours": sorted(
                        covered.intersection(neighbours[u]), key=unit_order
                    ),
                    "astraChecks": flags,
                }
            )
        # Sample one ordinary case per wave independently of its blind trace or expected area.
        audit = (
            min(
                ordinary,
                key=lambda u: hashlib.sha256(
                    f"{roof}/{verified['toCursor']}/{u}".encode()
                ).digest(),
            )
            if ordinary
            else None
        )
        reuse = {}
        for neighbour in sorted(
            {v for entry in shops for v in entry["coveredNeighbours"]}, key=unit_order
        ):
            prior = frozen["occupancyDocuments"].get(neighbour)
            if neighbour in verified["newEstimates"]:
                item = verified["newEstimates"][neighbour]["itemId"]
            else:
                item = prior["id"] if prior else frozen["shops"][neighbour]["id"]
            reuse[neighbour] = f"{frozen['origin']}/?project={frozen['project']}&item={item}"
        waves.append(
            {
                "wave": len(waves) + 1,
                "startUnit": seed,
                "ordinaryAstraAuditUnit": audit,
                "neighbourEvidenceLinks": reuse,
                "shops": shops,
            }
        )
    return {
        "address": frozen["roof"]["title"],
        "physicalRoofId": roof,
        "asOfCursor": verified["toCursor"],
        "registeredCount": len(rows),
        "coveredCount": len(covered),
        "queueCount": len(rows) - len(covered),
        "batchSize": size,
        "waves": waves,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--evidence", type=Path, required=True)
    ap.add_argument("--addresses", type=Path, required=True)
    ap.add_argument("--parcels", type=Path, required=True)
    ap.add_argument("--size", type=int, default=6)
    ap.add_argument("--start", help="First street unit, exactly as registered")
    ap.add_argument(
        "--review-unit",
        action="append",
        nargs=2,
        default=[],
        metavar=("UNIT", "REASON"),
        help="Send a known unit-specific question to Astra",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    spec, frozen = read(args.evidence), read(args.run / "before.json")
    if spec["physicalRoofItemId"] != frozen["roof"]["id"]:
        ap.error("The evidence and inventory belong to different physical roofs")
    for src, path in [("vicmapAddress", args.addresses), ("vicmapParcel", args.parcels)]:
        if fw.sha_file(path) != spec["registerExtracts"][src]["sha256"]:
            ap.error(f"{src} differs from the frozen extract")
    with (args.run / "site-queue.csv").open(newline="") as fin:
        rows = list(csv.DictReader(fin))
    escalations = dict(args.review_unit)
    if len(escalations) != len(args.review_unit) or set(escalations) - frozen["shops"].keys():
        ap.error("Each review flag must name a distinct registered unit on this roof")
    result = review_waves(
        rows,
        frozen,
        read(args.run / "verified.json"),
        read(args.addresses)["features"],
        read(args.parcels)["features"],
        args.size,
        args.start,
        escalations,
    )
    fw.write_json(args.out, result)
    for wave in result["waves"]:
        print(f"Wave {wave['wave']}: " + ", ".join(s["unit"] for s in wave["shops"]))


if __name__ == "__main__":
    main()
