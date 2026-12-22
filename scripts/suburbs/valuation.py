"""Optional, offline comparable evidence. Never derive a price from locality medians.

The holdout is a separate, more recent set of sites. Its labels are discarded
after scoring. No transaction or unverified dwelling class creates a subject.
"""

import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from math import asin, cos, floor, radians, sin, sqrt
from statistics import median

from .sources import check, encode

MIN_MATCHES = 5
RANGE = 0.15
MAX_MATCHES = 12


@dataclass(frozen=True)
class Property:
    identifier: str
    uuid: str
    site: str
    sal: str
    kind: str
    lon: float
    lat: float
    land: float
    building: float
    day: date
    price: int | None
    label: str

    @property
    def cell(self):
        return floor(self.lon * 20), floor(self.lat * 20)


def distance(lon, lat, other_lon, other_lat):
    a = sin(radians(lat - other_lat) / 2) ** 2
    b = (
        cos(radians(lat))
        * cos(radians(other_lat))
        * sin(radians(lon - other_lon) / 2) ** 2
    )
    return 12_742_000 * asin(sqrt(min(1, a + b)))


def property_from(row, addresses, as_of):
    address = addresses.get(row["uuid"])
    check(
        address
        and address["sal"] == row["sal_code"]
        and address["parcel"]
        and not address["outside"],
        "Transaction requires a matched register address and parcel in the supplied locality",
    )
    check(
        re.fullmatch("[A-Za-z0-9_-]{1,80}", row["id"])
        and 0 < len(row["label"].strip()) <= 180,
        "Invalid transaction reference",
    )
    check(
        row["type"] in ("house", "townhouse", "apartment", "unit"),
        "Unknown dwelling type",
    )
    lon, lat = float(row["lon"]), float(row["lat"])
    check(
        95 < lon < 170
        and -55 < lat < 0
        and distance(lon, lat, address["lon"], address["lat"]) <= 25,
        "Supplied location disagrees with registered address",
    )
    land, building = float(row["land_m2"]), float(row["building_m2"])
    check(0 < land < 1e9 and 0 < building < 1e7, "Missing or invalid measurements")
    check(
        row["split"] in ("train", "test", "subject"),
        "Choose a matched sale, holdout or subject",
    )
    if row["split"] == "subject":
        check(
            not row["price"] and not row["sold_on"],
            "A valuation subject must have no sale label",
        )
        price, day = None, as_of
    else:
        price = int(row["price"])
        day = date.fromisoformat(row["sold_on"])
        check(
            0 < price < 1e9 and day <= as_of and day.isoformat() == row["sold_on"],
            "Invalid sale amount or date",
        )
        if row["split"] == "test":
            check((as_of - day).days <= 90, "Holdout observations must be recent")
    return Property(
        row["id"],
        address["uuid"],
        address["parcel"],
        address["sal"],
        row["type"],
        address["lon"],
        address["lat"],
        land,
        building,
        day,
        price,
        row["label"].strip(),
    )


def match(subject, grid):
    """Nearest evidence under fixed, price-blind calipers, one observation per site."""
    x, y = subject.cell
    candidates = []
    for i in range(x - 1, x + 2):
        for j in range(y - 1, y + 2):
            for sale in grid.get((i, j), ()):
                age = (subject.day - sale.day).days
                if sale.site == subject.site or not 0 < age <= 365:
                    continue
                if (
                    abs(sale.land - subject.land) > 0.2 * subject.land
                    or abs(sale.building - subject.building) > 0.2 * subject.building
                ):
                    continue
                metres = distance(subject.lon, subject.lat, sale.lon, sale.lat)
                if metres <= 2000:
                    candidates.append((metres, age, sale.identifier, sale.price))
    best = sorted(candidates)[:MAX_MATCHES]
    references = [
        {"id": identifier, "distanceM": round(metres, 1)}
        for metres, _, identifier, _ in best
    ]
    point = median(item[3] for item in best) if len(best) >= MIN_MATCHES else None
    return references, point


def validate(test, grid, as_of):
    errors = []
    covered = 0
    for sale in test:
        _, centre = match(sale, grid)
        if centre is None:
            continue
        errors.append(abs(centre - sale.price) / sale.price * 100)
        covered += abs(centre - sale.price) <= centre * RANGE
    coverage = 100 * len(errors) / len(test) if test else 0
    error = median(errors) if errors else None
    interval = 100 * covered / len(errors) if errors else None
    passed = len(errors) >= 20 and coverage >= 80 and error <= 10 and interval >= 80
    return {
        "asOf": as_of.isoformat(),
        "heldOut": len(test),
        "tested": len(errors),
        "coverage": coverage,
        "medianError": error,
        "intervalCoverage": interval,
        "passed": passed,
    }


def install(db, rows, records, manifest):
    approval = rows[0]["approval"]
    as_of = date.fromisoformat(approval["asOf"])
    addresses = records.copy()
    addresses.update({r["peer"]: r for r in records.values() if r["peer"]})
    ids, sites, subjects = set(), set(), set()
    cohorts = defaultdict(lambda: defaultdict(list))
    for row in rows:
        check(row["approval"] == approval, "Mixed transaction sources")
        p = property_from(row, addresses, as_of)
        check(p.identifier not in ids, "Repeated transaction reference")
        ids.add(p.identifier)
        if row["split"] == "subject":
            check(p.uuid not in subjects, "Repeated subject")
            subjects.add(p.uuid)
        else:
            # Multiple units and secondary registers must never leak a site
            # from training into independent testing or inflate its weight.
            check(
                p.site not in sites,
                "Use one dated sale per parcel across training and test sets",
            )
            sites.add(p.site)
        cohorts[p.sal, p.kind][row["split"]].append(p)
    transactions = 0
    for (sal, kind), examples in cohorts.items():
        train, test = examples["train"], examples["test"]
        if train and test:
            check(
                max(p.day for p in train) < min(p.day for p in test),
                "Use a chronological holdout",
            )
        grid = defaultdict(list)
        for sale in train:
            grid[sale.cell].append(sale)
            summary = dict(
                id=sale.identifier,
                label=sale.label,
                soldOn=sale.day.isoformat(),
                price=sale.price,
                dwellingType=kind,
                landM2=sale.land,
                buildingM2=sale.building,
                adjustmentPercent=0,
                **{
                    k: approval[k] for k in ("source", "licence", "attribution", "asOf")
                },
            )
            db.execute(
                "INSERT INTO comparable VALUES (?,?,?,?,?,?)",
                (
                    sale.identifier,
                    sal,
                    sale.uuid,
                    sale.day.isoformat(),
                    encode(summary),
                    "train",
                ),
            )
            db.execute(
                "INSERT INTO issues VALUES (?,?,?,?)",
                (
                    sal,
                    "comparable",
                    sale.identifier,
                    f"{sale.label} · {kind} · {sale.day} · AUD {sale.price}",
                ),
            )
        transactions += len(train)
        report = validate(test, grid, as_of)
        db.execute("INSERT INTO validation VALUES (?,?,?)", (sal, kind, encode(report)))
        for subject in examples["subject"]:
            matches, centre = match(subject, grid)
            result = {
                "matches": matches,
                "reasons": [],
                "asOf": approval["asOf"],
                "dwellingType": kind,
                "landM2": subject.land,
                "buildingM2": subject.building,
            }
            if centre is None:
                result["reasons"].append(
                    "Fewer than five distinct comparable sites met the matching criteria."
                )
            elif report["passed"]:
                result.update(
                    low=round(centre * (1 - RANGE)), high=round(centre * (1 + RANGE))
                )
            db.execute(
                "INSERT INTO appraisal VALUES (?,?,?,?)",
                (subject.uuid, sal, kind, encode(result)),
            )
    check(transactions > 0, "No authorised sale observations")
    manifest["transactions"] = transactions
    manifest["sources"].append(
        {
            "id": "transactions",
            "count": transactions,
            "sha256": approval["sha256"],
            "vintage": approval["asOf"],
            "licence": approval["licence"],
            "url": "",
            "attribution": approval["source"] + " · " + approval["attribution"],
        }
    )
