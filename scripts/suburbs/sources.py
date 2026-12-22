"""Stage public, versioned inputs. Nothing in Shorted is changed or served at runtime."""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "data/suburbs"
ABS = (
    "https://www.abs.gov.au/statistics/standards/australian-statistical-geography-standard-asgs/"
    "edition-3-july-2021-june-2026/access-and-downloads/allocation-files"
)
VG = {"vg_vic": ("CC-BY-4.0", "A", "VIC"), "vg_sa": ("CC-BY", "Q", "SA")}
MEDIAN = {
    "sal_code",
    "state_code",
    "region_code",
    "region_name",
    "postcode",
    "source",
    "source_licence",
    "period",
    "period_freq",
    "value",
    "is_preliminary",
    "fetched_at",
}
CENSUS = {
    "sal_code",
    "sal_name",
    "state_code",
    "postcode",
    "census_year",
    "population",
    "median_age",
    "median_weekly_hhd_income",
    "median_weekly_per_income",
    "median_weekly_rent",
    "median_monthly_mortgage",
    "pct_owned_outright",
    "pct_owned_mortgage",
    "pct_rented",
    "dwelling_count",
    "pct_born_overseas",
    "pct_english_only",
    "pct_low_personal_income",
    "pct_high_personal_income",
    "unemployment_rate",
    "labour_force_participation_rate",
    "pct_bachelor_or_higher",
    "pct_separate_house",
    "pct_flat_apartment",
    "pct_couple_with_children",
    "pct_lone_person_household",
    "source",
    "source_licence",
    "fetched_at",
}
CENSUS.update(
    f"seifa_{index}_{suffix}"
    for index in ("irsd", "irsad", "ier", "ieo")
    for suffix in ("score", "decile_aus", "decile_state")
)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def atomic(path: Path, data: bytes):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    result = dict(pairs)
    check(len(result) == len(pairs), "Repeated source key")
    return result


def invalid_constant(value):
    raise ValueError(f"Invalid numeric constant {value}")


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid_constant)


def check_row(row):
    """Independent second gate. Don't allow unknown fields even on otherwise licensed rows."""
    source = row.get("source")
    if source == "shorted_listing_count":
        check(
            set(row) == {"sal_code", "source", "observed_listings", "snapshot_date"}
            and type(row["observed_listings"]) is int
            and row["observed_listings"] >= 3,
            "Unsafe listing aggregate",
        )
        dt.date.fromisoformat(row["snapshot_date"])
        return row
    if source in ("abs_census_2021", "abs_census_2021_gcp"):
        check(
            set(row) == CENSUS
            and row["source_licence"] == "CC-BY-4.0"
            and row["census_year"] == 2021,
            "Invalid Census licence, vintage or columns",
        )
        for key in CENSUS - {
            "sal_code",
            "sal_name",
            "postcode",
            "state_code",
            "source",
            "source_licence",
            "fetched_at",
        }:
            v = row[key]
            if v is not None:
                check(type(v) in (int, float) and 0 <= v < 1e9, f"Invalid {key}")
                if key.startswith("pct_") or key in (
                    "unemployment_rate",
                    "labour_force_participation_rate",
                ):
                    check(v <= 100, "Invalid population share")
                if "decile_" in key:
                    check(1 <= v <= 10, "Invalid SEIFA decile")
    else:
        check(
            set(row) == MEDIAN
            and source in VG
            and (row["source_licence"], row["period_freq"], row["state_code"])
            == VG[source],
            "Unapproved market source, licence or columns",
        )
        date = dt.date.fromisoformat(row["period"])
        check(
            type(row["value"]) in (int, float)
            and 0 < row["value"] < 1e9
            and isinstance(row["is_preliminary"], bool)
            and date.strftime("%m-%d")
            in (
                ("12-31",)
                if row["period_freq"] == "A"
                else ("03-31", "06-30", "09-30", "12-31")
            ),
            "Invalid house median or period",
        )
    stamp = dt.datetime.fromisoformat(row["fetched_at"])
    check(stamp.tzinfo is not None, "Missing observation time zone")
    return row


def export(shorted, folder, file=None):
    raw = (
        file.read_bytes()
        if file
        else subprocess.run(
            [
                "task",
                "-s",
                "db:prod:psql",
                "--",
                "-qAt",
                "-f",
                str(HERE / "official.sql"),
            ],
            cwd=shorted,
            check=True,
            stdout=subprocess.PIPE,
            timeout=120,
        ).stdout
    )
    rows = [check_row(parse(line)) for line in raw.splitlines() if line.strip()]
    counts = Counter(row["source"] for row in rows)
    check(all(counts[s] for s in VG) and len(rows) > 15329, "Incomplete Shorted export")
    atomic(
        folder / "official.jsonl",
        ("\n".join(sorted(map(encode, rows))) + "\n").encode(),
    )
    print(encode(counts))


def allocation(path, key):
    # Read the two public ASGS workbooks without loading several million cells
    # into a dataframe. Only columns A and B are mesh block and area identifiers.
    with zipfile.ZipFile(path) as z:
        tag = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
        values = []
        for _, element in ET.iterparse(z.open("xl/sharedStrings.xml")):
            if element.tag == tag + "si":
                values.append(element.findtext(tag + "t"))
                element.clear()
        result = {}
        for _, row in ET.iterparse(z.open("xl/worksheets/sheet1.xml")):
            if row.tag != tag + "row":
                continue
            a, b = row[:2]
            check(
                a.get("r").startswith("A") and b.get("r").startswith("B"),
                "Missing ASGS columns",
            )
            block, code = (
                values[int(c.findtext(tag + "v"))]
                if c.get("t") == "s"
                else c.findtext(tag + "v")
                for c in (a, b)
            )
            if row.get("r") == "1":
                check(
                    (block, code) == ("MB_CODE_2021", key + "_CODE_2021"),
                    "Unexpected ASGS headers",
                )
            elif block and code:
                check(block not in result, "Duplicate mesh block")
                result[block] = code
            row.clear()
    return result


def postcodes(folder, download):
    paths = {k: folder / f"{k}_2021_AUST.xlsx" for k in ("POA", "SAL")}
    for path in paths.values():
        if download:
            req = urllib.request.Request(
                f"{ABS}/{path.name}", headers={"User-Agent": "addr-suburb-import/1.0"}
            )
            with urllib.request.urlopen(req, timeout=120) as response:
                raw = response.read()
            check(
                zipfile.is_zipfile(io.BytesIO(raw)), "Invalid ABS allocation download"
            )
            atomic(path, raw)
    poa, sal = (allocation(path, k) for k, path in paths.items())
    check(
        poa.keys() == sal.keys() and len(poa) > 360000, "ABS mesh block sets disagree"
    )
    counts = defaultdict(Counter)
    for mb, code in sal.items():
        area = poa[mb].zfill(4)
        if (
            re.fullmatch(r"[1-8]\d{4}", code)
            and code[1:] not in ("9494", "9797")
            and area not in ("9494", "9797")
        ):
            check(re.fullmatch(r"\d{4}", area), "Invalid Postal Area")
            counts[code][area] += 1
    check(
        len(counts) == 15329 and "3138" in counts["21755"],
        "Incomplete Postal Area bridge",
    )
    output = {
        "sha256": {p.name: digest(p) for p in paths.values()},
        "meshBlocks": len(sal),
        "areas": counts,
    }
    atomic(folder / "postcodes.json", encode(output).encode())
    print(f"{len(sal):,} Mesh Blocks, {len(counts):,} localities")


def transactions(path, consent):
    """Only separately authorised transaction files can pass this gate."""
    if not path:
        check(consent is None, "An approval must name a transaction extract")
        return []
    check(consent is not None, "An explicit transaction source approval is required")
    raw = path.read_bytes()
    approval = parse(consent.read_bytes())
    check(
        set(approval)
        == {"sha256", "source", "licence", "attribution", "permittedUse", "asOf"}
        and approval["sha256"] == hashlib.sha256(raw).hexdigest()
        and approval["permittedUse"] == "addr-comparable-redistribution"
        and all(isinstance(v, str) and v.strip() for v in approval.values())
        and not re.search(
            r"portal|restricted|crawl|domain|property\.com|realestate\.com|\brea\b|shorted",
            encode(approval),
            flags=re.IGNORECASE,
        ),
        "Unapproved transaction file",
    )
    check(
        dt.date.fromisoformat(approval["asOf"])
        <= dt.datetime.now(dt.timezone.utc).date(),
        "Transaction approval cannot be future dated",
    )
    with io.StringIO(raw.decode("utf-8-sig"), newline="") as stream:
        reader = csv.DictReader(stream)
        check(
            reader.fieldnames
            == [
                "id",
                "sal_code",
                "uuid",
                "label",
                "sold_on",
                "price",
                "type",
                "land_m2",
                "building_m2",
                "lon",
                "lat",
                "split",
            ],
            "Unexpected transaction columns",
        )
        result = []
        for row in reader:
            check(
                None not in row and None not in row.values(),
                "Malformed transaction record",
            )
            result.append(dict(row, approval=approval))
        check(result, "Empty transaction extract")
        return result
