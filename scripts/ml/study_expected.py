"""Expected flood study readings for the checks. They stay on this computer.

Redistribution rights for the study are unconfirmed, so its measured areas and
counts live in an ignored file under data/, never in the repo. With the private
study build running, record them once and compare them with values you trust:

    ADDR_PROPERTY_API_URL=http://127.0.0.1:3008 python -m scripts.ml.study_expected --record

scripts/study-expected.mjs reads the same file for the browser checks.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "data/property-register/flood-study-expected.json"
SITE = "/properties/28345/assessment"
WORKED = "/sites?minGrade=10&canopyBelow=10&flood=either&strip=estimated&limit=1"
KEYS = {
    "site": ("studyM2", "commonM2", "eitherM2", "studyBuildingM2"),
    "totals": ("studyHits", "both", "eitherM2", "studyBuildingHits", "studyBuildingUnknown"),
    "selections": ("lotOnly", "worked", "boundary"),
}


def location():
    return Path(os.environ.get("ADDR_STUDY_EXPECTED") or DEFAULT)


def rounded(kind, values):
    """Site areas to 0.1 m² as the page shows them, district areas to 1 m². Counts are unchanged."""
    return {k: round(values[k], 1) if kind == "site" else round(values[k]) for k in KEYS[kind]}


def measure(get):
    """Read every checked value from a running service with the private study installed."""
    first = get(SITE)
    if not first["release"]["study"]:
        raise SystemExit("The running service has no flood study. Start it with ADDR_LOCAL_FLOOD_STUDY=1.")
    count = lambda endpoint: get(endpoint)["totals"]["sites"]
    return {
        "study": first["release"]["study"],
        "site": rounded("site", first["site"]),
        "totals": rounded("totals", get("/sites?limit=1")["totals"]),
        "selections": {"lotOnly": count("/sites?ground=lotOnly&flood=either&limit=1"), "worked": count(WORKED),
                       "boundary": count("/sites?review=boundary&limit=1")},
    }


def load(study):
    """Return the recorded values for this study release. A missing or partial file fails the check."""
    path = location()
    if not path.is_file():
        raise SystemExit(f"The flood study is installed but {path} is missing. "
                         "Record it with: python -m scripts.ml.study_expected --record")
    data = json.loads(path.read_text())
    if data.get("study") != study:
        raise SystemExit(f"{path} was recorded from a different flood study release. Review the new one, then record it again.")
    for kind, keys in KEYS.items():
        if any(type(data.get(kind, {}).get(k)) not in (int, float) for k in keys):
            raise SystemExit(f"{path} is incomplete under {kind}. Record it again.")
    return data


def record(get, *, replace=False):
    path = location()
    if path.exists() and not replace:
        raise SystemExit(f"{path} already exists. Add --replace to overwrite it.")
    inside = path.resolve()
    if inside.is_relative_to(ROOT) and not inside.is_relative_to(ROOT / "data"):
        raise SystemExit("Keep the study values under data/ or outside the repo, so they can't be committed.")
    data = measure(get)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    path.chmod(0o600)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", action="store_true", required=True, help="Write the values from the running private build")
    parser.add_argument("--replace", action="store_true", help="Overwrite the values recorded earlier")
    args = parser.parse_args()
    from .verify_property_api import get
    path = record(get, replace=args.replace)
    print(f"Recorded {path}. The checks now trust these values, so compare them with a reviewed source first.")


if __name__ == "__main__":
    main()
