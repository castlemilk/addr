"""Compare two releases against identical external shop references, including unmatched addresses."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from scripts.ml import fieldwork_review as fw


def load(path):
    return json.loads(path.read_bytes())


def compare(previous, current, corrections, receipts):
    for key in ("extract_sha256", "proposals_sha256", "reviews_sha256"):
        if previous[key] != current[key]:
            raise ValueError(f"The scoring inputs changed: {key}")
    old = {r["pfi"]: r for r in previous["rows"]}
    candidates = {f["id"]: f for f in corrections["features"]}
    live = {r["pfi"]: r for r in receipts["items"]}
    if set(candidates) != set(live) or set(old) != {r["pfi"] for r in current["rows"]}:
        raise ValueError(
            "Different addresses in the paired releases or Fieldwork receipts"
        )
    rows = []
    for new in current["rows"]:
        pfi = new["pfi"]
        prior = old[pfi]
        for key in (
            "address",
            "way",
            "version",
            "external_status",
            "before_iou",
            "batch",
        ):
            if prior.get(key) != new.get(key):
                raise ValueError(f"Changed benchmark match for {pfi}: {key}")
        before, after = prior.get("after_iou"), new.get("after_iou")
        row = {
            "pfi": pfi,
            "address": new["address"],
            "in_original_batch": new["batch"],
            "in_correction_batch": pfi in candidates,
            "osm_way": new.get("way"),
            "before_iou": before,
            "after_iou": after,
            "delta_pp": (after - before) * 100 if before is not None else None,
            "reference_status": new["external_status"],
        }
        if pfi in candidates:
            feature = candidates[pfi]
            ref = live[pfi]
            if (
                ref["child"]
                != f"commercial-correction-{pfi}-{fw.sha256(fw.canonical(feature))[:12]}"
            ):
                raise ValueError("Published geometry differs from the scored geometry")
            props = feature["properties"]
            row.update(
                parent_area_m2=props["beforeAreaM2"],
                area_after_m2=props["areaM2"],
                human_status=ref["humanStatus"],
                reason=props["reason"],
                uncertainty=props["uncertainty"],
                fieldwork=ref["url"],
            )
        elif before != after:
            raise ValueError(f"Control address {pfi} changed outside this release")
        rows.append(row)

    def summary(group):
        matched = [r for r in group if r["before_iou"] is not None]

        def metric(key):
            values = [r[key] for r in matched]
            return {
                "mean": mean(values) if values else None,
                "at_least_half": sum(v >= 0.5 for v in values),
            }

        return {
            "total": len(group),
            "matched": len(matched),
            "before": metric("before_iou"),
            "after": metric("after_iou"),
            "improved": sum(r["delta_pp"] > 0 for r in matched),
            "declined": sum(r["delta_pp"] < 0 for r in matched),
        }

    return {
        "changed": summary([r for r in rows if r["in_correction_batch"]]),
        "original": summary([r for r in rows if r["in_original_batch"]]),
        "combined": summary(rows),
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "current", "corrections", "receipts", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    a = parser.parse_args()
    result = compare(
        load(a.previous), load(a.current), load(a.corrections), load(a.receipts)
    )
    a.out.mkdir(parents=True, exist_ok=True)
    fw.write_json(a.out / "round-metrics.json", result)
    keys = dict.fromkeys(k for row in result["rows"] for k in row)
    with (a.out / "shop-comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, keys, extrasaction="raise")
        writer.writeheader()
        writer.writerows(result["rows"])
    for k in ("changed", "original", "combined"):
        print(k, result[k])
