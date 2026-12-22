"""Score sealed drawings only. Keep inferred roles separate from human edits."""

import argparse
import base64
import gzip
import json
from collections import defaultdict
from unittest.mock import patch

from . import evaluate_side_pitches as study
from .evaluate_side_pitches import FRESH, OUT, WORK, digest, judge, read, write
from .joint_pitch_review import photo


def load(blind):
    sig = study.fingerprint()
    checked = read(study.seal(blind))
    if checked["version"] != sig:
        raise ValueError("Changed inference")
    if blind:
        manifest = read(OUT / "sample.json")
        rows = study.jobs(True)["unseen"]
        for row in rows:
            root = FRESH / row["tile"]
            if not (root / row["region"] / "answers.json").exists():
                raise ValueError("Missing survey")
        for tile, sha in manifest["answers"].items():
            if digest(next((FRESH / tile).glob("*/answers.json"))) != sha:
                raise ValueError("Survey changed")
        rows = sorted(rows, key=lambda r: r["tile"])
    else:
        with gzip.open(study.ARCHIVE) as f:
            rows = list(map(json.loads, f))
    if len(rows) != len(checked["files"]) or set(checked["files"]) != {r["id"] for r in rows}:
        raise ValueError("Missing roofs")
    signed = judge.local_answers()
    for row in rows:
        uid = row["id"]
        file = WORK / "outputs" / (uid + ".json")
        if digest(file) != checked["files"][uid]:
            raise ValueError("Prediction changed " + uid)
        z = read(file)
        if blind:
            with patch.object(judge, "WORK", FRESH / row["tile"]):
                c = judge.format_case(row, z, {}, {})
            c.update(
                unseen=True,
                sourceTown=row["region"],
                noPair=[],
                examples=False,
                newCandidates=[],
                roleReviews={},
                suggestions=[],
                beforeRing=z["ring"],
                fittedRing=z["ring"],
            )
        else:
            c = study.study.historical(row, z, signed)
            c.pop("rejectedFit", None)
        if z["sha"] != c["sha"]:
            raise ValueError("Changed photograph")
        c.update(
            batch=z["part"],
            abstained=z["abstained"],
            side=z["side"],
            oldReturns=z["oldReturns"],
            info=dict(returns=z["returns"], joint=z["joint"], alignment=z["alignment"]),
        )
        # Do not advertise stale candidate decisions from the earlier model.
        for key in ("checks", "rejectedStop", "candidateAudit", "alternateLine", "nomination"):
            c.pop(key, None)
        c.update(
            changes=[],
            roleReviews=(c["side"] or {}).get("review", {}),
            newCandidates=[],
            noPair=[],
            suggestions=[],
        )
        if z["side"]:
            a = {v["id"]: v for v in c["before"]["lines"]}
            b = {v["id"]: v for v in c["after"]["lines"]}
            c["changes"] = [
                dict(
                    id=k,
                    kind="photographed valley" if v["kind"] == "valley" else "fitted ridge",
                    points=v["points"],
                )
                for k, v in b.items()
                if a.get(k) != v
            ]
            if not c["changes"]:
                c["changes"] = [
                    dict(id=k, kind="role to review", points=v["points"])
                    for k, v in a.items()
                    if k not in b
                ]
        left, right = [set(c[k]["score"]["matchIndices"]) for k in ["before", "after"]]
        c.update(
            recovered=sorted(right - left),
            lost=sorted(left - right),
            withNomination=dict(score=c["after"]["score"]),
        )
        if c["changes"]:
            print(
                c["name"],
                c["batch"],
                c["side"]["mode"],
                *[
                    tuple(round(c[k]["score"][m], 3) for m in ["misses", "false", "coveredM"])
                    for k in ("before", "after")
                ],
                flush=True,
            )
        yield c


def report(rows):
    groups = defaultdict(list)
    for c in rows:
        label = c["group"] if c["batch"] == "test" else c["batch"]
        groups[label].append(c)
        if c["group"] == "signed-fold-test":
            groups["registered"].append({**c, **c.get("aligned", {})})
        if c["changes"] or c["id"] in study.study.PROTECT:
            groups[c["id"]].append(c)
        if c.get("targeted") and c["id"].split("-")[0] in [
            "ID_F903FD4A",
            "ID_5F8D445A",
            "ID_C84EE7D8",
            "ID_A1BC1C19",
        ]:
            groups["four_rejected"].append(c)
        if c["batch"] in ("extension", "unseen"):
            groups[label + "-" + str(c["before"].get("family"))].append(c)
    results = {
        k: dict(
            **study.study.aggregate(batch),
            recovered=sum(len(c["recovered"]) for c in batch),
            lost=sum(len(c["lost"]) for c in batch),
            abstained=sum(c["abstained"] for c in batch),
        )
        for k, batch in groups.items()
    }
    for key in (
        "four_rejected",
        "crossings",
        "extension",
        "balanced",
        "fresh",
        "unseen",
        "registered",
        "controls",
    ):
        if key in results:
            print(key, results[key], flush=True)
    return results


def audit_changes(rows, dest):
    """A valley gain can hide damage to another role. Rescore all changed survey roofs."""
    metrics = {}
    for c in rows:
        if not c["changes"] or c["group"] != "survey":
            continue
        uid = c["id"]
        if c["batch"] == "unseen":
            folder = FRESH / c["tile"] / c["sourceTown"]
        else:
            folder = photo(c).parent
        refs, _, _, _ = judge.surveyed(c, folder)
        detail = dict(batch=c["batch"], mode=c["side"]["mode"])
        for role in ["ridge", "hip", "valley"]:
            pair = {}
            for key in ["before", "after"]:
                lines = judge.metric_lines(
                    [v for v in c[key]["lines"] if v["kind"] == role], c["g"]
                )
                s = judge.measure(refs[role], lines)
                if role == "valley" and s["matches"] != c[key]["score"]["matchIndices"]:
                    raise ValueError("Reference mismatch for " + uid)
                pair[key] = dict(
                    n=s["marked"],
                    misses=s["marked"] - len(s["matches"]),
                    false=s["drawn"] - len(s["matches"]),
                    covered=s["coveredM"],
                    marked=s["markedM"],
                    unsupported=s["unsupportedM"],
                )
            detail[role] = pair
        metrics[uid] = detail
        c["foldAudit"] = detail
    write(dest / "changed-lines.json", metrics)


def render(rows, blind):
    summary = report(rows)
    dest = OUT if blind else WORK / "preview"
    dest.mkdir(parents=True, exist_ok=True)
    audit_changes(rows, dest)
    if blind:
        from .audit_side_pitches import review

        review(rows, summary)
    file = dest / "cases.jsonl.gz"
    file.write_bytes(
        gzip.compress(
            "".join(
                json.dumps(c, separators=(",", ":"), allow_nan=False) + "\n" for c in rows
            ).encode(),
            mtime=0,
        )
    )
    write(
        dest / "comparison.json",
        dict(
            groups=summary,
            casesSha256=digest(file),
            replay=digest(study.seal(False)),
            fresh=digest(study.seal(True)) if blind else None,
        ),
    )
    judge.write_register(rows, destination=dest, mode="sidepitches")
    index = read(study.ARCHIVE.parent / "fresh-index.json")
    picks = []
    photos = {}
    for c in rows:
        if c.get("unseen"):
            index[c["id"]] = dict(region=c["sourceTown"], sha=c["sha"], tile=c["tile"], unseen=True)
        if not (
            c["changes"]
            or c["id"] in study.study.PROTECT
            or c.get("targeted")
            or c.get("sarnen")
            or (
                c.get("unseen")
                and any(r["sharedFit"] or r["eaveOptions"] for r in c.get("remaining", []))
            )
        ):
            continue
        path = (
            FRESH / c["tile"] / c["sourceTown"] / (c["id"] + ".png")
            if c.get("unseen")
            else photo(c)
        )
        if digest(path) != c["sha"]:
            raise ValueError("Review image changed")
        picks.append(c)
        photos[c["id"]] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
    write(dest / "fresh-index.json", index)
    blob = json.dumps(
        dict(model="sidepitches", cases=picks, photos=photos),
        separators=(",", ":"),
        allow_nan=False,
    ).replace("<", r"\u003c")
    html = (OUT.parent / "wider-valley-validation/review.html").read_text()
    if html.count("const embedded = null;") != 1:
        raise ValueError("Changed template")
    (dest / "review.html").write_text(
        html.replace("const embedded = null;", "const embedded = " + blob + ";")
    )
    print(len(rows), "total", len(picks), "embedded")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fresh", action="store_true")
    blind = p.parse_args().fresh
    cases = list(load(False))
    if blind:
        cases.extend(load(True))
    render(cases, blind)
