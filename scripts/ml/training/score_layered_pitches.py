"""Score sealed drawings only. Keep inferred roles separate from human edits."""

import argparse
import base64
import gzip
import json
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from . import evaluate_layered_pitches as study
from . import score_side_pitches as old
from .layered_pitch_sources import ARCHIVE as FRESH
from .layered_pitch_sources import BASE, OUT, WORK, digest, previous, read, write

judge = previous.judge


def photo(c):
    if c.get("unseen") or c.get("reserved"):
        return FRESH / c["tile"] / c["sourceTown"] / (c["id"] + ".png")
    return old.photo(c)


def layer(c, rgb):
    detail = study.model.core.geo.image.edge.enhanced(rgb)
    ink = study.model.core.layers(SimpleNamespace(detail=detail, g=c["g"]))[:, :, 0]
    ok, png = cv2.imencode(".png", np.clip(128 + 48 * ink, 0, 255).astype("uint8"))
    if not ok:
        raise ValueError("Cannot encode contrast layer")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def load(blind):
    sig = study.version()
    checked = read(study.seal(blind))
    if checked["version"] != sig:
        raise ValueError("Changed inference")
    if blind:
        manifest = read(OUT / "sample.json")
        rows = study.datasets(True)["reserved"]
        for row in rows:
            root = FRESH / row["tile"]
            if not (root / row["region"] / "answers.json").exists():
                raise ValueError("Missing survey")
        for tile, sha in manifest["answers"].items():
            if digest(next((FRESH / tile).glob("*/answers.json"))) != sha:
                raise ValueError("Survey changed")
        rows = sorted(rows, key=lambda r: r["tile"])
    else:
        with gzip.open(BASE) as f:
            rows = list(map(json.loads, f))
    if len(rows) != len(checked["files"]) or set(checked["files"]) != {r["id"] for r in rows}:
        raise ValueError("Missing roofs")
    signed = judge.local_answers()
    for row in rows:
        uid = row["id"]
        file = study.PRED / (uid + ".json")
        if digest(file) != checked["files"][uid]:
            raise ValueError("Prediction changed " + uid)
        z = read(file)
        if blind:
            with patch.object(judge, "WORK", FRESH / row["tile"]):
                c = judge.format_case(row, z, {}, {})
            c.update(
                reserved=True,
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
            layer=z["layer"],
            side={"mode": z["layer"]["method"]} if z["layer"] else None,
            nativeRoute=z["nativeRoute"],
            oldReturns=z["oldReturns"],
            info=dict(
                returns=z["returns"],
                joint=z["layer"] if (z["layer"] or {}).get("sharedPoint") else z["joint"],
                alignment=z["alignment"],
            ),
        )
        if z["before"] == z["native"]:
            c["native"] = dict(score=c["before"]["score"])
        else:
            truth, complete = signed.get(
                uid,
                (dict(valley=(np.array(c["reference"]) * z["g"]).tolist(), ridge=[], hip=[]), True),
            )
            lines = judge.metric_lines(
                [v for v in z["native"]["lines"] if v["kind"] == "valley"], z["g"]
            )
            c["native"] = dict(
                score=judge.score(truth, lines, complete), lines=z["native"]["lines"]
            )
        # Do not advertise stale candidate decisions from the earlier model.
        for key in (
            "remaining",
            "foldAudit",
            "checks",
            "rejectedStop",
            "candidateAudit",
            "alternateLine",
            "nomination",
        ):
            c.pop(key, None)
        c.update(
            changes=[],
            roleReviews=(c["layer"] or {}).get("review", {}),
            newCandidates=[],
            noPair=[],
            suggestions=[],
        )
        if z["layer"]:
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
            a = {**c, **c.get("aligned", {})}
            if c.get("nativeRoute"):
                raise ValueError("Score native registration explicitly")
            groups["registered"].append({**a, "native": a["before"]})
        if (
            c["changes"]
            or c.get("retained")
            or c["id"] in study.study.PROTECT
            or c["id"].startswith(("ID_E2ACC819-", "ID_863FAE22-"))
        ):
            groups[c["id"]].append(c)
        if c.get("targeted") and c["id"].split("-")[0] in [
            "ID_F903FD4A",
            "ID_5F8D445A",
            "ID_C84EE7D8",
            "ID_A1BC1C19",
        ]:
            groups["four_rejected"].append(c)
        if c["batch"] in ("extension", "unseen", "reserved"):
            groups[label + "-" + str(c["before"].get("family"))].append(c)
    results = {
        k: dict(
            **study.study.aggregate(batch),
            native=study.study.aggregate([{**c, "after": c["native"]} for c in batch])["after"],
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
        "reserved",
        "registered",
        "controls",
    ):
        if key in results:
            print(
                key,
                [
                    (a, *(results[key][a][k] for k in ["misses", "false", "coveredM"]))
                    for a in ("before", "native", "after")
                ],
                flush=True,
            )
    return results


def render(rows, blind):
    earlier = OUT / "first-pass/changed-lines.json"
    first = read(earlier) if earlier.exists() else {}
    for c in rows:
        old_check = first.get(c["id"])
        if old_check and old_check["mode"] == "template review" and not c.get("layer"):
            c["retained"] = old_check["valley"]["after"]
    summary = report(rows)
    dest = OUT if blind else WORK / "preview"
    dest.mkdir(parents=True, exist_ok=True)
    original = old.photo
    with patch.object(old, "photo", lambda c: photo(c) if c.get("reserved") else original(c)):
        old.audit_changes(rows, dest)
    if blind:
        from .audit_layered_misses import review

        review(rows, summary)
    index = read(previous.OUT / "fresh-index.json")
    picks = []
    photos = {}
    for c in rows:
        if c.get("reserved"):
            index[c["id"]] = dict(region=c["sourceTown"], sha=c["sha"], tile=c["tile"], unseen=True)
        if not (
            c["changes"]
            or c.get("retained")
            or c["id"] in study.study.PROTECT
            or c.get("targeted")
            or c.get("sarnen")
            or c.get("nativeRoute")
            or c.get("alternateLine")
            or c["id"].startswith(("ID_E2ACC819-", "ID_863FAE22-"))
        ):
            continue
        path = photo(c)
        c["lighting"] = layer(c, cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB))
        if digest(path) != c["sha"]:
            raise ValueError("Review image changed")
        picks.append(c)
        photos[c["id"]] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
    write(dest / "fresh-index.json", index)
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
    judge.write_register(rows, destination=dest, mode="layeredpitches")
    blob = json.dumps(
        dict(model="layeredpitches", cases=picks, photos=photos),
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
