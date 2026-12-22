"""Build the local read-only roof inspector and printable machine report from sealed events."""

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from PIL import Image
from shapely import Polygon

from . import judge_eave_observer as judge
from . import predict_eave_observer as p
from .capture_eave_observer import OUT, PREV, WORK, digest, read


def link(f):
    return os.path.relpath(f, OUT)


def independent():
    roster = read(WORK / "roster.json")
    reads = read(WORK / "independent.json")
    indexed = {r["code"]: r for r in reads}
    if set(indexed) != set(roster) or len(reads) != len(roster):
        raise ValueError("Missing local read")
    return {v: indexed[k] for k, v in roster.items()}


def compile_rows():
    judge.verify()
    for f, h in read(OUT / "judgement.json")["files"].items():
        if digest(f) != h:
            raise ValueError(f)
    manual = {r["number"]: r for r in read(judge.REVIEW)}
    trial = read(judge.TRIAL)
    local = independent()
    src = {
        r["sha"]: r["photo"]
        for r in (read(p.fit.side.fit.SPLIT)["rows"] | read(p.fit.CAT)).values()
    }
    sheet = []
    adjudication = []
    for r, m, s in zip(read(p.PRED), trial, read(judge.shift.PRED), strict=True):
        n = m["number"]
        if m["code"] != r["code"] or m["kind"] != r["kind"]:
            raise ValueError("Row drift")
        r["drawings"]["shift"] = s["shape"]
        if r["kind"] == "local":
            info = manual[n]
            src[r["sha"]] = str(PREV / info["photo"])
            m.update(
                title=info["title"].replace("Unit Unit ", "Unit "),
                link=info.get("link"),
                note=info["note"],
                confidence=info["confidence"],
            )
        elif r["kind"] == "transfer":
            m.update(title="Canberra")
        else:
            m.update(title="Mooroolbark · " + r["kind"])
        photo = Path(src[r["sha"]])
        if digest(photo) != r["sha"]:
            raise ValueError("Photo drift")
        if n in local and r["kind"] == "local":
            entry = local.pop(n)
            with Image.open(photo) as im:
                if hashlib.sha256(im.convert("RGB").tobytes()).hexdigest() != entry["sha"]:
                    raise ValueError(n)
            m["second"] = entry["note"] + " " + entry["uncertain"]
            if entry["points"]:
                y = Polygon(entry["points"])
                if (
                    entry["confidence"] == "low"
                    or len(entry["points"]) != 4
                    or not y.is_valid
                    or y.area <= 0
                ):
                    raise ValueError(n)
                roof = judge.POLY(r["drawings"]["before"])
                values = {
                    tag: judge.measure(roof, judge.POLY(z), y, r["g"])
                    for tag, z in r["drawings"].items()
                }
                m["targets"]["second"] = dict(
                    truth=judge.DUMP(y), values=values, **judge.diagnose(r, y, values)
                )
                adjudication.append(
                    dict(
                        number=n,
                        values=values,
                        shifted=s["status"] == "shift",
                        confidence=entry["confidence"],
                    )
                )
        sheet.append(dict(**r, photo=link(photo.resolve()), shift=s, review=m))
    if local:
        raise ValueError("Unpaired blind")
    selection = [r for r in adjudication if r["shifted"]]
    audit = dict(
        challenged=len(read(WORK / "roster.json")),
        eligible=len(adjudication),
        shifted=len(selection),
        metrics=judge.metrics(adjudication) if adjudication else {},
        subset=judge.metrics(selection) if selection else {},
        rows=adjudication,
        source=digest(WORK / "independent.json"),
    )
    p.fit.seal(OUT / "local-read.json", audit)
    return sheet, audit


def tuning():
    from shapely.geometry import shape

    fit = read(p.fit.FIT)
    info = read(OUT / "ablation.json")
    if info["fit"] != digest(p.fit.FIT):
        raise ValueError("Training mismatch")
    for k, r in fit["arms"].items():
        curves = info["arms"][k]
        curves["selected"] = r["selected"]
        curves["layers"] = r["layers"]
        curves["epochs"] = [
            {q: t[q] for q in ("trainLoss", "loss", "mae", "p90", "failures", "rate", "gradNorm")}
            for t in r["epochs"]
        ]
    # Zero-based IDs follow the same oriented traversal as ribbons(), including concave eaves.
    sources = read(p.fit.side.fit.SPLIT)["rows"]
    marks = read(p.fit.side.fit.MARKS)["rows"]
    for case in info["persistent"]:
        key, idx = case["edge"].split("/")
        label = marks[key]
        src = sources[label["source"]]
        if label["role"] != "calibration" or label["sha"] != digest(src["photo"]):
            raise ValueError("Training evidence is not a validation image")
        a, _, n, _ = p.events.spans(shape(label["full"]))
        i = int(idx)
        slot = fit["validation"].index(case["edge"])
        case.update(
            points=a[[i, (i + 1) % len(a)]].tolist(),
            normal=(n[i] / src["g"]).tolist(),
            photo=link(src["photo"]),
            note=label["note"],
        )
        for arm, log in fit["arms"].items():
            case[arm]["signed"] = log["epochs"][log["selected"] - 1]["signedM"][slot]
    return info


def main():
    sheet, audit = compile_rows()
    summary = read(OUT / "comparison.json")
    votes = Counter(r["stages"]["sam"]["reason"] for r in sheet if r["kind"] == "local")
    data = dict(
        rows=sheet,
        summary=summary,
        local=audit,
        fit=tuning(),
        guard=votes,
        calibration=read(p.RULES),
        alignment=read(judge.shift.LOCK),
        lock=digest(p.LOCK),
    )
    template = Path(__file__).with_suffix(".html")
    if template.exists():
        html = template.read_text().replace(
            "__PACKET__",
            json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"),
        )
        (OUT / "index.html").write_text(html)
    print("read", len(sheet), audit["eligible"], audit["shifted"])
    for key in ("before", "sam", "shift"):
        print(key, audit["subset"].get(key))


if __name__ == "__main__":
    main()
