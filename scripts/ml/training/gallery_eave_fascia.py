"""Local, read-only comparison of photo registration, final output and review proposals."""

import json
import os
from pathlib import Path

from shapely import Polygon

from . import gallery_eave_layers as ui
from . import review_eave_fascia as review
from .collect_eave_shadow_join import archive, digest, old, read
from .reserve_eave_fascia import OUT, WORK

run = review.run
first = run.replay.run.parent.first


def photo(path, sha):
    return {**ui.photo(path, sha), "src": os.path.relpath(path, OUT)}


def changed_bounds(p, q):
    # Numerical slivers at untouched corners should not choose the zoom.
    diff = p.symmetric_difference(q)
    large = max(getattr(diff, "geoms", [diff]), key=lambda s: s.area)
    return large.bounds


def local():
    names = {r["code"]: r for r in read(archive.PRIOR / "extent.json")["audit"]}
    marks = read(review.PLAN)["cases"]
    scores = read(OUT / "review-scores.json")
    book = read(first.FRAMES)["rows"]
    wide = read(archive.OLD / "wide.json")["id"]
    raw = read(run.replay.run.LOCAL)
    reg = read(review.photos.REG)
    flags = read(OUT / "flags.json")["rows"]
    for ent, z, (_, truth, meta), f in zip(
        raw, read(OUT / "outlines.json"), archive.prior.score.local_targets(), flags, strict=True
    ):
        r = ent["input"]
        k = r["code"]
        n = names[k]["number"]
        if k != meta["code"] or z["code"] != k or f["code"] != k:
            raise ValueError("Different cases")
        m = reg[k]
        uid = str(n or k)
        item = marks.get(uid, {})
        src = old.original(r, book, wide)
        original = Path("data/scenes") / m["scene"] / (m["source"] + ".png")
        prev = run.replay.run.parent.apply(r)
        orig = Polygon(prev["after"], r["holes"])
        auto = Polygon(z["ring"], r["holes"])
        proposal = Polygon(item["ring"]) if "ring" in item else None
        v = run.replay.earlier.metric.local(r, truth)["values"]
        metrics = dict(
            prior=v["before"],
            auto=v["before"],
            draft=v["after"] if n != 224 else scores["adjacent"]["trace"],
        )
        edits = meta["group"] == "edited"
        offset = item.get("preview")
        raw_fit = m["status"] in ("offset", "close")
        shift = offset["px"] if offset else m.get("px") if raw_fit else None
        detail = changed_bounds(orig, proposal) if proposal else None
        if "visible" in item:
            shift = m["px"]
        title = names[k]["title"] or "Local review"
        if n == 221:
            title = "Cambridge · Pale roof by the trees"
        if n == 224:
            title = "Cambridge · Adjoining grey roof"
        yield dict(
            uid=uid,
            title=title,
            group="Human edit" if edits else "Accepted control",
            flags=f["flags"],
            source=photo(original, m["source"]),
            mat=m["transform"],
            preview=offset,
            dx=shift,
            fit=m["status"],
            g=r["g"],
            old=ui.rings(orig),
            auto=ui.rings(auto),
            draft=ui.rings(proposal) if proposal else None,
            visible=item.get("visible"),
            ref=ui.rings(truth),
            detail=detail,
            state=z["action"],
            metrics=metrics,
            **photo(src, r["sha"]),
        )


def swiss():
    pred = read(run.replay.run.PRED)
    scores = read(WORK / "final-scores.json")
    for group, items in read(run.PRED).items():
        if group == "local":
            continue
        imgs = {x["id"]: x for x in old.source(group)}
        for z, x, m in zip(items, pred[group], scores[group], strict=True):
            r = x["input"]
            code = z["code"]
            if r["code"] != code or code != m["code"]:
                raise ValueError("Unpaired")
            a, b = m["values"]["strict"], m["values"]["after"]
            if (
                a["cut"] == b["cut"]
                and not b["falseCut"]
                and z["action"] != "review"
                and not m["values"]["unguarded"]["falseCut"]
            ):
                continue
            uid = code[3:11]
            intact = r["kind"] == "intact"
            path = Path(imgs[code]["image"]["path"])
            p = Polygon(run.replay.run.parent.apply(r)["after"])
            q = Polygon(z["ring"])
            y = Polygon(imgs[code]["eave"]["ring"])
            draft = Polygon(r["after"])
            detail = changed_bounds(Polygon(r["before"]), draft)
            yield dict(
                uid=uid if intact else uid + "-s",
                title=group.capitalize()
                + " · "
                + ("Intact eave" if intact else "Simulated 40 cm error"),
                group="Swiss replay",
                state=z["action"],
                g=r["g"],
                old=ui.rings(p),
                auto=ui.rings(q),
                ref=ui.rings(y),
                draft=ui.rings(draft),
                detail=detail,
                metrics=dict(
                    prior=a,
                    auto=b,
                    draft=run.replay.earlier.metric.local(r, y)["values"]["after"],
                ),
                **photo(path, r["sha"]),
            )


def run_gallery():
    records = [*local(), *swiss()]
    readers = read(OUT / "reader.json")
    order = [
        "312",
        "310",
        "224",
        "221",
        "92984472",
        "E353C78E",
        "EE5DADD2",
        "50A289F4",
        "0385DB38",
        "91",
        "227",
        "238",
    ]
    for z in records:
        z["reader"] = readers.get(z["uid"].removesuffix("-s"))
    records.sort(
        key=lambda r: (
            order.index(r["uid"])
            if r["uid"] in order
            else 100
            + int(r["group"] == "Accepted control") * 2
            + int(r["group"] == "Swiss replay")
        )
    )
    if len({r["uid"] for r in records}) != len(records):
        raise ValueError("Duplicate review")
    text = Path(__file__).with_name("show_eave_fascia.html").read_text()
    (OUT / "index.html").write_text(
        text.replace(
            "__RECORDS__",
            json.dumps(records, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c"),
        )
    )
    print(len(records), digest(OUT / "index.html"))


if __name__ == "__main__":
    run_gallery()
