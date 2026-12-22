"""Browser comparison of photographed pixels, including rejected suggestions and adverse cases."""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import Polygon
from shapely.affinity import translate

from . import isolate_eave_ownership as final
from . import local_eave_routing as archive
from .reserve_eave_ownership import (
    LOCAL,
    OUT,
    PRIOR,
    SPLIT,
    STREET,
    WORK,
    bank,
    digest,
    read,
    save,
)

NOTES = {
    243: (
        "243 · The two white panels",
        "Two review records describe the same roof. Continuing the left and lower eaves recovers 14.22 m². The dark strip could be an open gap. Keep the two panels separate for surface review.",
    ),
    226: (
        "226 · Return beside the driveway",
        "The trial recovers 5.63 m² at the left return. Its inner end is still 53 cm from the edit. A white rim continues farther left than both drawings. Check whether that strip belongs to the same cover.",
    ),
    229: (
        "229 · Bright cover at the back",
        "The withheld outline extends 5.64 m² beyond the edit. It follows the visible lower edge of the white sheet more closely, but the opposite edge also looks offset. Check the whole roof before extending one side.",
    ),
    315: (
        "65 Cambridge Road · Poolside return",
        "The first trial cut into the stepped roof. The new check holds that cut for review.",
    ),
    232: (
        "232 · Cream roof beside the car park",
        "The older proposal reaches the first widening and scores 79.62%. Its end remains uncertain. Use the wider photo to check the return. It earns no credit in this trial.",
    ),
    308: (
        "22 Cambridge Road · Rear cover",
        "A dark rear section continues past the existing line. The adjoining surface and the tree on the right make the end uncertain. The model still misses it.",
    ),
    227: (
        "227 · Separate roof levels",
        "The earlier correction and its separate surfaces are unchanged.",
    ),
    238: ("238 · Garage", "The earlier garage correction is unchanged."),
    245: (
        "245 · Pale cover between two roofs",
        "A bright strip could be flashing. The model has no confident new stop here.",
    ),
    309: (
        "16A Greenville Street · Recess under foliage",
        "The setback is preserved. The tree hides part of the eave.",
    ),
}
ADVERSE = {
    "F9DAD141": "Extending the two sides went past a small step in the white rim. The outline adds 3.28 m² outside the survey and still misses the 35 cm limit.",
    "85002EC2": "The earlier wing route projected beyond the short end. The roof also reaches the edge of the photo. The final check keeps the input.",
    "A4470E8A": "The earlier wing route included the blue cover beside the parked car. It is outside the surveyed upper roof.",
    "6C51EA97": "The restored side reaches slightly past the survey. The worst remaining gap is 40 cm.",
    "820F7C33": "The new return extends 2.82 m² beyond the target. A visible lower surface may be confusing the edge.",
}


def photo(path, sha):
    if digest(path) != sha:
        raise ValueError(("Wrong aerial", path))
    with Image.open(path) as im:
        w, h = im.size
    return dict(src=os.path.relpath(path, OUT), w=w, h=h)


def rings(p, pad=0):
    return [(np.asarray(a.coords) + pad).round(4).tolist() for a in (p.exterior, *p.interiors)]


def item(r, y, scores, pad=0, suggestion=None):
    old = Polygon(r["before"], r.get("holes", []))
    changed = "trial" in r["actions"]
    q = Polygon(r["actions"]["trial"]) if changed else old
    draft = None
    if suggestion is not None:
        shape, score = suggestion
        draft = dict(rings=rings(Polygon(shape), pad), score=score)
    elif not changed and "prior" in r["actions"]:
        draft = dict(rings=rings(Polygon(r["actions"]["prior"]), pad), score=scores["prior"])
    after = scores["trial"]
    return dict(
        old=rings(old, pad),
        now=rings(q, pad),
        ref=rings(y, pad),
        draft=draft,
        before=scores["input"],
        after=after,
        changed=changed,
        status=(
            "Within 35 cm"
            if after["maxM"] <= 0.35
            else "Partial recovery"
            if changed
            else "Review needed"
        ),
        alert=after["maxM"] > 0.35,
    )


def reviewed():
    packet = read(OUT / "packet.json")
    cache = WORK / "blind.json"
    out = OUT / "blind.json"
    source = read(out if out.exists() else cache)
    if {r["code"] for r in source} != set(packet) or len(source) != len(packet):
        raise ValueError("Incomplete reads")
    result = {}
    for r in source:
        a = packet[r["code"]]
        if a["sha"] != r["sha"]:
            raise ValueError("Wrong blind image")
        result[a["uid"]] = r
    save(out, source)
    return result


def mooroolbark(scores):
    reads = reviewed()
    ref = {r["id"]: r for r in read(LOCAL / "local-labels.json")}
    labels = {v["code"]: v for v in read(PRIOR / "extent.json")["audit"]}
    start = {v["code"]: v for v in read(PRIOR / "predictions.json")["local"]}
    drafts = {v["code"]: v for v in read(final.check.LOCAL_ROWS)}
    first = {v["code"]: v["values"]["first"] for v in read(OUT / "comparison.json")["local"]}
    source = read(archive.parts.PREV / "predictions.json")["rows"]
    cases = read(final.RECORD)
    order = [*NOTES, 76, 88, 135, 136]

    def priority(a):
        n = labels[a["code"]]["number"]
        return order.index(n) if n in order else 30 + (n or 500)

    for r in sorted(cases, key=priority):
        k = r["code"]
        n = labels[k]["number"]
        z = ref[k]
        y = translate(Polygon(z["ring"], z["holes"]), *start[k]["origin"])
        pad = r["pad"]
        path = (
            WORK.parent / "eave-routing/extent/chips" / (k + ".png")
            if pad
            else archive.parts.PREV / source[k]["frame"]["src"]
        )
        guide = reads.get(k)
        if guide and guide["sha"] != r["sha"]:
            if not pad or guide["sha"] != start[k]["frame"]:
                raise ValueError("Blind registration")
            # The sealed wide crop contains the original chip unchanged at this offset.
            with (
                Image.open(path) as wide,
                Image.open(archive.parts.PREV / source[k]["frame"]["src"]) as crop,
            ):
                if not np.array_equal(np.asarray(wide)[pad:-pad, pad:-pad], np.asarray(crop)):
                    raise ValueError("Wide frame changed")
            guide = dict(
                guide,
                points=(np.asarray(guide["points"]) + pad).tolist(),
                covers=[(np.asarray(e) + pad).tolist() for e in guide["covers"]],
            )
        title, note = NOTES.get(
            n, (f"{n} · " + labels[k]["title"] if n else "Corners 031 · Second record of 243", "")
        )
        proposal = drafts[k]["actions"].get("first")
        option = (proposal, first[k]) if proposal and "trial" not in r["actions"] else None
        if not note and option:
            note = "A change from the first trial was withheld to preserve the existing roof."
        if not note and guide:
            note = guide["uncertain"]
        if not note and not n:
            note = (
                "The same source object appears under 243. The accepted outline has not changed."
            )
        yield dict(
            uid=str(n or k),
            title=title,
            note=note,
            blind=guide,
            refName="Human edit" if z["group"] == "edited" else "Accepted outline",
            **photo(path, r["sha"]),
            **item(r, y, scores[k], pad, option),
        )
    for r in read(SPLIT)["street"]:
        path = STREET / (r["id"] + ".png")
        yield dict(
            uid=r["id"],
            title=r["address"].title(),
            old=r["rings"],
            now=r["rings"],
            ref=[],
            status="Photo only",
            alert=True,
            note="The starting outline is unverified."
            if r["rings"]
            else "The archive has no outline here.",
            **photo(path, r["chipSha256"]),
        )


def swiss(scores):
    rows = read(final.FIXED)
    missed = {v["id"]: v for v in read(OUT / "diagnosis.json")["rows"]}

    def card(r, record, site):
        y = bank.survey(record)[0]
        src = record["input"]["image"]
        k = r["code"]
        uid = record["input"]["id"][3:11]
        kind = r["kind"]
        if kind == "archived":
            info = missed[record["input"]["id"]]
            lower = []
            for level in record["reference"]["levels"][1:]:
                from shapely.geometry import shape

                piece = shape(level["outline"])
                for v in getattr(piece, "geoms", [piece]):
                    if v.geom_type == "Polygon":
                        lower.extend(rings(v))
            gap = info["fullGap"]
            extra = info["onLowerM2"]
            note = (
                f"The input describes the combined footprint. The benchmark measures only the upper roof. Lower surfaces account for {extra:.2f} m² of the excess. Across all levels the largest gap is {gap:.2f} m."
                if lower
                else "The archive uses a simplified footprint. The largest remaining gap exceeds 35 cm. The trial kept this line unchanged."
            )
            return dict(
                uid=k,
                title=f"{uid} · " + ("Two roof levels" if lower else "Simplified outline"),
                archived=True,
                lower=lower,
                refName="Upper roof" if lower else "Survey",
                note=note,
                **photo(Path(src["path"]), src["sha256"]),
                **item(r, y, scores[k]),
            )
        title = {
            "corner": "Hidden corner",
            "short": "Shortened edge",
            "wing": "Hidden wing",
            "intact": "Intact roof",
            "clean": "Intact roof",
        }[kind]
        sim = kind not in ("intact", "clean")
        return dict(
            uid=k,
            title=f"{uid} · {title}",
            sim=sim,
            refName="Survey",
            note=ADVERSE.get(
                uid,
                "A simulated omission on the original aerial."
                if sim
                else "A control with the original survey outline.",
            )
            + " "
            + site,
            **photo(Path(src["path"]), src["sha256"]),
            **item(r, y, scores[k]),
        )

    for name, stream, label in [
        ("replica", final.last.data(), "30-sheet check."),
        ("additional", final.check.hold.data(), "21-sheet check."),
        ("cities", final.check.run.fresh(), "Five-sheet check."),
    ]:
        for record in stream:
            a = rows[name][record["input"]["id"]]
            if isinstance(a, str):
                continue
            for r in a:
                if r["actions"] or (
                    name == "replica"
                    and r["kind"] == "archived"
                    and record["input"]["id"] in missed
                ):
                    yield card(r, record, label)
    history = {s: bank.roster(s) for s in (*final.check.run.prior.run.TEST, "repeat")}
    for r in rows["history"]:
        if r["actions"]:
            yield card(r, history[r["site"]][r["index"]][1], "Older replay.")


def sensitivity(entries):
    result = read(OUT / "stress.json")
    cache = WORK / "stress.json"
    if digest(cache) != result["lock"]:
        raise ValueError("Wrong stress test")
    source = read(cache)["rows"]
    labels = {
        v["code"]: str(v["number"] or v["code"]) for v in read(PRIOR / "extent.json")["audit"]
    }
    saved = {r["uid"]: r for r in entries}
    stress_records = read(final.RECORD)
    for item in result["changes"]:
        k = item["code"]
        v = next(r for r in source[k] if (r["kind"], r["i"]) == (item["kind"], item["i"]))
        base = saved[labels[k]]
        rec = next(a for a in stress_records if a["code"] == k)
        pad = rec["pad"]
        shift = v["kind"] == "shift"
        failed = item["trial"]["falseAdd"]
        desc = "Shifted outline" if shift else "Shortened side"
        note = (
            "The whole input was shifted by 1.50 m on the original aerial."
            if shift
            else "One side of the original outline was moved inward by 1 m."
        )
        if failed:
            note += " Despite a slightly better overlap, the new area fails the precision test. The opposite side is still offset."
        yield dict(
            uid=f"stress-{labels[k]}-{v['kind']}-{v['i']}",
            title=f"{labels[k]} · {desc} · Test {v['i'] + 1}",
            note=note,
            sim=True,
            src=base["src"],
            w=base["w"],
            h=base["h"],
            ref=base["old"],
            refName="Original control",
            old=rings(Polygon(v["before"], v["holes"]), pad),
            now=rings(Polygon(v["action"]), pad),
            before=item["before"],
            after=item["trial"],
            changed=True,
            status="False addition" if failed else "Simulated error",
            alert=failed,
        )


def main():
    report = read(final.RESULT)
    file = WORK / "isolated-scores.json"
    if (
        digest(file) != report["details"]
        or digest(final.LOCK) != report["lock"]
        or final.signature() != read(final.LOCK)
    ):
        raise ValueError("Changed")
    scores = {v["code"]: v["values"] for rows in read(file).values() for v in rows}
    entries = list(mooroolbark(scores))
    sheets = sorted(
        swiss(scores), key=lambda x: (x["title"][:8] not in ADVERSE, -x["after"]["extra"])
    )
    entries.extend(sheets)
    entries.extend(list(sensitivity(entries)))
    if len({r["uid"] for r in entries}) != len(entries):
        raise ValueError("Duplicate")
    template = Path(__file__).with_name("show_eave_ownership.html").read_text()
    encoded = json.dumps(entries, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    (OUT / "index.html").write_text(template.replace("__ROWS__", encoded))
    print(len(entries), "comparisons", len(sheets), "survey cases")


if __name__ == "__main__":
    main()
