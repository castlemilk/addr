"""Lock section decisions before evaluation. Keep the revisited 72 distinct from new tiles."""

import csv
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
from shapely import Polygon, from_wkt

from .. import roof_section_roles as model
from . import collect_section_roles as bank
from .collect_section_roles import GROUPS, data, prior
from .reserve_contact_check import ROOT, digest, read, write
from .reserve_section_roles import NAME, OUT, active
from .score_lower_sections import measure, summarise

COHORTS = {"unused": [NAME], **prior.COHORTS}
MODES = ("before", "sections")


def stamp():
    return dict(
        previous=digest(prior.OUT / "locked.json"),
        fit=digest(OUT / "fit.json"),
        weights=digest(OUT / "ranker.npz"),
        runner=digest(Path(__file__)),
        inference=digest(Path(model.__file__)),
        context=bank.signature(),
        measurement=digest(Path(bank.__file__)),
        allocation=digest(OUT / "allocation.json"),
        inputs={g: [digest(bank.dest(j)) for j in bank.jobs(g)] for g in GROUPS},
        baseline=digest(prior.old.CACHE / (NAME + "-options.json")),
        choices={g: digest(OUT / (g + ".json")) for g in GROUPS},
    )


def baseline(batch, weights, threshold):
    """Apply the frozen predecessor to new surface observations without the reference rings."""
    rule = prior.old.policy.rule()
    out = {}
    i = 0
    for job in bank.jobs(NAME):
        x, ij = prior.old.inputs.load(job)
        for pos, r in enumerate(data.load(job)):
            b = batch[i]
            k = str(i)
            i += 1
            if b["auto"]:
                continue
            p = from_wkt(b["p"])
            loc = ij[:, 0] == pos
            base, separate = prior.old.model.select(
                p,
                data.G,
                b["baseline"],
                b["offers"],
                dict(zip(ij[loc, 1], x[loc], strict=True)),
                rule,
            )
            rows = model.previous.rank.classify(p, r["candidates"], data.G, weights)
            choice = base
            if any(q["score"] >= threshold for q in rows):
                rgb = cv2.imread(str(data.CHIPS / (r["uid"] + ".png")))[:, :, ::-1].copy()
                if hashlib.sha256(rgb.tobytes()).hexdigest() != r["sha"]:
                    raise ValueError("Different aerial")
                choice = (
                    model.previous.select(p, rgb, data.G, rows, threshold, base, separate) or base
                )
            if choice or separate:
                out[k] = dict(uid=r["uid"], final=choice, separate=separate)
    if i != len(batch):
        raise ValueError("Incomplete baseline")
    return out


def check_split(batch, seen):
    for key, field in [("tiles", "tile"), ("ids", "uid"), ("photos", "sha")]:
        current = {b[field] for b in batch}
        if seen[key] & current:
            raise ValueError(("Overlapping evaluation data", key))
        seen[key].update(current)


def freeze():
    if (OUT / "locked.json").exists():
        raise ValueError("Locked. Use a separate test.")
    prior.verify()
    base, w, threshold = model.load()
    spec = read(OUT / "fit.json")
    seen = {key: set(spec[key]) for key in ("ids", "photos", "tiles")}
    for group in GROUPS:
        with active(group):
            batch = prior.old.data.load(group)
        check_split(batch, seen)
        before = (
            baseline(batch, *base[1:]) if group == NAME else read(prior.OUT / (group + ".json"))
        )
        out = {}
        i = 0
        for job in bank.jobs(group):
            features = []
            todo = []
            for rec, obs in zip(data.load(job), bank.load(job), strict=True):
                k = str(i)
                b = batch[i]
                i += 1
                d = before.get(k, {})
                if not (
                    rec["uid"] == b["uid"] == d.get("uid", b["uid"])
                    and b["sha"] == rec["sha"]
                    and job[1] == b["tile"]
                ):
                    raise ValueError("Roof mismatch")
                old = b["auto"] or d.get("final")
                if old or d.get("separate"):
                    out[k] = dict(
                        uid=b["uid"], before=old, sections=old, separate=d.get("separate", [])
                    )
                    continue
                if not rec["candidates"]:
                    continue
                p = from_wkt(b["p"])
                start = len(features)
                features.extend(
                    model.features(p, q, m, data.G)
                    for q, m in zip(rec["candidates"], obs, strict=True)
                )
                todo.append((k, p, rec, obs, slice(start, len(features))))
            if not todo:
                continue
            values = model.previous.rank.tree_predict(np.asarray(features, "f4"), w)
            for k, p, r, obs, sl in todo:
                draft, question = model.decide(
                    p, data.G, r["candidates"], obs, values[sl], threshold
                )
                if draft or question:
                    out[k] = dict(uid=r["uid"], before=None, sections=draft, question=question)
        if i != len(batch):
            raise ValueError("Missing cases")
        write(OUT / (group + ".json"), out)
        print(group, i, len(out), flush=True)
    write(OUT / "locked.json", stamp())


def verify():
    prior.verify()
    if read(OUT / "locked.json") != stamp():
        raise ValueError("Changed experiment")


def score_group(g):
    plan = read(OUT / (g + ".json"))
    baseline = read(prior.CACHE / (g + "-final.json")) if g != NAME else None
    rows = []
    for job in bank.jobs(g):
        label = ROOT / (job[1] + "-labels.json")
        if digest(label) != job[2][2]:
            raise ValueError("Changed labels")
        items, near, _ = data.inputs(job)
        for item, r, t in zip(items, data.load(job), read(label), strict=True):
            i = len(rows)
            d = plan.get(str(i), {})
            uid = r["uid"]
            if not uid == item["uid"] == t["uid"] == d.get("uid", uid):
                raise ValueError("Different roof")
            p, ref = from_wkt(item["p"]), from_wkt(t["reference"])
            stats = dict(
                group=g,
                index=i,
                uid=uid,
                tile=job[1],
                kind=t["kind"],
                viable=t["kind"] == "level"
                and any(measure(p, ref, q, data.G, [])["recovered"] for q in r["candidates"]),
                candidate=bool(r["candidates"]),
                withNeighbours=bool(near[uid]),
                deferred=None,
                question=bool(d.get("question")),
            )
            for mode in MODES:
                q = d.get(mode)
                stats[mode] = measure(p, ref, q, data.G, near[uid])
                if stats[mode]["neighbour"]:
                    raise ValueError("Neighbour overlap")
                if q and q.get("source") == "section context":
                    if (
                        d["before"]
                        or q["confirmed"]
                        or not q["review"]
                        or q["level"] != "unverified"
                        or any(Polygon(q["part"]).distance(b) * data.G <= 1.25 for b in near[uid])
                    ):
                        raise ValueError("Unsafe addition")
            if baseline and (baseline[i]["uid"] != uid or baseline[i]["final"] != stats["before"]):
                raise ValueError("Prior trial changed")
            if stats["before"] != stats["sections"]:
                print(
                    g,
                    i,
                    uid[3:11],
                    d["sections"]["support"],
                    "false" if stats["sections"]["false"] else "ok",
                    *(round(stats[k]["iou"] * 100, 2) for k in MODES),
                    flush=True,
                )
            rows.append(stats)
    write(bank.CACHE / (g + "-scored.json"), rows)
    return rows


def score():
    verify()
    rows = [r for g in GROUPS for r in score_group(g)]
    report = {
        "localArchive": read(prior.OUT / "report.json")["local"],
        "stamp": digest(OUT / "locked.json"),
    }
    for cohort, groups in COHORTS.items():
        subset = [r for r in rows if r["group"] in groups]
        entry = {k: summarise(subset, k, MODES) for k in ("level", "intact")}
        entry["questions"] = sum(r["question"] for r in subset)
        report[cohort] = entry
        print(cohort, entry["level"]["n"], entry["intact"]["n"], "questions", entry["questions"])
        for mode in MODES:
            s = entry["level"][mode]
            s["skipped"] = sum(r["viable"] and not r[mode]["recovered"] for r in subset)
            s["noCandidate"] = sum(
                r["kind"] == "level" and not r[mode]["recovered"] and not r["candidate"]
                for r in subset
            )
            print(
                mode,
                s["misses"],
                s["false"],
                entry["intact"][mode]["false"],
                round(100 * s["iou"], 4),
                round(s["matchedM2"], 2),
                round(s["excessM2"], 2),
                s["skipped"],
                s["noCandidate"],
            )
    write(OUT / "report.json", report)
    with (OUT / "scores.csv").open("w") as f:
        writer = csv.writer(f)
        cols = "group index tile uid kind candidate viable question".split()
        details = [(mode, k) for mode in MODES for k in rows[0][mode]]
        writer.writerow(cols + [m + "_" + k for m, k in details])
        writer.writerows([r[k] for k in cols] + [r[m][k] for m, k in details] for r in rows)


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        freeze()
    elif sys.argv[1:] == ["score"]:
        score()
    else:
        raise ValueError("Pass freeze or score")
