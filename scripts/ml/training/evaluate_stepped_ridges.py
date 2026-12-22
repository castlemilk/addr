"""Measure v18 and v19 on identical roofs, reference identities and original pixels."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
from shapely.geometry import Polygon

from .. import roof_stepped_ridges as m
from .. import scene_roof_network as scenes
from ..scene_training import atomic_json
from . import evaluate_roof_axes as prior
from . import reserve_stepped_ridges as fresh
from .calibrate_roof_axes import control_graph, control_losses, fingerprint
from .evaluate_roof_crests import read
from .evaluate_valley_network import layers
from .fit_fold_endpoints import WORK as OLD
from .fit_fold_endpoints import jobs
from .fit_valley_network import case_keys
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import compressed, saved
from .score_parallel_folds import scored

BEFORE, AFTER = "v18", "v19"
KINDS = prior.KINDS
WORK, REPORT = fresh.WORK, fresh.REPORT
CHRISTCHURCH = {
    "first-christchurch": fresh.NZ_MANIFEST,
    "christchurch-confirmation": fresh.FINAL_MANIFEST,
}
EXTENSIONS = {"new", *CHRISTCHURCH}


def release():
    raw = m.REGISTRATION.read_bytes()
    card = m.release(raw, m.model.REGISTRATION.read_bytes())
    return card, m.model.pair_model.sha(raw)


def compare(before, after, refs, roof, g, complete, clf):
    result = {}
    cache = {}
    for tier, a in layers(before).items():
        b = layers(after)[tier]
        old = scored(refs, a["lines"], roof, g, complete, clf, cache)
        new = scored(refs, b["lines"], roof, g, complete, clf, cache)
        edits = b["wingRidgeEdits"]
        measured = {
            k: {
                BEFORE: old[k][0],
                AFTER: new[k][0],
                "lost": sorted(old[k][1] - new[k][1]),
                "gained": sorted(new[k][1] - old[k][1]),
            }
            for k in KINDS
        }
        drawn = {r["id"]: r for r in a["lines"]}
        for edit in edits:
            for r in edit["inputs"]:
                if (
                    r["kind"] != "ridge"
                    or r.get("source") not in m.model.pair_model.SOURCES
                    or drawn.pop(r["id"]) != r
                ):
                    raise ValueError("Attempt to change an unrelated, signed or stale line")
            for r in edit["outputs"]:
                if r["id"] in drawn or r["kind"] != "ridge":
                    raise ValueError("Duplicate line ID or changed fold type")
                drawn[r["id"]] = r
        if (
            drawn != {r["id"]: r for r in b["lines"]}
            or len(drawn) != len(b["lines"])
            or b["apexes"] != a["apexes"]
            or any(
                d["kept"] not in drawn or d["withdrawn"] in drawn for d in b["parallelResolutions"]
            )
        ):
            raise ValueError("Visible line changes disagree with the recorded model decision")
        result[tier] = dict(**measured, edits=edits)
    return result


def totals(rows):
    out = {}
    for t in ("automatic", "review"):
        out[t] = dict(
            changedRoofs=sum(bool(r[t]["edits"]) for r in rows),
            methods=dict(Counter(d["method"] for r in rows for d in r[t]["edits"])),
        )
        for k in KINDS:
            q = {}
            for version in (BEFORE, AFTER):
                counts = Counter()
                for r in rows:
                    counts.update(r[t][k][version])
                q[version] = {a: round(v, 6) for a, v in counts.items()}
            for f in ("lost", "gained"):
                q[f] = sum(len(r[t][k][f]) for r in rows)
            q["extraDuplicatePairs"] = sum(
                max(0, r[t][k][AFTER]["sameReference"] - r[t][k][BEFORE]["sameReference"])
                for r in rows
            )
            out[t][k] = q
    return dict(
        roofs=len(rows),
        totals=out,
        surveyPairs=sum(r.get("surveyPairs", 0) for r in rows),
        surveyLost=sum(r.get("surveyLost", 0) for r in rows),
    )


def versions(photo, roof, g, base, parent, active, card):
    before = prior.checked_versions(photo, roof, g, base, parent, active)[BEFORE]
    return before, m.refine(photo, roof, g, before, card)


def area(arg):
    cv2.setNumThreads(1)
    split, job = arg
    card, sig = release()
    path = WORK / "evaluation" / (split + "-" + "-".join(job) + ".json.gz")
    binding = [
        sig,
        digest(__file__),
        digest(prior.REPORT / "held-out.json"),
        digest(fresh.MANIFEST),
        digest(fresh.NZ_MANIFEST),
        digest(fresh.FINAL_MANIFEST),
        digest(fresh.__file__),
    ]
    if path.exists():
        cached = saved(path)
        if binding == cached["binding"]:
            return cached["rows"]
    rows = []
    parent = m.model.parent.consensus.releases()
    active = prior.release()
    if split in CHRISTCHURCH:
        source = fresh.nz_cases(job[0], CHRISTCHURCH[split])
    elif split == "new":
        source = fresh.cases(job[0])
    else:
        source = prior.stream(split, job)
    extra = read(prior.REPORT / "previous-extra-ridges.json")["ridges"]
    for uid, img, roof, g, refs, clf, base in source:
        before, after = versions(img, roof, g, base, parent, active, card)
        res = compare(before, after, refs, roof, g, clf is None, clf)
        city, ident = case_keys(job, [uid])[0]
        earlier = {
            e["line"]
            for e in extra
            if (e["region"], e["roof"]) == (city, ident) and e["status"] == "withdrawn"
        }
        if earlier.intersection(r["id"] for r in after["reviewCrests"]["lines"]):
            raise ValueError("A previously withdrawn false ridge was reintroduced")
        n = lost = 0
        if clf is None:
            frame = m.model.optical.Aerial(img, roof, g)
            graph, guarded, pairs, real, votes = control_graph(frame, refs, parent)
            n = len(real)
            if n:
                features = m.parent.prepare(frame, graph, guarded, active[1], pairs, votes)
                baseline = m.parent.resolve(guarded, features, active[0]["policy"])
                groups = [s for group in m.eave_groups(roof, g) if (s := m.observe(frame, group))]
                checked = m.apply(baseline, m.proposals(frame, baseline, groups), g, card["policy"])
                lost = control_losses(graph, checked, real)
        rows.append(
            dict(
                region=city, id=ident, split=split, area=job, surveyPairs=n, surveyLost=lost, **res
            )
        )
    compressed(path, dict(binding=binding, rows=rows))
    print(split, job[0], len(rows), sum(bool(r["review"]["edits"]) for r in rows), flush=True)
    return rows


def evaluate(workers):
    card, sig = release()
    source = prior.REPORT / "held-out-roofs.json.gz"
    old = read(prior.REPORT / "held-out.json")
    if (
        digest(source) != old["ledger"]
        or card["parent"] != old["registration"]
        or card["reserved"] != digest(fresh.MANIFEST)
        or card["reservedChristchurch"] != digest(fresh.NZ_MANIFEST)
        or card["reservedConfirmation"] != digest(fresh.FINAL_MANIFEST)
    ):
        raise ValueError("Older benchmark or fresh source changed")
    earlier = saved(source)
    by = {(r["region"], r["id"]): r for r in earlier}
    batch = (
        sorted({(r["split"], tuple(r["area"])) for r in earlier})
        + [("new", (t, "step-bern")) for t in fresh.TILES]
        + [
            (subset, (w, "step-nz"))
            for subset, manifest in CHRISTCHURCH.items()
            for w in read(manifest)["windows"]
        ]
    )
    trained = set(map(tuple, read(OLD / "fit.json")["ids"]))
    val = {
        tuple(i)
        for j in jobs("validation")
        for i in saved(WORK / "validation" / ("-".join(j) + ".json.gz"))["ids"]
    }
    if (
        trained & val
        or fingerprint(trained) != card["training"]["ids"]
        or fingerprint(val) != card["validation"]["ids"]
    ):
        raise ValueError("Changed development split")
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for part in pool.map(area, batch) for r in part]
    seen = set()
    for r in rows:
        key = (r["region"], r["id"])
        if key in seen or key in trained or key in val:
            raise ValueError("Physical roof repeated")
        seen.add(key)
        if r["split"] in EXTENSIONS:
            if key in by:
                raise ValueError("Fresh roof already evaluated")
            continue
        b = by.pop(key)
        if (
            tuple(r["area"]) != tuple(b["area"])
            or r["split"] != b["split"]
            or r["surveyPairs"] != b["surveyPairs"]
        ):
            raise ValueError("Different previous test geography or control population")
        for tier in ("automatic", "review"):
            for kind in KINDS:
                v = r[tier][kind][BEFORE]
                expected = b[tier][kind][BEFORE]
                if v.keys() != expected.keys() or any(abs(v[f] - expected[f]) > 1e-6 for f in v):
                    raise ValueError(f"Changed baseline on {key}, {tier}, {kind}")
    if by or sig != release()[1]:
        raise ValueError("Incomplete evaluation or changed release")
    REPORT.mkdir(parents=True, exist_ok=True)
    archive = REPORT / "held-out-roofs.json.gz"
    compressed(archive, rows)
    previous = [r for r in rows if r["split"] not in EXTENSIONS]
    original = [r for r in previous if r["split"] not in ("untouched", "final")]
    new = [r for r in rows if r["split"] == "new"]
    nz_first = [r for r in rows if r["split"] == "first-christchurch"]
    confirmation = [r for r in rows if r["split"] == "christchurch-confirmation"]
    summary = dict(
        registration=sig,
        previous=digest(source),
        ledger=digest(archive),
        sets={
            k: totals(batch)
            for k, batch in (
                ("original", original),
                ("previous", previous),
                ("fresh", new),
                ("firstChristchurch", nz_first),
                ("confirmation", confirmation),
                ("all", rows),
            )
        },
        regions={
            city: totals([r for r in previous if r["region"] == city])
            for city in ("Bern", "Christchurch")
        },
    )
    atomic_json(REPORT / "held-out.json", summary)
    print(
        "Scored",
        len(previous),
        "previous roofs,",
        len(new),
        "Bern extension,",
        len(nz_first),
        "first Christchurch extension and",
        len(confirmation),
        "Christchurch confirmation roofs",
        flush=True,
    )


def local():
    cv2.setNumThreads(1)
    card, sig = release()
    previous = m.model.parent.consensus.releases()
    active = prior.release()
    REPORT.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in ("flagged-results", "human-edits"):
        saved_data = read(prior.REPORT / (name + ".json"))
        if saved_data["registration"] != card["parent"]:
            raise ValueError("Previous local validation changed")
        originals = {
            (r["scene"], r["object"]): r for r in read(prior.PRIOR / (name + ".json"))["roofs"]
        }
        items = []
        for q in saved_data["roofs"]:
            directory = Path("data/scenes") / q["scene"]
            s = read(directory / "latest.json")
            obj = next(o for o in s["objects"] if o["id"] == q["object"])
            if s["image_sha256"] != q["source"] or (
                "signed" in q and digest(directory / "review.json") != q["signed"]
            ):
                raise ValueError("Signed human edit or original aerial changed")
            img = scenes.read_source(directory, s)
            g = scenes.grid(s)[1]
            roof = Polygon(obj["ring"], obj.get("holes") or [])
            before, after = versions(
                img,
                roof,
                g,
                m.model.pair_model.parent.predict(img, roof, g),
                previous,
                active,
                card,
            )
            item = {k: q[k] for k in ("address", "scene", "object", "source")}
            if name == "human-edits":
                refs = originals[q["scene"], q["object"]]["refs"]
                item.update(
                    compare(before, after, refs, roof, g, q["complete"], None),
                    complete=q["complete"],
                    signed=q["signed"],
                )
                for k in KINDS:
                    if item["review"][k][BEFORE] != q["review"][k][BEFORE]:
                        raise ValueError("Human baseline changed")
            else:
                old, new = before["reviewCrests"], after["reviewCrests"]
                if old["lines"] != q[BEFORE]["lines"]:
                    raise ValueError("Addressed baseline changed")
                item.update(
                    previousDrawing=old["lines"],
                    drawing=new["lines"],
                    changes=new["wingRidgeEdits"],
                    pair=q["lines"],
                )
            items.append(item)
        out[name] = dict(roofs=items)
        if name == "human-edits":
            out[name].update(totals(items))
    atomic_json(REPORT / "mooroolbark.json", dict(registration=sig, **out))
    print("Replayed 12 flagged pairs and 6 human-edited roofs", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=("local", "regional"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.only != "regional":
        local()
    if args.only != "local":
        evaluate(args.workers)
