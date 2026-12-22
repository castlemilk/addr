"""Replay stepped outline suggestions without changing a scene or a human decision."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .. import roof_eave_steps as model
from . import check_eave_returns as prior
from . import verify_eave_steps as photo
from .backtest_shadow_eaves import verify
from .eave_step_samples import OUT, holdout
from .predict_shadow_eaves import digest, image, read, write
from .train_eave_steps import WORK

LOCK = "ebe5d25828a077a269247992b7985bffb3ac70ce733421c4137ce3b41c860b4a"


def inputs():
    # Verify every inherited before/after decision, including the rejected photo-only tracks.
    verify(prior.OUT / "lock.json", prior.LOCK)
    old = read(prior.OUT / "lock.json")
    groups = read(prior.WORK / "drawings.json")
    frozen = {
        name: {uid: prior.signature(row) for uid, row in v.items()} for name, v in groups.items()
    }
    prior.prior.archive.check_predictions(frozen, old["decisions"])
    local = prior.prior.test_inputs()["local"]
    adjacent = prior.neighbours(local)
    verify(prior.OUT / "guides.json", prior.GUIDES)
    guides = read(prior.OUT / "guides.json") | read(prior.OUT / "adjacent-guides.json")
    rows = local + adjacent
    if len(rows) != len(guides) or {r["id"] for r in rows} != guides.keys():
        raise ValueError("Mixed manifests")
    for row in rows:
        raw = guides[row["id"]]
        if raw and (
            raw["frame"] != row["sourceFrame"]
            or raw["photo"] != row["image"]["sha256"]
            or raw["revision"] != 1
        ):
            raise ValueError("Unbound detector")
    return rows, guides, groups["local"] | groups["adjacent"]


def predict(job):
    cv2.setNumThreads(1)
    row, raw, before = job
    im = image(row)
    g = row["metresPerPixel"]
    guide = prior.footprint(raw) if raw else None
    old = before["proposal"]["upper"] if before["proposal"] else before.get("baseline", row["eave"])
    # Evaluate the original unreviewed proposal. Status, address and human
    # revision are absent. A live graph with edits or lines is protected.
    graph = dict(source="aerial", roofForm=dict(family="mixed"))
    draft = model.review(graph, im, prior.footprint(row["eave"]), g, detector_outline=guide)
    if draft and (
        not draft["reviewOnly"]
        or not prior.footprint(old).equals_exact(prior.footprint(draft["prior"]), 1e-6)
    ):
        raise ValueError("Changed underlying outline")
    return dict(before=old, after=draft["outline"] if draft else old, draft=draft)


def measure(r, drawn, ref):
    g = r["metresPerPixel"]
    if r["id"] != ref["id"] or r["image"]["sha256"] != ref["photo"]:
        raise ValueError("Mismatched reference")
    truth = prior.footprint(ref)
    before, after = [prior.footprint(drawn[k]) for k in ("before", "after")]
    if not after.is_valid or len(after.interiors) != len(before.interiors):
        raise ValueError("Invalid perimeter")
    scores = dict(group=ref["group"], changed=bool(drawn["draft"]))
    for state, p in (("before", before), ("after", after)):
        scores[state] = dict(
            **prior.metric(truth, p, g),
            residual=prior.prior.needs_inward_edit(p, truth, g),
            missing=truth.difference(p).area * g * g,
            excess=p.difference(truth).area * g * g,
        )
    scores["removedRoof"] = before.difference(after).intersection(truth).area * g * g
    scores["addedBackground"] = after.difference(before).difference(truth).area * g * g
    scores["falseCut"] = bool(
        scores["changed"]
        and (scores["removedRoof"] > 1e-6 or scores["after"]["iou"] <= scores["before"]["iou"])
    )
    return scores


def summary(rows):
    data = list(rows.values())
    results = dict(
        roofs=len(data),
        changes=sum(d["changed"] for d in data),
        falseCuts=sum(d["falseCut"] for d in data),
        addedBackground=round(sum(d["addedBackground"] for d in data), 4),
    )
    for stage in ("before", "after"):
        parts = [q[stage] for q in data]
        results[stage] = dict(
            iou=round(float(np.mean([r["iou"] for r in parts])), 6),
            **{
                k: round(sum(q[k] for q in parts), 4)
                for k in ("marked", "misses", "extras", "hits", "residual", "missing", "excess")
            },
        )
    return results


def local_replay():
    rows, guides, previous = inputs()
    jobs = [(r, guides[r["id"]], previous[r["id"]]["after"]) for r in rows]
    with ProcessPoolExecutor(4) as pool:
        drawings = {
            r["id"]: out for r, out in zip(rows, pool.map(predict, jobs, chunksize=6), strict=True)
        }
    write(WORK / "local-drawings.json", drawings)
    local = prior.labels("local")
    adj = prior.labels("adjacent")
    if local.keys() & adj.keys() or local.keys() | adj.keys() != drawings.keys():
        raise ValueError("Changed roster")
    refs = local | adj
    table = {r["id"]: measure(r, drawings[r["id"]], refs[r["id"]]) for r in rows}
    groups = {
        name: summary({k: v for k, v in table.items() if k in local and v["group"] == name})
        for name in ("edited", "accepted")
    }
    groups["adjacent"] = summary({uid: table[uid] for uid in adj})
    write(WORK / "local-scores.json", table)
    print(groups, flush=True)
    return groups, drawings


def snapshot(local, drawings, stats, checks):
    keys = [model.MODEL, model.MODEL.with_name(photo.NAME)]
    return dict(
        parent=prior.LOCK,
        models={k.name: digest(k.with_suffix(".json")) for k in keys},
        local=local,
        photo=stats,
        decisions={
            "local": {k: prior.signature(q) for k, q in drawings.items()},
            "blind": {k: prior.signature(q) for k, q in checks.items()},
        },
    )


def main():
    verify(OUT / "lock.json", LOCK)
    lock = read(OUT / "lock.json")
    local, drawings = local_replay()
    stats = photo.evaluate(holdout(), "blind")
    result = snapshot(local, drawings, stats, read(WORK / "blind-decisions.json"))
    prior.prior.archive.check_predictions(result["decisions"], lock["decisions"])
    if lock != result:
        raise ValueError("Changed outline benchmark")
    if local["accepted"]["changes"] or local["edited"]["falseCuts"]:
        raise ValueError("A confirmed outline moved or a new cut crossed marked roof")


if __name__ == "__main__":
    main()
