"""Paired image inputs, frozen parent drawings and independent references for the valley study."""

from functools import cache
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from .. import evaluate_valleys as human
from .. import roof_aerial_junctions as parent
from .. import scene_roof_network as scenes
from . import confirm_aerial_valleys as previous
from . import seam_valley_roofs as panel
from .prepare_parallel_folds import compressed, saved

first = previous.first
data = first.data
fit = first.fit
digest = first.digest
PARENT = digest(parent.REGISTRATION)
TIERS = data.TIERS


def base(uid, city, im, roof, g):
    ident = data.input_hash(im, roof, g)
    path = panel.WORK / "parent" / PARENT[:16] / city / (uid + "-" + ident[:16] + ".json.gz")
    if not path.exists():
        v28 = data.baseline(uid, city, im, roof, g)
        graph = {
            **v28["automatic"],
            "reviewCrests": v28["review"],
            "version": parent.parent.parent.VERSION,
            "checkpointSha256": data.PARENT,
        }
        v29 = parent.parent.apply(im, roof, g, graph)
        actual = parent.apply(v29, g)
        trim = {
            t: {
                k: layer.get(k, [])
                for k in (
                    "lines",
                    "apexes",
                    "parallelChecks",
                    "disputedPairs",
                    "aerialAlternatives",
                )
            }
            for t, layer in data.layers(actual).items()
        }
        compressed(path, dict(input=ident, parent=PARENT, layers=trim))
    obj = saved(path)
    if obj["input"] != ident or obj["parent"] != PARENT:
        raise ValueError("Previous drawing does not match source")
    return obj["layers"]


@cache
def earlier_diagnostic():
    old = first.read(previous.OUT / "remaining-misses.json")
    if old["results"] != digest(previous.RESULTS) or old["model"] != PARENT:
        raise ValueError("Previous missed branches changed")
    return {(r["panel"], r["region"], r["id"]): r["misses"] for r in old["roofs"]}


def regional(tile, *, only_misses=False):
    city = data.region(tile)
    for uid, im, roof, g, refs, judge in fit.old.cases(tile):
        key = ("regional", city, uid)
        if data.selected("test", city, uid) and (not only_misses or key in earlier_diagnostic()):
            yield key, im, roof, g, refs["valley"], judge


def old_panel(uid, *, labels=True):
    recent = uid in previous.panel.roster()[1]
    key = ("confirmation" if recent else "new", "Christchurch", uid)
    ds = previous.panel if recent else first.panel
    if labels:
        ref = (previous.confirmation_references() if recent else first.confirmation_references())[
            uid
        ]
        im, roof, g, refs, judge = first.survey_truth(previous.drawings()[key], ref, ds)
        return key, im, roof, g, refs, judge.classify
    im, roof, g, _, _ = ds.inputs(uid)
    return key, im, roof, g, [], None


def local():
    for _, sc, obj, marks, _, im in human.human_cases(Path("data")):
        frame, g = scenes.grid(sc)
        refs = [(np.c_[p, [1, 1]] @ frame).tolist() for kind, p in marks if kind == "valley"]
        yield (
            ("human", "Mooroolbark", obj["id"]),
            im,
            Polygon(obj["ring"], obj.get("holes") or []),
            g,
            refs,
            None,
        )
