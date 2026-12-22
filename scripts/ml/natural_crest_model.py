"""Select measured crest paths and resolve multiple proposals for the same physical ridge."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import natural_crest as geom
from .training.train_vicmap_long_folds import endpoint_score

MODEL = Path("docs/mooroolbark-residential/vicmap-natural-crest")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def features(x):
    # The alternative must improve on the incoming line on this actual roof.
    relative = x - x[0]
    return np.column_stack((x, relative))


@lru_cache(maxsize=1)
def weights():
    card = json.loads((MODEL / "training.json").read_text())
    if card["geometry"] != sha(Path(geom.__file__)):
        raise ValueError("Crest feature definition changed")
    heads = []
    for name in ("axis", "extent"):
        f = MODEL / (name + ".npz")
        if sha(f) != card["weights"][name]:
            raise ValueError("Crest weights do not match training")
        with np.load(f, allow_pickle=False) as w:
            heads.append(dict(w))
    return heads


def score(x):
    a, b = weights()
    f = features(x)
    confidence = 1 / (1 + np.exp(-np.clip(endpoint_score(a, f), -30, 30)))
    quality = endpoint_score(b, f).clip(0, 1)
    return confidence, quality


@lru_cache(maxsize=1)
def policy():
    card = json.loads((MODEL / "policy.json").read_text())
    if card["training"] != sha(MODEL / "training.json") or card["selector"] != sha(Path(__file__)):
        raise ValueError("Crest selection or training record changed")
    return card["rule"]


def prepare(p, c, a, b):
    # Prefer a supported, accurately terminated line. Give a small cost to moving
    # an existing crest so near-tied proposals keep the original source geometry.
    movement = np.linalg.norm(p - p[0], axis=2).mean(1)
    value = 0.74 * b + 0.26 * a - 0.0035 * np.minimum(movement, 12)
    best = int(np.argmax(value))
    earlier = np.flatnonzero(c[:, 1] == geom.End.EARLIER)
    return dict(
        p=p, c=c, a=a, b=b, value=value, best=best, earlier=int(earlier[0]) if len(earlier) else -1
    )


def overlap(a, b):
    """Return overlap, lateral separation and direction agreement on the common interval."""
    la, u = geom.base.axes(a[None])
    lb, v = geom.base.axes(b[None])
    u, v = u[0], v[0]
    alignment = abs(u @ v)
    t = (b - a[0]) @ u
    lo, hi = max(0.0, min(t)), min(la[0], max(t))
    if hi <= lo or alignment < 0.90:
        return 0.0, float("inf"), alignment
    # Compare within the overlapping extent so neighbouring diverging roof wings remain distinct.
    corners = a[0] + np.array([lo, hi])[:, None] * u
    lateral = abs((corners - b[0]) @ geom.normal(v)).max()
    return (hi - lo) / min(la[0], lb[0]), float(lateral), alignment


def convention(line):
    return any(e.get("basis") == "photographed" for e in line.get("inferredEnds", []))


def choose(lines, observed, rule):
    chosen = {}
    for slot, z in observed.items():
        j = z["best"]
        usable = (
            z["a"][j] >= rule["axis"]
            and z["b"][j] >= rule["quality"]
            and z["value"][j] - z["value"][0] >= rule["gain"]
        )
        if convention(lines[slot]) and z["value"][j] - z["value"][0] < rule["registeredGain"]:
            j = 0
        elif not usable:
            j = 0
            if z["earlier"] >= 0 and not convention(lines[slot]) and z["a"][0] < rule["recheck"]:
                j = z["earlier"]
        chosen[slot] = j
    retained = {}
    removed = {}
    for slot in sorted(chosen, key=lambda k: (observed[k]["value"][chosen[k]], -k), reverse=True):
        z = observed[slot]
        j = chosen[slot]
        for winner in retained:
            w = observed[winner]
            k = chosen[winner]
            frac, offset, angle = overlap(w["p"][k], z["p"][j])
            if frac < rule["overlap"] or angle < 0.977 or w["a"][k] < rule["axis"]:
                continue
            # Distinct, well-supported parallel crests can coexist. A wider duplicate
            # requires both a weak inferior axis and a clear score margin.
            same = offset < rule["duplicateWidth"]
            weaker = (
                offset < rule["nearbyWidth"]
                and z["a"][j] < rule["weakAxis"]
                and w["value"][k] - z["value"][j] > 0.20
            )
            if (same or weaker) and not convention(lines[slot]):
                removed[slot] = winner
                break
        if slot not in removed:
            retained[slot] = j
    return chosen, removed


def render(lines, observed, g, rule):
    chosen, removed = choose(lines, observed, rule)
    out = []
    ledger = []
    locations = {}
    for slot, line in enumerate(lines):
        if slot in removed:
            continue
        locations[slot] = len(out)
        if slot not in chosen or chosen[slot] == 0:
            out.append(line)
            continue
        z = observed[slot]
        j = chosen[slot]
        path = (z["p"][j] / g).round(6).tolist()
        info = dict(
            inputSlot=slot,
            sourcePoints=line["points"],
            tips=[geom.End(i).name.lower() for i in z["c"][j, 1:]],
            axisProbability=float(z["a"][j]),
            extentScore=float(z["b"][j]),
            status="model-estimate",
        )
        traced = dict(line, points=path)
        previous = traced.pop("inferredEnds", [])
        if previous:
            info["upstreamEndEvidence"] = previous
        traced["crestTrace"] = info
        out.append(traced)
        ledger.append(
            dict(
                inputSlot=slot,
                outputSlot=locations[slot],
                action="trace",
                **{k: v for k, v in info.items() if k != "inputSlot"},
            )
        )
    for slot, winner in removed.items():
        ledger.append(
            dict(
                inputSlot=slot,
                outputSlot=locations[winner],
                action="duplicate",
                sourcePoints=lines[slot]["points"],
            )
        )
        locations[slot] = locations[winner]
    return out, ledger, locations


def trace(image, roof, g, lines):
    if (
        not np.isfinite(g)
        or g <= 0
        or roof.geom_type != "Polygon"
        or not roof.is_valid
        or roof.is_empty
    ):
        raise ValueError("Expected a valid roof polygon and positive native metres per pixel")
    frame = geom.Frame(image, roof, g)
    observed = {}
    for i, line in enumerate(lines):
        if line["kind"] != "ridge":
            continue
        item = frame.propose(lines, i)
        if item is not None:
            p, c, x = item
            observed[i] = prepare(p, c, *score(x))
    return render(lines, observed, g, policy())
