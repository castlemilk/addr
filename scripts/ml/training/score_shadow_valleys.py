"""Select a shadow policy on development roofs, seal fresh drawings, and grade matched lines."""

import argparse
import gzip
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np

from .. import eave_valley_paths as paths
from .. import shadow_valleys as model
from .. import valley_path_ranking as parent
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import shadow_valley_bench as bench
from .score_stepped_roofs import stats
from .small_eave_returns import digest, read, write

VERSIONS = ("v2", "capture", "shadow")
OUT = bench.OUT


def pack(split):
    data = bench.predictions(split)
    for rows in data.values():
        for d in rows.values():
            for k in (
                "pq",
                "prob",
                "dark",
                "group",
                "scores",
                "bs",
                "bp",
                "ba",
                "anchors",
                "boundary",
                "bboundary",
            ):
                d[k] = np.asarray(d[k])
    return data


def choices(rows, version, policy, cut):
    out = {}
    order = []
    for uid, d in rows.items():
        if version == "v2":
            p, a, s, b = d["bp"], d["ba"], d["bs"], d["bboundary"]
        else:
            sc = d["scores"]
            n = len(sc)
            if version == "capture":
                ix = np.arange(n)
                s = sc
            else:
                ix, s = model.select(d["pq"], d["group"], d["dark"], d["prob"], sc, policy)
            p, a, b = d["pq"][ix], d["anchors"], d["boundary"][ix]
        opts = [dict(points=q.tolist(), anchor=int(k)) for q, k in zip(p, a, strict=True)]
        picked = paths.selected(opts, s, cut, 2 * d["g"])

        def line(i, p=p, s=s, b=b):
            return dict(points=p[i].tolist(), score=float(s[i]), onShadowEdge=float(b[i]))

        out[uid] = dict(live=[line(i) for i in picked], fixed=[])
        if len(s):
            j = int(np.argmax(s))
            order.append((float(s[j]), uid, line(j)))
    for _, uid, p in sorted(order, key=lambda q: (q[0], q[1]), reverse=True)[
        : round(0.05 * len(rows))
    ]:
        out[uid]["fixed"] = [p]
    return out


def supervised(uid, d, marked, selected, cache):
    lines = [q["points"] for q in selected]
    key = (uid, tuple(v for p in lines for point in p for v in point))
    if key not in cache:
        st = stats(marked, d["base"] + lines, d["g"])
        paired = (
            line_match_pairs(
                (np.asarray(marked) * d["g"]).tolist(),
                [(np.array(p) * 2 * d["g"]).tolist() for p in d["base"] + lines],
            )
            if lines
            else []
        )
        cache[key] = st, {j - len(d["base"]) for _, j in paired if j >= len(d["base"])}
    st, used = cache[key]
    return dict(
        **st,
        checks=len(lines),
        falseOnShadowEdge=sum(
            i not in used and q["onShadowEdge"] >= 0.50 for i, q in enumerate(selected)
        ),
    )


def total(rows):
    return {k: sum(r[k] for r in rows) for k in rows[0]} if rows else {}


def label_choices(data, truth, picks, cache):
    return {
        name: total(
            [supervised(u, d, truth[u]["valleys"], picks[u][name], cache) for u, d in data.items()]
        )
        for name in ("fixed", "live")
    }


def calibrate():
    # rankfit development excludes every building used by either set of weights.
    # calibrate has separate tiles and only sets thresholds.
    panels = {s: pack(s) for s in ("rankfit", "calibrate")}
    truth = {s: bench.refs(s) for s in panels}
    cut = read(parent.CARD)["reviewThreshold"]
    cache = {}
    metrics = {}
    for s, panel in panels.items():
        for mode, rows in panel.items():
            rows = {uid: v for uid, v in rows.items() if uid in truth[s]}
            for ver in ("v2", "capture"):
                metrics[s, mode, ver] = label_choices(
                    rows, truth[s], choices(rows, ver, {}, cut), cache
                )
    candidates = []
    for dark, minimum, gain, veto in product(
        (0.15, 0.38, 0.60), (0.52, 0.68, 0.80), (0.08, 0.19, 0.30), (0.0, 0.72)
    ):
        rule = dict(minDark=dark, minimum=minimum, gain=gain, veto=veto, discount=0.58)
        score = 0.0
        gaps = {}
        for s, panel in panels.items():
            for mode, rows in panel.items():
                m = label_choices(rows, truth[s], choices(rows, "shadow", rule, cut), cache)
                for level in ("fixed", "live"):
                    prev = metrics[s, mode, "capture"][level]
                    cur = m[level]
                    delta = {
                        k: cur[k] - prev[k]
                        for k in ("matched", "false", "coveredM", "full", "falseOnShadowEdge")
                    }
                    for k, v in delta.items():
                        gaps[mode, k] = gaps.get((mode, k), 0) + v
                    score += (
                        (1.2 if mode == "cast" else 1.0)
                        * (1.0 if level == "fixed" else 0.7)
                        * (
                            delta["matched"]
                            - 0.75 * delta["false"]
                            + 0.040 * delta["coveredM"]
                            + 0.37 * delta["full"]
                            - 0.4 * delta["falseOnShadowEdge"]
                        )
                    )
        # Prefer the more conservative rule across tied scores.
        candidates.append(
            (
                score,
                minimum + gain + dark * 0.10 - veto * 0.001,
                rule,
                dict((a + "/" + b, v) for (a, b), v in gaps.items()),
            )
        )
    best = max(candidates, key=lambda v: v[:2])
    policy = best[2]
    card = dict(
        version=model.VERSION,
        weights=digest(model.WEIGHTS),
        engine=digest(Path(model.__file__)),
        parent=digest(parent.CARD),
        policy=policy,
        reviewThreshold=cut,
    )
    write(model.CARD, card)
    write(
        OUT / "calibration.json",
        dict(
            rule=policy,
            againstCapture=best[3],
            score=best[0],
            before={s + "/" + m + "/" + v: q for (s, m, v), q in metrics.items()},
            modelsTried=len(candidates),
        ),
    )


def write_zip(path, data):
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    path.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))


def freeze(split):
    _, card = model.registered()
    out = {}
    for mode, rows in pack(split).items():
        result = {v: choices(rows, v, card["policy"], card["reviewThreshold"]) for v in VERSIONS}
        out[mode] = {
            uid: {
                **{k: d[k] for k in ("g", "base", "lowLight", "paired", "swap", "realShare")},
                **{v: r[uid] for v, r in result.items()},
            }
            for uid, d in rows.items()
        }
    f = OUT / (split + "-drawings.json.gz")
    write_zip(f, out)
    write(
        OUT / (split + "-seal.json"),
        dict(
            drawing=digest(f),
            probabilities=digest(OUT / (split + "-probs.json")),
            card=digest(model.CARD),
        ),
    )


def lock():
    sig = read(bench.earlier.OUT / "model-freeze.json")
    rosters = {}
    for s in (*sig["rosters"], *bench.FRESH):
        rows = bench.inputs(s)
        rosters[s] = [{r[k] for r in rows} for k in ("id", "tile", "photo")]
        assert len(rows) == len(rosters[s][0])
    for a, b in combinations(rosters, 2):
        assert all(x.isdisjoint(y) for x, y in zip(rosters[a], rosters[b], strict=True)), (a, b)
    write(
        OUT / "model-freeze.json",
        dict(
            model=digest(model.CARD),
            weights=digest(model.WEIGHTS),
            sources=digest(OUT / "sources.json"),
            enrolment=digest(OUT / "enrolment.json"),
            training=digest(OUT / "training.json"),
            calibration=digest(OUT / "calibration.json"),
            parent=card_hash(),
            roofs={s: len(r[0]) for s, r in rosters.items()},
            tiles={s: sorted(r[1]) for s, r in rosters.items()},
            decisions={s: digest(OUT / (s + "-seal.json")) for s in bench.FRESH},
        ),
    )


def card_hash():
    return digest(parent.CARD)


def draws(split):
    f = OUT / (split + "-drawings.json.gz")
    seal = read(OUT / (split + "-seal.json"))
    lock = read(OUT / "model-freeze.json")
    assert lock["model"] == seal["card"] == digest(model.CARD) and seal["drawing"] == digest(f)
    assert all(digest(OUT / (s + "-seal.json")) == v for s, v in lock["decisions"].items())
    return json.loads(gzip.decompress(f.read_bytes()))


def grade(split):
    data = draws(split)
    truth = bench.refs(split)
    cache = {}
    res = {}
    for mode, rows in data.items():
        res[mode] = []
        for u, d in rows.items():
            r = {k: d[k] for k in ("lowLight", "paired", "swap", "realShare")}
            r.update(id=u, group=truth[u].get("group"))
            for v in VERSIONS:
                r[v] = {
                    k: supervised(u, d, truth[u]["valleys"], d[v][k], cache)
                    for k in ("fixed", "live")
                }
            res[mode].append(r)
    write_zip(OUT / (split + "-scores.json.gz"), res)


def combine(sets):
    raw = [json.loads(gzip.decompress((OUT / (s + "-scores.json.gz")).read_bytes())) for s in sets]
    result = {}
    for mode in raw[0]:
        rows = [r for rset in raw for r in rset[mode]]
        groups = {
            "all": rows,
            "lowLight": [r for r in rows if r["lowLight"] >= 0.14],
            "twoDates": [r for r in rows if r["paired"]],
            "singleDate": [r for r in rows if not r["paired"]],
            "changedCapture": [r for r in rows if r["swap"]],
        }
        result[mode] = {
            kind: dict(
                roofs=len(sub),
                **{
                    v: {k: total([r[v][k] for r in sub]) for k in ("fixed", "live")}
                    for v in VERSIONS
                },
            )
            for kind, sub in groups.items()
        }
    return result


def release():
    results = combine(bench.FRESH)
    gates = {}
    for v in ("shadow", "capture"):
        fixed = True
        live = True
        improved = False
        for m in bench.SCENARIOS:
            d = results[m]["all"]
            for k in ("fixed", "live"):
                a, b = d["v2"][k], d[v][k]
                counts = b["missed"] <= a["missed"] and b["false"] <= a["false"]
                if k == "fixed":
                    fixed &= counts and b["coveredM"] + 0.50 >= a["coveredM"]
                    if m == "cast":
                        improved = (
                            b["matched"] > a["matched"]
                            or b["false"] < a["false"]
                            or b["falseOnShadowEdge"] < a["falseOnShadowEdge"]
                            or b["coveredM"] > a["coveredM"] + 0.10
                            or b["full"] > a["full"]
                        )
                else:
                    live &= counts
        gates[v] = {"batch": bool(fixed and improved), "live": bool(fixed and improved and live)}
    chosen = {
        mode: next((v for v in ("shadow", "capture") if gates[v][mode]), "v2")
        for mode in ("batch", "live")
    }
    write(
        OUT / "comparison.json",
        dict(
            fresh=results,
            historical={s: combine([s]) for s in bench.REPLAY},
            towns={s: combine([s]) for s in bench.FRESH},
            firstScreenChoice=chosen,
            gates=gates,
        ),
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("action", choices=("calibrate", "freeze", "lock", "grade", "report"))
    args.add_argument("split", nargs="?")
    a = args.parse_args()
    if a.action == "calibrate":
        calibrate()
    elif a.action == "freeze":
        freeze(a.split)
    elif a.action == "lock":
        lock()
    elif a.action == "grade":
        grade(a.split)
    else:
        release()
