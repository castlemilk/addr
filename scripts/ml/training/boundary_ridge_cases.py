"""Load registered aerials and score a physical join against both independently surveyed ridge segments."""

from functools import lru_cache

import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window

from . import boundary_ridge_roofs as data
from .prepare_roof_crests import surveyed_crests
from .swiss_valley_labels import roof_heights
from .valley_span_metrics import line_match_pairs, measure

ctx = data.context
old, OUT, WORK = data.old, data.OUT, data.WORK
prior = data.prior


@lru_cache(maxsize=3)
def meshes(tile):
    return data.native.source.survey(tile)


def existing():
    baseline = {q["id"]: q for q in old.corpus.records(data.PARENT / "fresh-context.jsonl")}
    source = {r["id"]: r for r in data.data.rows()}
    lines = {d["id"]: d["after"] for d in old.corpus.records(data.PARENT / "fresh/drawings.jsonl")}
    for uid, packet in baseline.items():
        r = source[uid]
        im, eave, adj, shift, window = ctx.source_context(r, meshes(r["spatialGroup"]))
        if window != packet["window"]:
            raise ValueError("Different original window")
        for item in ctx.independent_context(adj, window):
            yield dict(
                source=uid,
                peer=item["id"],
                tile=r["spatialGroup"],
                window=window,
                photo=r["sourcePath"],
                origin=(np.asarray(r["pixelOrigin"]) + shift).tolist(),
                g=r["metresPerPixel"],
                sourceEave=eave,
                peerEave=item["eave"],
                sourceLines=ctx.shift_lines(lines[uid], shift),
                peerLines=item.get("independentRidges", []),
                archived=[q for q in packet["lines"] if q["component"] == item["id"]],
            )


def records(split):
    if split == "recheck":
        return list(existing())
    pairs = old.read(OUT / "registration.json")[split]
    rows = {r["id"]: r for r in old.read(OUT / (split + "-photos.json"))}
    draws = {d["id"]: d for d in old.corpus.records(OUT / (split + "-roof-drawings.jsonl"))}
    out = []
    for pair in pairs:
        source, peer = [rows[pair[k]] for k in ("source", "peer")]
        sw = np.asarray(source["window"])
        pw = np.asarray(peer["window"])
        lo = np.minimum(sw[:2], pw[:2])
        hi = np.maximum(sw[:2] + sw[2:], pw[:2] + pw[2:])
        origin = np.asarray(source["pixelOrigin"]) + sw[:2] - lo
        # Both eaves use the source's single registration against the common image;
        # independent line detections transfer by integer image-window offsets.
        a = ctx.shifted(prior.footprint(source["eave"]), sw[:2] - lo)
        b = ctx.shifted(prior.footprint(peer["eave"]), origin - np.asarray(peer["pixelOrigin"]))
        for row in (source, peer):
            if draws[row["id"]]["chip"] != row["image"]["sha256"]:
                raise ValueError("Unbound roof drawing")
        out.append(
            dict(
                **pair,
                g=0.1,
                photo=source["sourcePath"],
                origin=origin.tolist(),
                window=[*lo.tolist(), *(hi - lo).tolist()],
                sourceEave=a,
                peerEave=b,
                sourceLines=ctx.shift_lines(draws[source["id"]]["lines"], sw[:2] - lo),
                peerLines=ctx.shift_lines(draws[peer["id"]]["lines"], pw[:2] - lo),
            )
        )
    return out


def image(r):
    with rasterio.open(r["photo"]) as src:
        if src.res != (r["g"], r["g"]):
            raise ValueError("Native scale differs")
        return Image.fromarray(src.read((1, 2, 3), window=Window(*r["window"])).transpose(1, 2, 0))


def seam_height(path, mesh, origin):
    """Extrapolate the surveyed crest height from inside its own roof."""
    start, end = path
    stations = np.array([0.14, 0.27, 0.40, 0.60])
    xy = start + stations[:, None] * prior.base.unit(end - start)
    z = roof_heights((xy - origin) * [1.0, -1.0], mesh)[0]
    valid = np.isfinite(z)
    if valid.sum() >= 2:
        return float(np.polyfit(stations[valid], z[valid], 1)[1])
    return None


def reference(r):
    g = r["g"]
    org = np.asarray(r["origin"])
    surfaces = {k: np.asarray(meshes(r["tile"])[r[k]]) for k in ("source", "peer")}
    marks = {
        k: [np.asarray(q) * [1, -1] + org * g for q in surveyed_crests(surface)["ridge"]]
        for k, surface in surfaces.items()
    }
    marks["heightConflicts"] = []
    eligible = []
    for ti, t in enumerate(marks["peer"]):
        if len(t) != 2 or np.linalg.norm(t[1] - t[0]) < 2.0:
            continue
        anchors = []
        for si, s in enumerate(marks["source"]):
            if len(s) != 2 or np.linalg.norm(s[1] - s[0]) < 3.0:
                continue
            for u in (s, s[::-1]):
                for v in (t, t[::-1]):
                    cosine = prior.base.unit(u[1] - u[0]) @ prior.base.unit(v[1] - v[0])
                    gap = np.linalg.norm(u[1] - v[0])
                    if cosine > 0.985 and gap <= 0.65:
                        z = [
                            seam_height(u[::-1], surfaces["source"], org * g),
                            seam_height(v, surfaces["peer"], org * g),
                        ]
                        dz = abs(z[0] - z[1]) if None not in z else None
                        if dz is not None and dz <= 0.50:
                            anchors.append((gap, si, u, v, dz))
                        else:
                            marks["heightConflicts"].append(dict(mark=ti, sourceMark=si, gapM=dz))
        if anchors:
            _, si, u, v, dz = min(anchors, key=lambda q: q[0])
            eligible.append(dict(mark=ti, sourceMark=si, source=u, peer=v, heightDifferenceM=dz))
    return eligible, marks


def baseline(im, r):
    return prior.find(
        im,
        prior.footprint(r["sourceEave"]),
        r["g"],
        r["sourceLines"],
        [dict(id=r["peer"], eave=r["peerEave"], independentRidges=r["peerLines"])],
    )


def assess(lines, targets, g):
    truth = [e["peer"].tolist() for e in targets]
    paths = [(np.asarray(q["points"]) * g).tolist() for q in lines]
    score = measure(truth, paths)
    matches = line_match_pairs(truth, paths)
    return dict(
        misses=len(truth) - len(matches),
        false=len(paths) - len(matches),
        coveredM=score["coveredM"],
        markedM=score["markedM"],
        eligible=len(truth),
        drawn=len(paths),
        full=len(score["whole"]),
        unsupportedM=score["unsupportedM"],
    ), {i: j for i, j in matches}


def proximity(p, q):
    if (p[1] - p[0]) @ (q[1] - q[0]) < 0:
        p = p[::-1]
    share, off, cos = prior.base.core.parent.whole.overlap(q, p)
    return [
        round(float(v), 3)
        for v in (
            np.linalg.norm(p[0] - q[0]),
            np.linalg.norm(p[1] - q[1]),
            share,
            off if np.isfinite(off) else 100.0,
            cos,
        )
    ]


def diagnose():
    details = []
    for r in existing():
        refs, allmarks = reference(r)
        scores, matches = assess(r["archived"], refs, r["g"])

        def nearest(lines, q, scale):
            options = [
                (slot, proximity(p, q)) for slot, p in prior.base.paths(lines, scale).items()
            ]
            return sorted(
                options,
                key=lambda e: (
                    10 * (1 - e[1][4]) + min(5, e[1][3]) + min(15, (e[1][0] + e[1][1]) * 0.18)
                ),
            )[:2]

        for i, ref in enumerate(refs):
            if i in matches:
                continue
            near = nearest(r["sourceLines"], ref["source"], r["g"])
            far = nearest(r["peerLines"], ref["peer"], r["g"])
            details.append(
                dict(
                    source=r["source"],
                    peer=r["peer"],
                    tile=r["tile"],
                    miss=i,
                    mark=ref["mark"],
                    sourceMark=ref["sourceMark"],
                    sourceRef=(ref["source"] / r["g"]).tolist(),
                    peerRef=(ref["peer"] / r["g"]).tolist(),
                    sourceCandidates=near,
                    peerCandidates=far,
                )
            )
        for j, line in enumerate(r["archived"]):
            if j in matches.values():
                continue
            details.append(
                dict(
                    source=r["source"],
                    peer=r["peer"],
                    tile=r["tile"],
                    false=j,
                    line=line,
                    sourceMarks=[(p / r["g"]).tolist() for p in allmarks["source"]],
                    peerMarks=[(p / r["g"]).tolist() for p in allmarks["peer"]],
                )
            )
            image(r).save(WORK / "false-join-original.png")
            old.corpus.save(WORK / "false-join-context.json", r)
    old.corpus.save(WORK / "diagnosis.json", details)
    for v in details:
        if "false" in v:
            print("False", v["source"][:11], v["peer"][:11], v["line"]["decision"], flush=True)
            continue
        print(
            v["source"][:11],
            v["peer"][:11],
            v["sourceCandidates"][:1],
            v["peerCandidates"][:1],
            flush=True,
        )


if __name__ == "__main__":
    diagnose()
