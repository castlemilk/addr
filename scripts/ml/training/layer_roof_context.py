"""Output separate full-extent and main-roof proposals. Each remains distinct from any approved outline."""

from shapely import Polygon

from . import features_roof_context as f
from . import predict_roof_context as p
from . import surfaces_roof_context as net
from .hold_roof_context import EXT
from .reserve_roof_context import FIXED, OUT, WORK, digest, read, seal, verify

FROZEN = OUT / "layers-lock.json"
PRED = WORK / "layers.json"
EXTRA = WORK / "extra-assembly.json"


def evaluate():
    verify()
    if p.bind() != read(p.LOCK)["files"]:
        raise ValueError("first lock")
    windows = read(EXT)
    f.cv2.setNumThreads(1)
    if not EXTRA.exists():
        seal(EXTRA, [f.one(w) for w in windows])
    a, t = net.reload()
    full, strict = p.train.reload()
    jtol = p.guard.threshold()
    initial = read(p.PRED)
    batch = read(p.DATA)["rows"] + read(EXTRA)
    catalog = {str(z["id"]): z for z in read(FIXED)}
    for r in batch:
        r["anchor"] = r["options"][0]["shape"] if r["options"] else None
    result = {}
    for r in batch:
        k = r["id"]
        opts = r["options"]
        if not opts:
            result[k] = dict(
                drawings={
                    name: None for name in ("before", "after", "main", "primary", "final", "extent")
                },
                reason="no detection",
                draft="no detection",
                surface=None,
            )
            continue
        primary, extent, chosen, reason = net.select(opts, net.choices(a, opts), t)
        near = [q for _, _, q in p.nearby(r, batch, catalog)]
        anchor = Polygon(*r["anchor"])
        if chosen:
            grow = Polygon(*opts[chosen]["shape"]) - anchor
            if any(grow.distance(z) * r["g"] < 0.2 for z in near):
                chosen = 0
                reason = "mapped neighbour"
        if k in initial:
            before = initial[k]["drawings"]["before"]
            after = initial[k]["drawings"]["after"]
            draft = initial[k]["reason"]
        else:
            before = r["native"]
            idx, _, _, m = p.train.selection(full, opts, strict)
            q, draft = p.guard.join(opts, idx, m, r["g"], near)
            if q and m[idx] < jtol:
                q, draft = None, "low gain"
            after = p.dump(q) if q else r["anchor"]
        drawings = dict(
            before=before,
            after=after,
            main=opts[primary]["shape"],
            primary=opts[chosen]["shape"],
            extent=opts[extent]["shape"],
        )
        # Keep a secondary shape separate from the primary outline, never infer ownership from contact.
        main = Polygon(*drawings["primary"])
        wing = Polygon(*drawings["extent"]) - main
        risk = any(wing.distance(z) * r["g"] < 0.2 for z in near)
        pieces = [
            p.dump(v)
            for v in getattr(wing, "geoms", [wing])
            if v.geom_type == "Polygon" and v.area * r["g"] ** 2 >= 1
        ]
        result[k] = dict(
            drawings=drawings,
            reason=reason,
            draft=draft,
            surface=dict(pieces=pieces, nearby=risk, source=opts[extent]["src"]),
        )
    seal(PRED, result)
    files = [p.LOCK, PRED, net.META, net.MODEL, EXT, EXTRA, __file__, p.ARCHIVE]
    for w in windows:
        files.extend([w["mask"], w["photo"], p.CACHE / (w["id"] + ".npz")])
    seal(FROZEN, dict(files={str(h): digest(h) for h in files}, count=len(result)))
    print(len(result), digest(FROZEN))


if __name__ == "__main__":
    evaluate()
