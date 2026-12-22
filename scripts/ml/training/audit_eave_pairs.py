"""Review-only registration. Never pass diagnostics or targets to the model."""

from pathlib import Path

from shapely import Polygon
from shapely.affinity import translate

from .capture_eave_pairs import BASE, OUT, digest, read
from .train_eave_observer import seal

REG = OUT.parent / "eave-fascia/registration.json"
SOURCE = BASE.parent / "labels.json"
DB = Path(".run/roof-model-loop/roof-atlas/dashboard.json")


def main():
    old = read(BASE)["files"]
    for f, v in [(REG, read(REG.with_name("decision.json"))["files"]), (SOURCE, old), (DB, old)]:
        if digest(f) != v[str(f)]:
            raise ValueError(f)
    reg = read(REG)
    marks = read(SOURCE)
    data = []
    for r in read(DB)["rows"]:
        if r["kind"] != "local":
            continue
        m = r["review"]
        key = str(m["number"])
        record = marks[key]
        view = reg[r["code"]]
        if r["sha"] != view["sha"]:
            raise ValueError("Photo mismatch")
        a = Polygon(*m["targets"][record["saved"]]["truth"])
        ready = view["status"] in ("offset", "close")
        dx, dy = view["px"] if ready else [0, 0]
        b = translate(a, dx, dy)
        target = m["targets"].get(record["redraw"])
        old = record.get("iou")
        tag = "No redraw"
        projected = None
        if target:
            y = Polygon(*target["truth"])
            projected = b.intersection(y).area / b.union(y).area
            if abs(old - a.intersection(y).area / a.union(y).area) > 1.0e-7:
                raise ValueError(key)
            if old >= 0.8:
                tag = "Above threshold initially"
            elif not ready:
                tag = "Weak registration"
            elif projected >= 0.80:
                tag = "Above threshold after registration"
            elif projected < old:
                tag = "Worse after registration"
            else:
                tag = "Residual shape difference"
        data.append(
            dict(
                id=int(key),
                source=r["code"],
                group=record["saved"],
                status=view["status"],
                shift=[dx, dy],
                metres=[dx * r["g"], dy * r["g"]],
                agreement=view.get("agree"),
                before=old,
                after=projected,
                category=tag,
                note=m["note"],
                photo=r["photo"],
                saved=m["targets"][record["saved"]]["truth"],
                redraw=target["truth"] if target else None,
            )
        )
    if len(data) != 190 or sum(x["before"] is not None and x["before"] < 0.80 for x in data) != 114:
        raise ValueError("Disagreements")
    seal(OUT / "alignment.json", data)


if __name__ == "__main__":
    main()
