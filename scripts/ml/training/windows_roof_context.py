"""An inference manifest without targets. Locations for uncatalogued buildings are coarse clicks."""

from PIL import Image
from shapely import Polygon

from .reserve_roof_context import BASE, FIXED, FRAMES, OUT, SPLIT, WORK, digest, parent, read, seal

WINDOWS = WORK / "windows.json"
CLICKS = OUT / "clicks.json"


def training_clicks():
    # Prompt-only benchmark for buildings having no address seeds. Never pass the box or level into the detector.
    rows = (
        parent.development("train")
        + parent.development("calibration")
        + read(BASE / "check-levels.json")["rows"]
    )
    return {
        r["id"]: [16 * round(x / 16) for x in Polygon(*r["primary"]).centroid.coords[0]]
        for r in rows
    }


def main():
    groups = read(SPLIT)["groups"]
    if not CLICKS.exists():
        seal(CLICKS, training_clicks())
    points = read(CLICKS)
    records = []

    def add(row, role, point, photo, mask, initial=None):
        x, y = point
        with Image.open(photo) as im:
            w, h = im.size
        if digest(photo) != row["sha"]:
            raise ValueError(photo)
        # Second pass uses only the prompt and a fixed 34 m search width.
        side = min(w, h, round(34 / row["g"]))
        u = min(max(0, int(x - side / 2)), w - side)
        v = min(max(0, int(y - side / 2)), h - side)
        records.append(
            dict(
                id=str(row["id"]),
                role=role,
                point=point,
                photo=photo,
                sha=row["sha"],
                g=row["g"],
                mask=str(mask / (row["sha"] + ".npz")),
                size=[w, h],
                crop=[u, v, u + side, v + side],
                initial=initial,
            )
        )

    for role in ("train", "calibration"):
        for r in groups[role]:
            add(
                r,
                role,
                points[r["id"]],
                r["photo"],
                (parent.BASE if r["id"].startswith("prior-") else parent.WORK) / "sam",
            )
    for r in groups["previous"]:
        for k, pt in points.items():
            if k[:3] == r["id"]:
                add(dict(r, id=k), "previous", pt, r["photo"], parent.WORK / "sam")
    frames = {str(z["n"]): z for z in read(FRAMES)["cases"]}
    for r in groups["challenge"]:
        seed = frames[r["id"]]["display"][:2]
        add(r, "challenge", seed, r["photo"], WORK / "masks")
    observed = {k: p for k, _, _, _, p in parent.records()}
    for row in read(FIXED):
        p = observed[row["code"]]
        add(
            row,
            "local",
            list(p.centroid.coords[0]),
            row["path"],
            parent.BASE / "sam",
            parent.dump(p),
        )
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("ID collision")
    print(len(records), "queries")
    seal(WINDOWS, records)


if __name__ == "__main__":
    main()
