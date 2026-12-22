"""Original RGB, candidates and geofences only. No survey answer or height products."""

from pathlib import Path

import cv2
import numpy as np
import torch

from .. import roof_contact_detector as previous
from .. import roof_student_network as network
from .. import roof_student_patch as patch
from .collect_contact_rows import TESTS, before, collect_row, load, local_images
from .section_rank_data import bank, tables
from .student_roof_data import CHIPS, DEST, WORK, digest, prev, read, write

HEAD = ("calibration", "wide-calibration")
TEST = (*TESTS, "local", "fresh", "new")
NAMES = ("student", "repeat", "control", "counterpart")


def raw(g):
    if g == "new":
        meta = read(WORK / "new.json")
        if (
            meta["plan"] != digest(DEST / "reserve.json")
            or meta["photo"] != digest(WORK / "new.npy")
            or meta["base"] != digest(prev.OUT / "scale.json")
        ):
            raise ValueError("Different blind bank")
        return meta["rows"], np.load(WORK / "new.npy")
    return load(g)


def calibration(g):
    from .lower_section_neighbours import locations
    from .review_contact import photo

    if g not in HEAD:
        raise ValueError("Wrong split")
    votes = before.select.votes(
        np.load(prev.CACHE / (g + "-responses.npy")), np.load(prev.CACHE / (g + "-colour.npy"))
    )
    chips = before.pixels.pixels.load(g)
    paths = locations()
    photos = read(bank.WORK / "calibration-images.json")["photos"]
    model = before.load()
    offset = 0
    from shapely import from_wkt

    for t, rows, x, _, neighbours in tables(g, context=True):
        i = 0
        for r in rows:
            n = r["count"]
            u = r["uid"]
            if not n:
                continue
            s = slice(offset, offset + n)
            arg = (from_wkt(r["p"]), r["edges"], r["q"])
            _, b = before.evaluate(
                *arg, votes[s], x[i : i + n], 0.125, model, neighbours=neighbours[u]
            )
            row, vec = collect_row(
                g, u, t, r["key"], *arg, x[i : i + n], votes[s], chips[s], 0.125, neighbours[u], b
            )
            i += n
            offset += n
            if vec is None:
                continue
            if g == "wide-calibration":
                path = photo(t, u, bank.WORK / g, paths[t][0])
                if t != photos[u]["tile"]:
                    raise ValueError("Wrong development tile")
            else:
                path = Path(photos[u]["path"])
            row["tile"] = photos[u]["tile"]
            yield row, vec, cv2.imread(str(path))[:, :, ::-1].copy()
    if offset != len(votes):
        raise ValueError("Bad calibrator")


def stream(g):
    if g in HEAD:
        yield from calibration(g)
        return
    rows, vec = raw(g)
    if g in TESTS:
        photos = read(bank.WORK / (g + "-images.json"))["photos"]
    if g == "local":
        images = iter(local_images())
    for r in rows:
        uid = r["uid"]
        if g == "local":
            k, _, _, _, rgb, _, _ = next(images)
            if k != uid:
                raise ValueError("Local image changed")
        else:
            if g == "new":
                path = CHIPS / (uid + ".png")
            elif g in TESTS:
                path = Path(photos[uid]["path"])
            else:
                path = prev.WORK / "chips" / (uid + ".png")
            rgb = cv2.imread(str(path))[:, :, ::-1].copy() if "position" in r else None
        yield r, vec[r["position"]] if "position" in r else None, rgb


def collect(g):
    rows = []
    x = []
    photos = []
    prior = previous.weights()
    for r, feature, rgb in stream(g):
        info = dict(r)
        if feature is not None:
            q = r["ring"]
            image = patch.photograph(rgb, patch.window(q, r["g"]))
            info.update(
                position=len(x),
                veto=before.guard.competing_edge(rgb, q, r["g"]) if g == "local" else None,
            )
            from shapely import from_wkt

            earlier = previous.gate.decide(
                from_wkt(r["p"]),
                r["edge"],
                q,
                r["j"],
                r["g"],
                r["prior"],
                feature,
                None,
                prior,
                clearance=r["clearance"],
                complete=g != "local",
            )
            info["baseline"] = earlier["pick"]
            photos.append(image)
            x.append(feature)
        else:
            info["baseline"] = info["prior"]
        rows.append(info)
    f = WORK / (g + "-photo.npz")
    np.savez(f, x=np.vstack(x), patches=np.stack(photos))
    write(
        f.with_suffix(".json"), dict(rows=rows, sha=digest(f), patch=digest(Path(patch.__file__)))
    )
    print(g, len(rows), len(x), flush=True)


def embeddings(g, device):
    f = WORK / (g + "-photo.npz")
    if not f.exists():
        collect(g)
    record = read(f.with_suffix(".json"))
    if record["sha"] != digest(f) or record["patch"] != digest(Path(patch.__file__)):
        raise ValueError("Changed samples")
    photos = np.load(f)["patches"]
    result = {}
    codes = {}
    for name in NAMES:
        path = DEST / (name + ".npz")
        codes[name] = digest(path)
        if codes[name] != read(path.with_suffix(".json"))["weights"]:
            raise ValueError("Model changed")
        m = network.restore(path, device)
        result[name] = np.vstack(
            [network.predict(m, b) for b in np.array_split(photos, 1 + len(photos) // 192)]
        )
    y = WORK / (g + "-features.npz")
    np.savez(y, **result)
    write(
        y.with_suffix(".json"),
        dict(
            inputs=digest(f.with_suffix(".json")),
            sha=digest(y),
            models=codes,
            code=digest(Path(network.__file__)),
        ),
    )


def values(g):
    f = WORK / (g + "-photo.npz")
    y = WORK / (g + "-features.npz")
    meta = read(y.with_suffix(".json"))
    info = read(f.with_suffix(".json"))
    if (
        meta["inputs"] != digest(f.with_suffix(".json"))
        or meta["sha"] != digest(y)
        or meta["code"] != digest(Path(network.__file__))
        or info["sha"] != digest(f)
        or any(digest(DEST / (n + ".npz")) != s for n, s in meta["models"].items())
    ):
        raise ValueError("Mismatched features")
    return info["rows"], np.load(f)["x"], dict(np.load(y))


if __name__ == "__main__":
    import sys
    import time

    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    for g in sys.argv[1:] or ("validation", *HEAD, *TEST):
        if not (WORK / (g + "-photo.npz")).exists():
            collect(g)
        for _ in range(60):
            if (DEST / "counterpart.json").is_file():
                break
            time.sleep(2)
        embeddings(g, device)
