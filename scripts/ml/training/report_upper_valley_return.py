"""Compare the 24 Cambridge return in the live roof drawing, human marks and two native aerials."""

import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageDraw

from . import mooroolbark_vicmap_corpus as vicmap
from .check_roof_junction_returns import OUT, WORK, previous
from .report_cambridge_wings import board, stroke
from .small_eave_returns import digest, read, write
from .train_intersecting_pitches import rows
from .valley_span_metrics import measure

COLORS = dict(valley="#fda3ec", hip="#75e3ee", ridge="#78e9b8")


def query(scene, uid, study=True):
    s = read(Path("data/scenes") / scene / "latest.json")
    params = dict(id=scene, object=uid, version=s["model_signature"])
    if study:
        params["valleyChecks"] = "pitchstudy"
    with urlopen(
        "http://127.0.0.1:3008/api/scenes/roof-network?" + urlencode(params), timeout=180
    ) as response:
        return json.load(response)


def live(name, scene, uid):
    path = WORK / (name + "-live.json")
    capture = read(path) if path.is_file() else query(scene, uid)
    if (
        name == "24"
        and capture["modelRetrace"].get("junctionReturns", {}).get("version")
        != "aerial-junction-return-v1"
    ):
        raise ValueError("The opposite-rim comparison requires the archived v1 drawing")
    prior = read(previous.WORK / (name + "-live.json"))
    assert capture["sourceSha256"] == prior["sourceSha256"]
    if not path.is_file():
        write(path, capture)
    return prior["modelRetrace"], capture["modelRetrace"]


def panel(base, lines, lo, factor, primary, endpoints=False):
    canvas = base.copy()
    d = ImageDraw.Draw(canvas)
    for q in lines:
        if q is primary:
            continue
        stroke(d, *((np.array(q["points"]) - lo) * factor), COLORS[q["kind"]], 2)
    xy = (np.array(primary["points"]) - lo) * factor
    stroke(d, *xy, COLORS[primary["kind"]], 4)
    if endpoints:
        for x, y in xy:
            d.ellipse((x - 4, y - 4, x + 4, y + 4), outline="#ffe397", width=2)
    return canvas


def main():
    r = next(r for r in rows("human-evaluation") if r["scene"] == "house-30296")
    g = r["metresPerPixel"]
    old, new = live("24", r["scene"], r["id"])
    for sample in [
        ("29", "house-30286", "37ff5c02f77869d5"),
        ("sweetland", "mooroolbark-50011498-17-118443-80412", "a1622e674e939083"),
    ]:
        before, after = live(*sample)
        assert before == after
    assert (
        old["crestContacts"] == new["crestContacts"]
        and old["eaveKeypoints"] == new["eaveKeypoints"]
    )
    (event,) = new["junctionReturns"]["lines"]
    predicted = [
        next(q for q in graph["lines"] if q["id"] == event["line"]) for graph in (old, new)
    ]
    assert [q["kind"] for q in predicted] == ["hip", "valley"]
    truth = r["internalLines"]
    target = min(
        (q for q in truth if q["kind"] == "valley"),
        key=lambda q: np.linalg.norm(np.subtract(*q["points"])),
    )
    hip = min(
        (q for q in truth if q["kind"] == "hip"),
        key=lambda q: np.linalg.norm(np.subtract(*q["points"])),
    )
    ref = np.array(target["points"]) * g
    hip_m = float(np.linalg.norm(np.subtract(*hip["points"])) * g)
    native = next(q for q in vicmap.records(vicmap.REPORT / "corpus.jsonl") if q["id"] == r["id"])
    paths = [Path(r["image"]["path"]), vicmap.WORK / "chips" / (r["id"] + ".png")]
    assert [digest(p) for p in paths] == [r["image"]["sha256"], native["chipSha256"]]
    summary = dict(
        scene=r["scene"],
        object=r["id"],
        sourceSha256=r["image"]["sha256"],
        vicmapSha256=native["chipSha256"],
        metresPerSourcePixel=[g, native["g"]],
        humanValley=target["points"],
        humanHip=hip["points"],
        hipLengthM=hip_m,
        hipLengthNativePixels=[hip_m / g, hip_m / native["g"]],
    )
    hip_refs = [q for q in truth if q["kind"] == "hip"]
    archive = WORK / "default-after.json"
    standard = read(archive) if archive.is_file() else query(r["scene"], r["id"], study=False)
    if (
        standard["modelRetrace"].get("junctionReturns", {}).get("version")
        != "aerial-junction-return-v1"
    ):
        raise ValueError("The standard comparison requires the archived v1 drawing")
    regular = standard["modelRetrace"]
    assert regular["lines"] == standard["modelDrawing"]["lines"]
    (regular_return,) = regular["junctionReturns"]["lines"]
    assert sorted(regular_return["after"]) == sorted(event["after"])
    summary["standardModel"] = dict(foldCount=len(regular["lines"]), valley=regular_return)
    for arm, graph, p in zip(("before", "after"), (old, new), predicted, strict=True):
        actual = np.array(p["points"]) * g
        error = min((np.linalg.norm(ref - q, axis=1) for q in (actual, actual[::-1])), key=np.max)
        valleys = [np.array(q["points"]) * g for q in graph["lines"] if q["kind"] == "valley"]
        hips = [np.array(q["points"]) * g for q in graph["lines"] if q["kind"] == "hip"]
        result = measure([np.array(q["points"]) * g for q in hip_refs], hips)
        assert set(result["matches"]) == set(range(len(hip_refs))) - {hip_refs.index(hip)}
        target_measure = measure([ref], [actual] if p["kind"] == "valley" else [])
        assert np.isclose(target_measure["coveredM"], measure([ref], valleys)["coveredM"])
        summary[arm] = dict(
            kind=p["kind"],
            points=p["points"],
            drawingLengthM=float(np.linalg.norm(actual[1] - actual[0])),
            valley=target_measure,
            matchedHips=len(result["matches"]),
            endpointErrorsM=error.tolist(),
            totalFolds=len(graph["lines"]),
        )
    assert summary["before"]["valley"]["matches"] == [] and summary["after"]["valley"]["whole"] == [
        0
    ]
    frozen = next(
        q for q in map(json.loads, (WORK / "predictions.jsonl").open()) if q["id"] == r["id"]
    )
    for arm, graph in (("before", old), ("after", new)):
        assert frozen[arm] == [q["points"] for q in graph["lines"] if q["kind"] == "valley"]
        for kind in ("ridge", "hip"):
            assert frozen["otherFolds"][kind][arm] == [
                q["points"] for q in graph["lines"] if q["kind"] == kind
            ]
    write(OUT / "24-cambridge.json", summary)
    # Use native samples throughout. Only crop and magnify for presentation.
    with Image.open(paths[0]) as src:
        original = src.convert("RGB")
    lo = np.floor(ref.mean(0) / g - [22, 22]).astype(int)
    hi = lo + [40, 40]
    mag = 8
    base = original.crop((*lo, *hi)).resize(tuple((hi - lo) * mag), Image.Resampling.NEAREST)
    panes = [
        ("Original aerial", base),
        ("Earlier drawing", panel(base, old["lines"], lo, mag, predicted[0])),
        ("Revised drawing", panel(base, new["lines"], lo, mag, predicted[1], True)),
        ("Human edit", panel(base, truth, lo, mag, target)),
    ]
    board(
        "24 Cambridge Road · upper roof return",
        "The same native crop in all four panels. Gold rings mark the two fitted junctions.",
        panes,
        "Pink marks valleys, blue marks hips and green marks ridges. The separate 18 cm human hip sits at the lower-left end of the valley.",
        OUT / "24-cambridge-upper-valley.png",
    )
    scene = read(Path("data/scenes") / r["scene"] / "latest.json")
    chip_box = np.rint(vicmap.world(np.array([lo, hi]), scene) - native["bounds"][:2]).astype(int)
    with Image.open(paths[1]) as src:
        other = (
            src.convert("RGB")
            .crop((*chip_box[0], *chip_box[1]))
            .resize(base.size, Image.Resampling.NEAREST)
        )
    board(
        "Upper junction in two aerials",
        "Both crops show the same area in their own native pixels.",
        [("Scene aerial · 12.7 cm/pixel", base), ("Vicmap · 11.8 cm/pixel", other)],
        "The tiny hip spans 1.4–1.5 pixels. Its rise cannot be read independently here.",
        OUT / "24-cambridge-native-aerials.png",
    )


if __name__ == "__main__":
    main()
