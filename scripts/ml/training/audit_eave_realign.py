"""Rebuild the sealed score pairs, run inference again and check all diagnostic inputs."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import gallery_eave_realign as gallery
from . import judge_eave_realign as raw
from . import predict_eave_realign as live
from . import result_eave_realign as last
from .reserve_eave_realign import BASE, OUT, WORK, check, digest, previous, read, save, source

DECISION = OUT / "decision.json"


def replay():
    predict = live.Predictor()
    frozen = read(last.square.PRED)
    orig = read(previous.PRED)["local"]
    inputs = list(source.local_inputs())
    rechecked = []
    for x, before, r in zip(inputs, orig, frozen["local"], strict=True):
        if x["code"] != r["code"] or before["code"] != r["code"]:
            raise ValueError("Wrong site")
        p = source.poly(before["shapes"]["after"])
        q = predict.predict(p, x["rgb"], x["g"], x["frame"], list(raw.run.neighbours(x, inputs)))
        if not q.footprint.equals(source.poly(r["shapes"]["after"])):
            raise ValueError(r["code"])
        if ((q.level_draft | q.other_surface_draft) ^ q.footprint).area > 1.0e-4:
            raise ValueError("Partition drifts")
        rechecked.append(r["code"])
    print("Original inputs rerun", len(rechecked))
    regional = []
    for group in ["unseen", "confirmation"]:
        for r in frozen[group]:
            if r["kind"] != "overrun":
                continue
            p, q = [source.poly(r["shapes"][k]) for k in ("before", "after")]
            if p.equals(q):
                continue
            rgb = np.asarray(Image.open(r["image"]["path"]).convert("RGB"))
            if not predict.predict(p, rgb, r["g"]).footprint.equals_exact(q, 0.0001):
                raise ValueError("Regional drift " + r["code"])
            regional.append(r["code"])
    print("Changed regional inputs rerun", len(regional))
    return len(set(rechecked)), len(set(regional))


def validate():
    check()
    for path in ("before", "after"):
        log = (WORK / (path + ".log")).read_text()
        if not json.loads(log[log.index("{") :])["ok"]:
            raise ValueError(path)
    for r in [raw.run, live.surfaces, live.centre, live.joint, last.square.parent, last.square]:
        if r.signature() != read(r.LOCK):
            raise ValueError(r.LOCK)
    for doc in [
        raw.REPORT,
        gallery.final.layers.REPORT,
        gallery.final.REPORT,
        last.paired.REPORT,
        last.REPORT,
    ]:
        for name, h in read(doc)["files"].items():
            if digest(Path(name)) != h:
                raise ValueError(name)
    if gallery.build() != gallery.HTML.read_text():
        raise ValueError("Gallery changed")
    for k, run in [("joint", live.joint), ("margin", last.square.parent), ("angle", last.square)]:
        if json.loads(json.dumps(run.run())) != read(run.PRED):
            raise ValueError(k)
    print("All final decisions reproduced")
    for mod in [raw, last]:
        rows = mod.evaluate()
        if json.loads(json.dumps(rows)) != read(mod.DETAIL):
            raise ValueError(mod.DETAIL)
        calc = raw.summarize(rows) if mod is raw else last.report(rows)
        if json.loads(json.dumps(calc)) != read(mod.REPORT):
            raise ValueError(mod.REPORT)
    print("Reproduced both score joins")
    nlocal, regional = replay()
    files = [
        Path(__file__),
        Path(live.__file__),
        Path(gallery.__file__),
        gallery.TEMPLATE,
        gallery.HTML,
        gallery.REVIEWS,
        *(OUT / (k + ".png") for k in ("236", "231", "250")),
        raw.REPORT,
        gallery.final.layers.REPORT,
        gallery.final.REPORT,
        last.paired.REPORT,
        last.REPORT,
    ]
    return dict(
        parent=BASE,
        recheckedLocal=nlocal,
        changedRegional=regional,
        decision="Hold. Keep the previous model and the original annotations. The protected perimeter helps injected overruns only.",
        files={str(p): digest(p) for p in files},
    )


if __name__ == "__main__":
    result = validate()
    if DECISION.exists():
        if read(DECISION) != result:
            raise ValueError("Changed decision")
    else:
        save(DECISION, result)
    print(digest(DECISION))
