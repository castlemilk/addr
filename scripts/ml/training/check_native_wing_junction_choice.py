"""Check single-capture decisions against known positive and contradictory Vicmap marks."""

import shutil
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import roof_cover_registration, roof_form_router
from .. import wing_junction_choice as model
from .. import wing_valley_spans as old
from ..roof_terrace_evidence import RoofImage
from . import mooroolbark_vicmap_corpus as vicmap
from .roof_cover_drawings import pitched_input
from .small_eave_returns import digest, read, write
from .terrace_rim_learning import reference_pairs
from .train_vicmap_long_folds import enrollment, local_marks
from .train_wing_junction_choice import WORK
from .valley_span_metrics import measure


def observe(job):
    role, r, policies = job
    cv2.setNumThreads(1)
    path = vicmap.WORK / "chips" / (r["id"] + ".png")
    if digest(path) != r["chipSha256"]:
        raise ValueError("Source changed")
    with Image.open(path) as im:
        photo = im.convert("RGB")
    g = r["g"]
    roof = Polygon(r["rings"][0], r["rings"][1:])
    source = dict(g=g, photo=r["chipSha256"], ring=r["rings"][0], holes=r["rings"][1:])
    optics = dict(image=photo, views=[], origin=(0, 0), factor=1)

    def pitched():
        return roof_cover_registration.resolve(
            photo, roof, g, pitched_input(source, photo, roof), optics=optics
        )

    graph = roof_form_router.draw(
        photo,
        roof,
        g,
        pitched,
        optics=optics,
        source_photo=source["photo"],
        include_wing_spans=False,
    )
    views = [RoofImage(photo, roof, g)]
    oldcard, weights = old.registered()
    session, fuse = old.field_models()
    inp = old.observe(graph, roof, g, views, weights, session)
    basis = graph
    if inp is not None:
        outline, _, entries, prior = old.choose(inp, g, fuse)
        basis = old.draw(graph, outline, g, entries, prior, oldcard["policy"]["single"])
        measures = model.inspect_pairs(inp, graph, views, g, model.registered()[1])
    marks = local_marks(role, r)
    expected = np.asarray([q["points"] for q in marks]).reshape(-1, 2, 2) * g
    isval = np.asarray([q["kind"] == "valley" for q in marks], bool)

    def lines(rr):
        return (
            np.asarray([q["points"] for q in rr["lines"] if q["kind"] == "valley"]).reshape(
                -1, 2, 2
            )
            * g
        )

    ref = expected[isval]
    base = lines(basis)
    before = set(measure(ref.tolist(), base.tolist())["matches"])
    results = []
    for pol in policies:
        out = basis
        if inp is not None:
            out, evidence = model.selection(
                graph,
                inp,
                g,
                measures,
                model.fusion(),
                dict(**pol, capture="single"),
                legacy=(basis, prior),
            )
            if pol.get("verifyFinal"):
                out = model.finish(graph, out, evidence, outline, g, views, model.registered()[0])
        if pol.get("preservePrevious"):
            out = basis
        p = lines(out)
        hit = set(measure(ref.tolist(), p.tolist())["matches"])
        old_ids = {tuple(sorted(map(tuple, q))) for q in base}
        new = np.asarray([q for q in p if tuple(sorted(map(tuple, q))) not in old_ids]).reshape(
            -1, 2, 2
        )
        mates = reference_pairs(new, expected)
        wrong = sum(m.any() and not (m & isval).any() for m in mates)
        results.append(
            dict(
                lost=len(before - hit),
                won=len(hit - before),
                contradicted=int(wrong),
                unverified=int((~mates.any(1)).sum()),
                marked=len(ref),
            )
        )
    return dict(id=r["id"], role=role, photo=r["chipSha256"], policies=results)


def main():
    card = read(WORK / "selected.json")
    previous = card.get("nativeCalibration", {}).get("choices", [card["policy"]["single"]])[0]
    # The former release required a second photograph to overrule an existing valley.
    # Test the proposed removal as a challenger on partial native drawings.
    opts = [
        previous,
        *[{**previous, "withdraw": 0, "add": max(previous["add"], a)} for a in (0, 0.75, 0.85, 2)],
        *[
            {**previous, "withdraw": 0, "add": 0.78, "keep": k}
            for k in (0.2, 0.28, 0.45, 0.62, 0.80, 2)
        ],
        {**previous, "withdraw": 0, "preservePrevious": True},
    ]
    enrolled = enrollment()
    rows = [(role, r, opts) for n in ("fit", "earlier", "tune", "check") for role, r in enrolled[n]]
    with ProcessPoolExecutor(6) as pool:
        allr = list(pool.map(observe, rows, chunksize=1))
    counts = [
        {
            k: sum(r["policies"][i][k] for r in allr)
            for k in ("lost", "won", "contradicted", "unverified", "marked")
        }
        for i in range(len(opts))
    ]
    # Preserve established protection on single imagery unless independently confirmed
    # local evidence proves the withdrawal is safe and improves a marked line.
    choice = next(
        i
        for i, q in enumerate(counts)
        if not q["lost"] and not q["contradicted"] and (i > 0 or q["won"] > 0)
    )
    card["policy"]["single"] = opts[choice]
    card["nativeCalibration"] = dict(
        roofs=len(rows), choices=opts, counts=counts, selected=choice, rows=allr
    )
    write(WORK / "selected.json", card)
    shutil.copyfile(WORK / "selected.json", model.MODEL.with_suffix(".json"))
    print(counts, opts[choice], flush=True)


def verify_final():
    card = model.registered()[0]
    opts = [{**card["policy"]["single"], "verifyFinal": True}]
    roles = enrollment()
    jobs = [
        (role, r, opts) for part in ("fit", "earlier", "tune", "check") for role, r in roles[part]
    ]
    with ProcessPoolExecutor(5) as pool:
        result = list(pool.map(observe, jobs, chunksize=1))
    total = {
        k: sum(r["policies"][0][k] for r in result)
        for k in ("marked", "lost", "won", "contradicted", "unverified")
    }
    write(WORK / "native-verification.json", dict(roofs=len(result), outcomes=total))
    print(total, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-final", action="store_true")
    (verify_final if parser.parse_args().verify_final else main)()
