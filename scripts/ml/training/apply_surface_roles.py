"""Freeze scope predictions, cover partitions and an independent archived panel."""

import pickle
from pathlib import Path

from . import archive_surface_roles as archive
from . import learn_surface_roles as learn
from . import predict_eave_context as prior
from . import predict_surface_roles as pred
from . import scope_surface_roles as scope
from .reserve_surface_roles import OUT, PACKET, ROOT, WORK, confirm, files, read, seal

RESULT = WORK / "scope.json"
EXPORT = ROOT / "scope-layers.json"
LOCK = OUT / "scope-lock.json"
SCORE = Path(__file__).with_name("assess_surface_roles.py")


def signatures():
    return files(
        learn.RULES, archive.RECORD, prior.LOCK, RESULT, EXPORT, pred.LOCK, __file__, SCORE
    )


def get():
    pred.check()
    for f in [archive.RECORD, learn.RULES, pred.LOCK, prior.LOCK]:
        confirm(read(f)["files"])
    net = pickle.loads(learn.MODEL.read_bytes())
    heads = pred.tr.load()
    rows = read(PACKET)["rows"]
    proposals = read(prior.PRED)
    local = read(pred.extract.LOCAL)
    previous = read(archive.ARCHIVE)
    group = list(local.values()) + list(previous.values())
    pred.tr.infer(heads, group)
    scope.classify(net, group)
    results = {
        k: scope.choose(net, frame, proposals[k], pred.offer.others(rows, rows[k]))
        for k, frame in local.items()
    }
    pred.collisions.resolve(rows, results)
    for k, t in results.items():
        pred.dec.finish_parts(t, rows[k]["g"])
    old = {}
    for k, f in previous.items():
        baseline = pred.dec.decode(f, [], read(pred.cal.POLICY)["threshold"])
        t = scope.choose(net, f)
        for case in (baseline, t):
            pred.dec.finish_parts(case, f["g"])
        old[k] = dict(first=baseline, scoped=t)
    return dict(local=results, archive=old)


def main():
    result = get()
    seal(RESULT, result)
    seal(EXPORT, pred.export(result["local"]))
    seal(LOCK, dict(files=signatures()))
    print(sum(r["picks"]["final"] is not None for r in result["local"].values()), "selected")


if __name__ == "__main__":
    main()
