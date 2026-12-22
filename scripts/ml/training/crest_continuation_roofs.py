"""Reserve unseen roofs on native camera pixels and replay the frozen prior detector."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import evaluate_ridge_stop_choice as prior

data = prior.data
old = data.old
OUT = Path("docs/mooroolbark-residential/vicmap-crest-continuation")
WORK = Path(".run/vicmap-crest-continuation")


def register():
    if (OUT / "registration.json").exists():
        return
    OUT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    seen, chips = set(), set()
    for k in data.SPLITS:
        for r in data.photos(k):
            seen.add(r["id"])
            chips.add(r["image"]["sha256"])
    for r in old.corpus.records(data.PARENT / "paired-confirmation/drawings.jsonl"):
        seen.add(r["id"])
        chips.add(r["chip"])
    for f in data.roofs.cases.corpus.SURVEY.glob("*.jsonl"):
        for r in old.corpus.records(f):
            seen.add(r["id"])
            if "image" in r:
                chips.add(r["image"]["sha256"])
    for folder, dirs, files in os.walk(".run"):
        if folder == str(WORK):
            dirs.clear()
            continue
        seen.update(n[:39] for n in files if n.startswith("ID_"))
    source = old.read(data.OUT / "registration.json")
    excluded = set(source["train"]["cells"]) | set(source["dev"]["cells"])
    tiles = sorted(set(data.native.source.bank.source_sets()) - excluded)
    rows = data.native.native_windows(
        tiles, seen, chips, WORK / "originals", "optical-crest-continuation/fresh-v1/", 9
    )
    old.corpus.save(OUT / "fresh-photos.json", rows)
    allowed = [r["id"] for r in rows if old.roofs.sources.viable(r)]
    old.corpus.save(
        OUT / "registration.json",
        dict(
            cells=tiles,
            ids=allowed,
            invalidEaves=[r["id"] for r in rows if r["id"] not in allowed],
            photos=prior.model.parent.whole.sha(OUT / "fresh-photos.json"),
        ),
    )
    print(
        "Registered",
        len(allowed),
        "eligible original photos across",
        len(tiles),
        "tiles",
        flush=True,
    )


def rows():
    reg = old.read(OUT / "registration.json")
    if reg["photos"] != prior.model.parent.whole.sha(OUT / "fresh-photos.json"):
        raise ValueError("Registration changed")
    ids = set(reg["ids"])
    return [r for r in old.read(OUT / "fresh-photos.json") if r["id"] in ids]


def prepare():
    samples = [data.roofs.clean(r) for r in rows()]
    jobs = [(data.roofs.ROLE, r) for r in samples]
    data.old.roofs.source.vectors.make_maps(jobs)
    with ProcessPoolExecutor(5) as pool:
        failures = {u: e for u, e in pool.map(data.prior.prepare_native, jobs, chunksize=2) if e}
        raw = {
            r["id"]: r
            for r in pool.map(
                data.roofs.baseline, [r for r in samples if r["id"] not in failures], chunksize=2
            )
        }
        for r in samples:
            if r["id"] in failures:
                raw[r["id"]] = dict(
                    id=r["id"], g=r["metresPerPixel"], chip=r["image"]["sha256"], lines=[]
                )
        earlier = pool.map(
            data.prior.replay, [(role, r, raw[r["id"]]) for role, r in jobs], chunksize=2
        )
        result = list(
            pool.map(
                data.previous,
                [(role, r, b) for (role, r), b in zip(jobs, earlier, strict=True)],
                chunksize=2,
            )
        )
    old.corpus.save(OUT / "upstream-failures.json", failures)
    old.corpus.jsonl(WORK / "fresh-baseline.jsonl", result)
    print("Prepared", len(result), "with", len(failures), "upstream failures", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "prepare"))
    if p.parse_args().stage == "reserve":
        register()
    else:
        prepare()
