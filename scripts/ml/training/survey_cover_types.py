"""Read structural types only on training/validation. Never infer usage from a bare footprint."""

import re
import sys
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .reserve_contact_check import ROOT, digest, prev, read, write
from .reserve_cover_roofs import CACHE, jobs


def extract(job):
    folder, tiles = job
    ids = set()
    for t in tiles:
        ids.update(uid for uid, _ in read(folder / (t + ".roofs.json")))
    file = folder / "bern.citygml.zip"
    out = {}
    if file.exists():
        with zipfile.ZipFile(file) as arch, arch.open(arch.namelist()[0]) as stream:
            active = None
            want = False
            for line in stream:
                if b"<bldg:Building " in line:
                    active = re.search(rb'gml:id="([^"]+)"', line)[1].decode()
                    if active not in ids:
                        active = None
                    want = False
                elif active and b'name="OBJEKTART"' in line:
                    want = True
                elif want and b"<gen:value>" in line:
                    val = line.split(b"<gen:value>")[1].split(b"</gen:value>")[0].decode()
                    out.setdefault(active, set()).add(val)
                    want = False
                elif active and b"</bldg:Building>" in line:
                    active = None
        print(folder, len(ids), len(out), flush=True)
    return {k: next(iter(v)) for k, v in out.items() if len(v) == 1}


def meshes(g):
    old = read(prev.WORK / "plan.json")
    if g not in ("fit", "validation", "covers"):
        raise ValueError("Not a cover experiment")
    return {j[1]: (Path(old["tiles"][j[1]]).parent if not j[3] else ROOT / j[3]) for j in jobs(g)}


def prepare(g):
    if g == "covers" and not (CACHE / "typed-draws.json").exists():
        raise ValueError("Freeze the photo-only predictions before reading types")
    groups = {}
    for t, folder in meshes(g).items():
        groups.setdefault(folder, []).append(t)
    with ProcessPoolExecutor(3) as pool:
        labels = {k: v for d in pool.map(extract, groups.items()) for k, v in d.items()}
    print(g, len(labels), Counter(labels.values()), flush=True)
    write(CACHE / (g + "-roles.json"), dict(labels=labels, script=digest(Path(__file__))))


if __name__ == "__main__":
    for group in sys.argv[1:]:
        prepare(group)
