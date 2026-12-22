"""Reserve local, archived and independent photos. No city targets are inspected here."""

import csv
from pathlib import Path

from . import eave_choice_samples as cities
from . import gate_stepped_eaves as gate
from .train_stepped_eaves import OUT as PARENT
from .train_stepped_eaves import bank, digest, manifest, read, save

OUT = PARENT.parent / "eave-ownership"
WORK = Path(".run/roof-model-loop/eave-ownership")
PRIOR = PARENT.parent / "eave-routing"
LOCAL = cities.OUT
VIC = LOCAL.parent / "vicmap-local-lines"
SPLIT = OUT / "roster.json"
STREET = Path(".run/mooroolbark-vicmap-local/chips")


def street():
    known = read(LOCAL / "local-inputs.json")
    tiles = {tuple(v[:2]) for r in known for v in r["tiles"]}
    scenes = {r["scene"] for r in known}
    frames = {r["sourceFrame"] for r in known}
    with open(VIC / "addresses.csv") as f:
        address = {"pfi-" + r["pfi"]: r["address"] for r in csv.DictReader(f)}
    import json

    found = []
    for r in map(json.loads, (VIC / "corpus.jsonl").read_text().splitlines()):
        if r["scope"] != "unlabelled-address" or " KATHY COURT " not in address.get(r["id"], ""):
            continue
        if (
            r["frame"] in frames
            or r["scene"] in scenes
            or tiles.intersection(tuple(v[:2]) for v in r["tiles"])
        ):
            raise ValueError("Overlapping local control")
        if digest(STREET / (r["id"] + ".png")) != r["chipSha256"]:
            raise ValueError("Changed local image")
        found.append({**r, "address": address[r["id"]]})
    return found


def foreign():
    details = read(LOCAL / "cities.json")
    if digest(LOCAL / "cities.json") != cities.CITY_SEAL:
        raise ValueError("City seal")
    for name in ("inputs", "labels"):
        if digest(LOCAL / ("cities-" + name + ".jsonl.gz")) != details[name]:
            raise ValueError("Missing archive")
    return list(cities.stream(LOCAL / "cities-inputs.jsonl.gz"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    if not gate.verify():
        raise ValueError("Expected held parent")
    prior = read(PARENT / "splits.json")
    for k in ("train", "calibration"):
        if manifest(bank.roster(k)) != prior[k]:
            raise ValueError("Training population changed")
    prior["repeat"] = read(PARENT / "replication.json")["manifest"]
    held = foreign()
    photo = [[r["id"], r["tile"], r["image"]["sha256"]] for r in held]
    for j in (0, 1, 2):
        taken = {v[j] for group in prior.values() for v in group}
        if taken & {v[j] for v in photo}:
            raise ValueError("Shared building, capture or sheet")
        if j != 1 and len({v[j] for v in photo}) != len(photo):
            raise ValueError("Duplicate")
    control = street()
    if {r["chipSha256"] for r in control} & {v[2] for group in prior.values() for v in group}:
        raise ValueError("Repeated photo")
    result = dict(
        parent=gate.PIN,
        prior=digest(PARENT / "splits.json"),
        labels=digest(LOCAL / "local-labels.json"),
        packet=digest(OUT / "packet.json"),
        cases=photo,
        street=control,
        implementation=digest(Path(__file__)),
    )
    save(SPLIT, result)
    print(
        "Reserved",
        len(photo),
        "on",
        len({a[1] for a in photo}),
        "sheets and",
        len(control),
        "street photos",
    )


if __name__ == "__main__":
    main()
