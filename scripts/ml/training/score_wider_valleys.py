"""Judge sealed drawings against survey meshes and separately registered local human edits."""

import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import mooroolbark_vicmap_corpus as local
from .flat_square_layouts import surveyed
from .validate_valley_geographies import CITIES, MODES, OUT, WORK, digest, fingerprints, read, write
from .valley_span_metrics import measure

DISPLAY = {"LaChauxDeFonds": "La Chaux-de-Fonds"}
KINDS = ("ridge", "hip", "valley")


def sealed(group):
    folder = WORK / group
    seal = read(folder / "seal.json")
    roster = read(folder / "roster.json")
    if seal["models"] != fingerprints() or seal["roster"] != digest(folder / "roster.json"):
        raise ValueError(f"Inputs or models have changed since the {group} freeze")
    if {r["id"] for r in roster if not r.get("skip")} != set(seal["drawings"]):
        raise ValueError(f"Incomplete {group} freeze")
    for row in roster:
        drawing = None
        if not row.get("skip"):
            path = folder / (row["id"] + ".json")
            if seal["drawings"][row["id"]] != digest(path):
                raise ValueError(f"Drawing has changed on {row['id']}")
            drawing = read(path)
            if drawing["id"] != row["id"] or drawing["photo"] != row["image"]["sha256"]:
                raise ValueError("Photograph differs from frozen prediction")
        yield row, drawing


def local_answers():
    signed = {r["id"]: r for r in local.records(local.SURVEY / "human-evaluation.jsonl")}
    out = {}
    for r in local.records(local.REPORT / "corpus.jsonl"):
        if r["scope"] != "signed-fold-test":
            continue
        edit = signed[r["id"]]
        frame = local.frame(r["scene"], edit["sourceModelSignature"], edit["image"]["sha256"])
        if edit["reviewSha256"] != r["reviewSha"]:
            raise ValueError("Human edit revision differs from the signed local archive")
        refs = {kind: [] for kind in KINDS}
        original = {kind: [] for kind in KINDS}
        for line in edit["internalLines"]:
            points = (local.world(line["points"], frame) - r["bounds"][:2]) * r["g"]
            refs[line["kind"]].append(points.tolist())
            original[line["kind"]].append(
                (np.asarray(line["points"]) * edit["metresPerPixel"]).tolist()
            )
        out[r["id"]] = refs, edit["foldsComplete"]
        out["edit-" + r["id"]] = original, edit["foldsComplete"]
    return out


def score(refs, lines, complete):
    val = refs["valley"]
    s = measure(val, lines)
    paired = {j for _, j in line_match_pairs(val, lines)}
    extra = [q for j, q in enumerate(lines) if j not in paired]
    other = refs["ridge"] + refs["hip"]
    false = len(extra) if complete else len(line_match_pairs(other, extra))
    return dict(
        marks=len(val),
        matches=len(paired),
        misses=len(val) - len(paired),
        drawn=len(lines),
        false=false,
        unverified=len(extra) - false,
        markedM=s["markedM"],
        coveredM=s["coveredM"],
        full=len(s["whole"]),
        matchIndices=s["matches"],
    )


def metric_lines(lines, g):
    return [(np.asarray(q["points"]) * g).tolist() for q in lines]


def format_case(row, draw, signed, names):
    uid, group, region = row["id"], row["group"], row["region"]
    image = row["image"]
    with Image.open(image["path"]) as im:
        w, h = im.size
    case = dict(
        id=uid,
        group=group,
        region=DISPLAY.get(region, region),
        tile=row["tile"],
        g=row["metresPerPixel"],
        name=names.get(uid.removeprefix("edit-"))
        or row.get("address")
        or f"{DISPLAY.get(region, region)} · {uid[3:11]}",
        disposition=row.get("disposition"),
        item=row.get("fieldwork"),
        sha=image["sha256"],
        width=w,
        height=h,
        eave=row["eave"],
        status=row.get("skip") or "drawn",
    )
    if not draw:
        return case
    errors = {a: draw[a]["error"] for a in MODES if "error" in draw[a]}
    if errors:
        raise RuntimeError(f"Unscored run failure on {uid}: {errors}")
    for arm in MODES:
        case[arm] = {k: v for k, v in draw[arm].items() if k != "eave"}
    decisions = draw.get("decisions", {})
    case.update(
        changes=decisions.get("changes", []),
        suggestions=decisions.get("review", []),
        candidates=decisions.get("candidates", 0),
        pairedCheckRan=bool(decisions),
    )
    if group == "unlabelled-address":
        return case
    if group in ("signed-fold-test", "signed-original"):
        refs, complete = signed[uid]
        case["truthScope"] = "complete human edit" if complete else "partial human edit"
    else:
        refs, _, _, family = surveyed(dict(id=uid, g=case["g"]), WORK / region)
        case["surveyFamily"] = family
        case["truthScope"] = "survey mesh"
        complete = True
    case["reference"] = (np.asarray(refs["valley"]).reshape(-1, 2, 2) / case["g"]).tolist()
    after = []
    for arm in MODES:
        lines = [q for q in draw[arm]["lines"] if q["kind"] == "valley"]
        after = metric_lines(lines, case["g"])
        case[arm]["score"] = score(refs, after, complete)
    suggested = metric_lines(case["suggestions"], case["g"])
    case["additionalReviewMatches"] = (
        len(line_match_pairs(refs["valley"], after + suggested)) - case["after"]["score"]["matches"]
    )
    return case


def summary(cases):
    previous, trial, general = Counter(), Counter(), Counter()
    for c in cases:
        general["roofs"] += 1
        if c["status"] != "drawn":
            general["deferred"] += 1
            continue
        general["processed"] += 1
        a, b = c["before"], c["after"]
        for sums, p in ((previous, a), (trial, b)):
            s = p.get("score", {})
            sums.update({k: v for k, v in s.items() if k != "matchIndices"})
            sums["valleys"] += sum(q["kind"] == "valley" for q in p["lines"])
            sums["roofsWithValleys"] += any(q["kind"] == "valley" for q in p["lines"])
            sums["roofsWithAnyFold"] += any(q["kind"] in KINDS for q in p["lines"])
        general["changedRoofs"] += a["lines"] != b["lines"]
        general["withdrawn"] += sum(x.get("action") == "withdraw" for x in c["changes"])
        general["suggestions"] += len(c["suggestions"])
        general["reviewRoofs"] += bool(c["suggestions"])
        general["pairedCheckRan"] += c["pairedCheckRan"]
        if a["structureHash"] != b["structureHash"] or [
            q for q in a["lines"] if q["kind"] != "valley"
        ] != [q for q in b["lines"] if q["kind"] != "valley"]:
            raise ValueError(f"Protected geometry changed on {c['id']}")
        if "score" not in b:
            continue
        old, new = a["score"], b["score"]
        general["additionalReviewMatches"] += c["additionalReviewMatches"]
        general["priorMatchedLost"] += len(set(old["matchIndices"]) - set(new["matchIndices"]))
        general["lengthLostRoofs"] += old["coveredM"] - new["coveredM"] > 0.001
        general["missesNoValleySeed"] += new["misses"] if old["drawn"] == 0 else 0
        general["coveredLengthLostM"] += max(0, old["coveredM"] - new["coveredM"])
        general["valleyBearingRoofs"] += bool(new["marks"])
    return dict(
        before={k: round(v, 4) for k, v in previous.items()},
        after={k: round(v, 4) for k, v in trial.items()},
        **{k: round(v, 4) for k, v in general.items()},
    )


def write_register(cases, *, destination=OUT, mode=None):
    fields = [
        "id",
        "name",
        "region",
        "group",
        "tile",
        "status",
        "disposition",
        "truthScope",
        "surveyFamily",
        "beforeValleys",
        "afterValleys",
        "beforeMisses",
        "afterMisses",
        "beforeFalse",
        "afterFalse",
        "beforeCoveredM",
        "afterCoveredM",
        "markedM",
        "changes",
        "suggestions",
        "review",
        "fieldwork",
    ]
    if mode in ("firstvalley", "selectedvalleys", "valleyforks", "valleyoutlets", "valleychoices", "valleylayouts", "valleyrelease", "pitchmeetings", "valleystops", "planeintersections", "shadowplanes", "branchplanes", "jointpitches", "sidepitches", "layeredpitches", "shadoweaves"):
        fields.extend(
            [
                "beforeUnverified",
                "afterUnverified",
                "withSuggestionMisses",
                "withSuggestionFalse",
                "withSuggestionCoveredM",
                "withSuggestionUnverified",
            ]
        )
    with (destination / "roof-register.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for c in cases:
            data = {k: c.get(k, "") for k in fields[:9]}
            for arm in MODES:
                if arm not in c:
                    continue
                p = c[arm]
                s = p.get("score", {})
                data[arm + "Valleys"] = sum(q["kind"] == "valley" for q in p["lines"])
                for src, col in (
                    ("misses", "Misses"),
                    ("false", "False"),
                    ("coveredM", "CoveredM"),
                ):
                    if src in s:
                        data[arm + col] = round(s[src], 4)
                if "markedM" in s:
                    data["markedM"] = round(s["markedM"], 4)
            data.update(
                changes=len(c.get("changes", [])),
                suggestions=len(c.get("suggestions", [])),
                review="http://127.0.0.1:3008/scenes/photo-review/wider-roof-validation"
                + ("?model=" + mode if mode else "")
                + "#"
                + c["id"],
                fieldwork="https://fieldwork-annotations.ben-ebsworth.workers.dev/?project=mooroolbark-review&item="
                + c["item"]
                if c.get("item")
                else "",
            )
            if mode in ("firstvalley", "selectedvalleys", "valleyforks", "valleyoutlets", "valleychoices", "valleylayouts", "valleyrelease", "pitchmeetings", "valleystops", "planeintersections", "shadowplanes", "branchplanes", "jointpitches", "sidepitches", "layeredpitches", "shadoweaves"):
                for arm in MODES:
                    data[arm + "Unverified"] = c[arm]["score"]["unverified"]
                nominated = c["withNomination"]["score"]
                data.update(
                    withSuggestionMisses=nominated["misses"],
                    withSuggestionFalse=nominated["false"],
                    withSuggestionCoveredM=round(nominated["coveredM"], 4),
                    withSuggestionUnverified=nominated["unverified"],
                )
            w.writerow(data)


def run():
    # Verify both acquisition and prediction seals before opening any roof answers.
    groups = {key: list(sealed(key)) for key in ("local", "survey", "originals")}
    with gzip.open(OUT / "before-geometry-repair.json.gz", "rt") as f:
        first = json.load(f)
    regression = {}
    for group in first:
        records = groups[group]
        prior = first[group]
        if set(prior) != {r["id"] for r, drawing in records if drawing is not None}:
            raise ValueError("The precision repair must be replayed on the same roofs")
        failed_before = []
        stable = 0
        for r, drawing in records:
            if drawing is None:
                continue
            uid = r["id"]
            original = prior[uid]
            if any(value.startswith("TopologyException") for value in original.values()):
                failed_before.append(uid)
                continue
            for arm in MODES:
                raw = json.dumps(drawing[arm]["lines"], sort_keys=True).encode()
                if hashlib.sha256(raw).hexdigest() != original[arm]:
                    raise ValueError(f"Previously successful lines changed on {uid} in {arm}")
            stable += 1
        regression[group] = dict(bothDrawingsIdentical=stable, failedBefore=failed_before)
    human = local_answers()
    names = {
        r["id"]: r["name"]
        for r in read(OUT.parent / "paired-valley-junctions/human-matching.json")["referenceSets"]
        if r["source"] == "Signed human edit"
    }
    names["a1622e674e939083"] = "21A Sweetland Road"
    cases = []
    index = {}
    for rows in groups.values():
        for r, d in rows:
            if r["id"] in index:
                raise ValueError("Duplicate review key")
            index[r["id"]] = dict(region=r["region"], sha=r["image"]["sha256"])
            cases.append(format_case(r, d, human, names))
    slices = defaultdict(list)
    for c in cases:
        slices[c["group"]].append(c)
        if c["group"] == "survey":
            slices[c["region"]].append(c)
            slices["survey " + c["surveyFamily"]].append(c)
            slices[
                "survey with valleys" if c["after"]["score"]["marks"] else "survey without valleys"
            ].append(c)
    nums = {k: summary(v) for k, v in slices.items()}
    payload = b"".join(
        (json.dumps(c, separators=(",", ":"), allow_nan=False) + "\n").encode() for c in cases
    )
    (OUT / "cases.jsonl.gz").write_bytes(gzip.compress(payload, mtime=0))
    write(OUT / "photo-index.json", index)
    write_register(cases)
    report = dict(
        groups=nums,
        geometryReplay=regression,
        checkpoints=fingerprints(),
        selections={c: read(WORK / c / "selection.json") for c in CITIES},
        seals={k: digest(WORK / k / "seal.json") for k in groups},
        casesSha256=digest(OUT / "cases.jsonl.gz"),
        localDispositions=Counter(
            c["disposition"] for c in cases if c["group"] == "unlabelled-address"
        ),
    )
    write(OUT / "comparison.json", report)
    for k in ("survey", "signed-fold-test", "unlabelled-address"):
        print(k, json.dumps(nums[k]), flush=True)


if __name__ == "__main__":
    run()
