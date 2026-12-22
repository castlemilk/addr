"""Score the fixed second check. New city answers are read only in this stage."""

from . import confirm_eave_height as trial
from .reserve_eave_height import OUT, WORK, digest, prior, read, save

REPORT = OUT / "comparison.json"
DETAIL = WORK / "confirmed-scores.json"


def targets(name):
    if name != "cities":
        yield from trial.assess.targets(name)
        return
    base = trial.history
    for x, y in zip(
        trial.sources(), base.cities.stream(base.LOCAL / "cities-labels.jsonl.gz"), strict=True
    ):
        if (
            y["usage"] != "evaluation-only"
            or x["id"] != y["id"]
            or y["photo"] != x["image"]["sha256"]
        ):
            raise ValueError("Unmatched city answers")
        yield dict(input=x, reference=y)


def evaluate():
    if read(trial.LOCK) != trial.signature():
        raise ValueError("Stale confirmation")
    forecasts = read(trial.PRED)
    sources = forecasts["levels"]
    sources["citiesFirst"] = forecasts["initial"]
    strips = forecasts["strips"]
    strips["citiesFirst"] = forecasts["initialStrips"]
    scored = {}
    examples = {}
    counts = {}
    for name, items in sources.items():
        truth = list(targets("cities" if name == "citiesFirst" else name))
        rows = []
        lookup = {}
        for r, case in zip(items, truth, strict=True):
            if case["reference"]["policy"] in ("intact", "separate"):
                rows.append(trial.assess.one(r, case))
                lookup[r["code"]] = case
        scored[name] = rows
        counts[name] = dict(total=len(items), eligible=len(rows))
        samples = []
        for a in strips.get(name, []):
            if a["code"] not in lookup:
                continue
            ref = lookup[a["code"]]
            if ref["reference"]["photo"] != a["sha"]:
                raise ValueError("Misregistered")
            _, y = prior.score.fit.truth(ref)
            samples.append(dict(**trial.score.measure(a, y), kind=a["kind"]))
        examples[name] = samples
    tests = {}
    for key, groups in dict(
        replay=prior.SETS + prior.REPLAY,
        other=tuple(trial.GROUPS),
        cities=("cities",),
        citiesFirst=("citiesFirst",),
    ).items():
        rows = [r for group in groups for r in scored[group]]
        tests[key] = {
            policy: trial.assess.stats([r for r in rows if r["policy"] == policy])
            for policy in ("intact", "separate")
        }
        dark = [r for r in rows if r["dark"]]
        if dark:
            tests[key]["dark"] = trial.assess.stats(dark)
        for mode in ["clean", "short"]:
            s = [r for group in groups for r in examples[group] if r["kind"] == mode]
            if s:
                tests[key][mode] = prior.score.groups(s)
    local = []
    for row, (_, y, ref) in zip(read(trial.LOCAL), prior.score.local_targets(), strict=True):
        if row["code"] != ref["code"]:
            raise ValueError("Reference mismatch")
        local.append(dict(**trial.score.measure(row, y), group=ref["group"]))
    if local != read(trial.score.REPORT)["local"]:
        raise ValueError("Local comparison changed")
    return dict(
        predictions=digest(trial.LOCK),
        local=digest(trial.score.REPORT),
        counts=counts,
        results=tests,
    ), dict(levels=scored, strips=examples)


def main():
    report, details = evaluate()
    save(DETAIL, details)
    save(REPORT, dict(**report, details=digest(DETAIL)))
    print(report["counts"])


if __name__ == "__main__":
    main()
