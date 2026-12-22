"""Generate an offline review file. Each view displays the same unchanged source PNG."""

import hashlib
import json
import os
from pathlib import Path

import cv2
from shapely import Polygon
from shapely.affinity import translate

D = Path("docs/roof-model-loops/eave-routing")
S = Path(".run/roof-model-loop/eave-routing")
LOCAL = Path("docs/mooroolbark-residential")
PART = LOCAL / "roof-redraw/returns/support/levels/wings/footprints"


def read(file):
    return json.loads(file.read_bytes())


def data(name):
    return read(D / (name + ".json"))


def panels():
    out = []

    def add(
        name,
        source,
        sha,
        title,
        stage,
        left,
        right,
        before,
        after,
        note,
        ref=None,
        seam=None,
        crop=None,
        window=None,
    ):
        rgb = cv2.imread(str(source))[:, :, ::-1]
        if sha not in (
            hashlib.sha256(rgb.tobytes()).hexdigest(),
            hashlib.sha256(source.read_bytes()).hexdigest(),
        ):
            raise ValueError("Unexpected image " + name)
        h, w = rgb.shape[:2]
        out.append(
            dict(
                name=name,
                src=os.path.relpath(source, D),
                width=w,
                height=h,
                title=title,
                stage=stage,
                left=left,
                right=right,
                before=before,
                after=after,
                note=note,
                ref=ref,
                seam=seam,
                crop=crop or [0, 0, w, h],
                window=window,
            )
        )

    views = data("contact")["results"]

    def paired(group, code, title, note):
        a = next(i for i in data("scope")[group] if i["code"] == code)
        view = views[group][code]
        replay = group == "replay"
        base = S if replay else S / "confirmation"
        marks = data("independent" if replay else "confirmation/independent")
        trace = next(c["points"] for c in marks if c["code"] == code)
        scores = data("contact-score")["results"][group]["scored"]
        m = next((c["values"] for c in scores if c["code"] == code), None)

        def label(key):
            return f" · {100 * m[key]['iou']:.2f}%" if m else ""

        name = code if replay else "C" + code[1:]
        alt = view["envelope"] or a["action"]["envelope"]
        add(
            name,
            base / "blind" / (code + ".png"),
            a["sha"],
            title,
            "Replay" if replay else "Blind check",
            "Mapped part" + label("input"),
            ("Visible roof" + label("view") if view["envelope"] else "Withheld pair")
            if alt
            else "Independent trace",
            a["p"],
            alt or trace,
            note,
            trace,
            view.get("seam", a["action"].get("seam")),
        )

    paired(
        "replay",
        "R31",
        "A roof split at the tile margin",
        "The survey retained both parts. The training tile omitted the upper left half. The dashed line preserves the mapped division. Maximum disagreement fell from 13.16 m to 0.33 m on replay.",
    )
    paired(
        "confirmation",
        "R08",
        "The full run still ends short",
        "The second record explains most of the missing roof. The largest gap is still 1.06 m, beyond the 35 cm tolerance. Check the bright end and the shadow at the opposite end.",
    )
    predictions = data("predictions")
    ext = data("extent")["audit"]
    labels = {m["id"]: m for m in read(LOCAL / "eave-choice/local-labels.json")}
    frames = read(PART / "predictions.json")["rows"]

    def coords(ring, dx, dy):
        return list(translate(Polygon(ring), dx, dy).exterior.coords)

    withheld = {m["code"]: m["pair"]["state"] for m in data("review")["answers"]}
    local = {m["code"]: m["values"]["route"] for m in data("report")["grouped"]["local_accepted"]}
    additional = sorted(m["number"] for m in ext if m["code"] in withheld and m["number"] != 123)
    for num in [232, 308, 123, 227, 238, *additional]:
        row = next(x for x in ext if x["number"] == num)
        key = row["code"]
        a = next(c for c in predictions["local"] if c["code"] == key)
        ref = coords(labels[key]["ring"], *a["origin"])
        frame = frames[key]["frame"]
        if num == 232:
            w = data("extent-inputs")["windows"][key]
            pad = w["pad"]
            strip = data("strips")["observations"][key]["flags"][0]["strip"]
            before = coords(a["before"], pad, pad)
            mark = coords(ref, pad, pad)
            add(
                "M232",
                S / "extent/chips" / (key + ".png"),
                w["chipSha256"],
                "Where the cream roof continues",
                "Mooroolbark · review",
                "Earlier end",
                "17.70 m of similar material",
                before,
                strip,
                "The white dashes mark the old image limit. The colour run covers 58.91 m² of the missing section but extends 39.98 m² beyond the human edit. The yellow line shows the edit. No extension applied.",
                mark,
                crop=[320, 260, 685, 465],
                window=pad + frame["size"][0] - 0.5,
            )
            continue
        title, note = {
            308: (
                "22 Cambridge Road",
                "The human edit includes the rear return beside the trees. The four-sided check skipped this stepped outline. The missing area is 30.55 m².",
            ),
            123: (
                "A shift that could mislead",
                "The white cover appears offset. The surrounding scene and close view give different offsets. The accepted outline stays in its original coordinates.",
            ),
            227: (
                "Protected roof levels",
                "The existing footprint and its levels stayed separate. The comparison with the human edit is unchanged at 82.64%.",
            ),
            238: (
                "Protected lower cover",
                "The accepted review path kept the earlier footprint intact. Overlap with the human edit stayed at 91.16%.",
            ),
        }.get(num, (row["title"], ""))
        if not note:
            note = (
                "The photo checks disagree."
                if withheld[key].startswith("conflicting")
                else "The photos give too little evidence for a shift."
            )
            note += f" Moving the outline would drop overlap with the accepted footprint from 100% to {100 * local[key]['iou']:.2f}%. The saved coordinates are unchanged."
        add(
            "M" + str(num),
            PART / frame["src"],
            frame["chipSha256"],
            title,
            "Mooroolbark · archived",
            "Archived footprint",
            "Withheld move" if key in withheld else "Human edit",
            a["before"],
            a["action"]["proposal"] or ref,
            note,
            ref,
        )
    paired(
        "replay",
        "R04",
        "A single flat surface across two records",
        "The silver perimeter closes on all four sides. The two map records are still distinct. The largest gap is now 0.19 m.",
    )
    paired(
        "replay",
        "R05",
        "A few centimetres outside tolerance",
        "The join cuts across the pitch. Overlap is high but the farthest boundary still differs by 0.38 m. No lower cover has been added.",
    )
    paired(
        "replay",
        "R11",
        "Two parts of a longer row",
        "The right-hand eaves continue out of frame. A third record blocks the two-part view shown here. The blind reader withheld a perimeter.",
    )
    paired(
        "replay",
        "R24",
        "A stepped return in deep shade",
        "The blind read found a possible projection between the terraces. This proposed pair remains unscored and needs inspection.",
    )
    paired(
        "confirmation",
        "R11",
        "Multiple dormers and a small return",
        "The perimeter may step beside the dormers. This comparison is unresolved. It earns no accuracy credit.",
    )
    paired(
        "confirmation",
        "R12",
        "A clear roof with weak edge scores",
        "A touching pair was available. The registered perimeter did not meet the colour test. The right panel shows only the independent estimate.",
    )
    paired(
        "confirmation",
        "R16",
        "A near pair with inconsistent ends",
        "The two sections failed the geometry check. The independent estimate follows the outside edges. Check both returns before grouping.",
    )
    for key, title, note in [
        (
            "B11",
            "A whole-roof registration error",
            "Checking the previous registration and searching farther improved the largest gap from 4.24 m to 0.15 m without changing the roof shape.",
        ),
        (
            "B04",
            "A closer fit that still fails",
            "The worst edge moved from 1.21 m to 0.47 m. It still misses the tolerance.",
        ),
        (
            "B27",
            "A worse score after withholding a move",
            "The shared boundary check held the drawing. The largest gap went from 0.41 m to 0.47 m.",
        ),
        (
            "R18",
            "A wrong move despite higher overlap",
            "A simulated 4 m displacement triggered a short move. Overlap rose but 3.93 m of error remained. This counts as a false addition.",
        ),
    ]:
        stress = key == "R18"
        row = next(
            c
            for c in (data("stress") if stress else predictions["archive"])
            if c["code"] == (key + "-diagonal-2" if stress else key)
        )
        src = S if stress else S.parent / "eave-alternatives"
        lab = next(
            c
            for c in read((D if stress else D.parent / "eave-alternatives") / "independent.json")
            if c["code"] == key
        )
        add(
            key,
            src / "blind" / (key + ".png"),
            lab["sha"],
            title,
            "Controlled shift" if stress else "Alignment replay",
            "Earlier trial",
            "Review trial",
            row["actions"]["chosen"]["proposal"] or row["p"],
            row["actions"]["route"]["proposal"] or row["p"],
            note,
            lab["points"],
        )
    return out


if __name__ == "__main__":
    template = Path(__file__).with_suffix(".html").read_text()
    (D / "index.html").write_text(
        template.replace("/*DATA*/", json.dumps(panels(), allow_nan=False).replace("</", "<\\/"))
    )
