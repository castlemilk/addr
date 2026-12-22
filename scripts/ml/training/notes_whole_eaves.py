"""Photo-only adjudication notes. Created after all predictions, never used for fitting or scoring."""

from shapely import Polygon

from .collect_eave_shadow_join import digest, read, save
from .judge_whole_eaves import DETAIL
from .reserve_whole_eaves import OUT, WORK

# Native Vicmap pixels in the unmodified wide captures.
LOWER = [
    [127, 268],
    [226, 208],
    [218, 190],
    [208, 195],
    [201, 183],
    [248, 152],
    [271, 164],
    [324, 139],
    [387, 244],
    [393, 257],
    [339, 290],
    [333, 280],
    [255, 325],
    [236, 295],
    [165, 326],
]
NOTES = {
    207: (
        "medium",
        [
            [149, 226],
            [159, 129],
            [179, 131],
            [182, 106],
            [244, 114],
            [230, 242],
            [199, 238],
            [196, 264],
            [166, 260],
            [168, 233],
        ],
        "Two levels of red roofing continue above the old crop. A narrow break separates the next roof below. The left junction is under leaves.",
    ),
    211: (
        "medium",
        [
            [86, 195],
            [140, 111],
            [244, 180],
            [237, 191],
            [249, 199],
            [247, 212],
            [311, 229],
            [306, 267],
            [295, 278],
            [297, 297],
            [226, 285],
        ],
        "The large grey hip continues left. Keep the upper roof across the driveway separate. Trees obscure the right corner.",
    ),
    212: (
        "medium",
        LOWER,
        "The same long tan wing appears in 213. The tree interrupts its west end. I followed the parallel eaves through the leaves. A narrow pale link touches the higher roof, whose main surface is separate here.",
    ),
    213: (
        "medium",
        [[a - 12, b + 11] for a, b in LOWER],
        "This is the other crop of 212. Only the coordinate origin changes. The blind reader included the higher roof as well. Check the link and concealed west corner before reuse.",
    ),
    218: (
        "medium",
        [
            [147, 244],
            [171, 204],
            [157, 195],
            [190, 146],
            [196, 142],
            [164, 125],
            [189, 86],
            [207, 96],
            [220, 77],
            [300, 118],
            [293, 132],
            [305, 137],
            [291, 162],
            [298, 172],
            [243, 255],
            [226, 244],
            [202, 284],
        ],
        "I missed the small hip at the upper left on my first read. Its ridge meets the upper wing. Trees obscure the upper right corner. Keep the grey roof across the driveway separate.",
    ),
    219: (
        "high",
        [
            [333, 517],
            [336, 494],
            [352, 496],
            [357, 467],
            [331, 458],
            [341, 433],
            [353, 437],
            [371, 383],
            [365, 378],
            [380, 354],
            [386, 355],
            [385, 319],
            [532, 380],
            [516, 417],
            [610, 454],
            [758, 476],
            [757, 497],
            [749, 496],
            [740, 545],
            [724, 544],
            [716, 575],
        ],
        "The connected white roof wraps around the play area. Its left side and top run past the old view. Keep the pale parking surface and dark shade sails outside. Check the parapet corners.",
    ),
    220: (
        "high",
        [[145, 220], [185, 149], [322, 230], [281, 297]],
        "The red roof continues to a straight end by the lawn. The smaller red structure at the upper left is separated by a dark gap. The projected corner helps, but the lower verge still falls short.",
    ),
    221: (
        "medium",
        [[105, 181], [133, 134], [201, 177], [162, 245], [104, 212], [117, 188]],
        "The pale roof has a small left return. Its lower eave continues past the crop. The dark strip on the right separates it from the grey roof in 312.",
    ),
    222: (
        "medium",
        [
            [117, 145],
            [203, 186],
            [203, 199],
            [272, 234],
            [320, 155],
            [365, 184],
            [282, 315],
            [209, 268],
            [199, 280],
            [150, 255],
            [166, 230],
            [95, 192],
        ],
        "The left end touches another brown roof. Follow the change in direction at their seam. Keep the white gazebo, intervening grass and courtyard out.",
    ),
    223: (
        "high",
        [[138, 303], [218, 149], [309, 209], [247, 310], [218, 294], [194, 329]],
        "The missing corner is where the two long sides meet. The garden to the right and the recess at the driveway stay outside. A small lower awning needs a separate check.",
    ),
    312: (
        "medium",
        [[148, 201], [176, 159], [184, 159], [277, 213], [242, 270], [177, 230], [184, 219]],
        "The small return is real. The upper left and drive edges appear shifted together relative to the saved marks. The cream roof in 221 is separate. Do not shift the entire scene from this example.",
    ),
}


def main():
    inputs = {r["code"]: r for r in read(WORK / "frozen.json")["local"]}
    nums = {
        r["number"]: r["code"] for group in ["edited", "accepted"] for r in read(DETAIL)[group]
    }
    notes = []
    for n, (confidence, ring, note) in NOTES.items():
        r = inputs[nums[n]]
        if not Polygon(ring).is_valid:
            raise ValueError(n)
        notes.append(
            dict(
                number=n,
                code=r["code"],
                photo=r["photo"]["sha256"],
                pixelFrame="native wide aerial",
                trace=ring,
                confidence=confidence,
                evidence=note,
                group=212 if n == 213 else n,
            )
        )
    save(
        OUT / "review-v2.json",
        dict(
            version=2,
            parent=digest(OUT / "review.json"),
            reviewer="agent after comparison",
            authority="review only",
            trainingEligible=False,
            lock=digest(OUT / "stress-lock.json"),
            rows=notes,
        ),
    )


if __name__ == "__main__":
    main()
