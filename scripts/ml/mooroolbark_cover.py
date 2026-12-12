"""Corroborated roof-covered area on a parcel when a whole roof cannot be attributed to it."""

import json
import math
from collections import defaultdict

from shapely import STRtree
from shapely.geometry import shape
from shapely.ops import unary_union

from . import property_register as reg


def shared_cover(lot, mapped, photographed, metres_squared):
    """Compare the mapped and single-image roof masks on the same ground surface."""
    footprint = unary_union(mapped).intersection(lot)
    observed = unary_union(photographed).intersection(lot)
    common = reg.valid_polygon(footprint.intersection(observed))
    if common is None:
        return None
    area = common.area * metres_squared
    share = common.area / lot.area
    agreement = common.area / footprint.union(observed).area
    if share < 0.25 or agreement < 0.65 or area < 8 or (area < 25 and share < 0.8):
        return None
    return common, area, share, agreement


def index_cover(db, props, mapped, ids, frames):
    mtree = STRtree(mapped)
    proposals = [
        (key, sid, score, shape(json.loads(g)))
        for key, sid, score, g in db.execute(
            "SELECT id,scene,score,geometry FROM aerial WHERE complete AND score>=.4 ORDER BY id"
        )
    ]
    atree = STRtree([r[-1] for r in proposals])
    for surface, zone in db.execute(
        "SELECT s.surface,z.context FROM site s JOIN site_zone z ON z.surface=s.surface WHERE NOT mapped AND NOT photographed ORDER BY s.surface"
    ).fetchall():
        lot = props.shapes[surface]
        indexes = [
            int(i)
            for i in mtree.query(lot, predicate="intersects")
            if lot.intersection(mapped[int(i)]).area > 0
        ]
        if not indexes:
            continue
        by_scene = defaultdict(list)
        for j in atree.query(lot, predicate="intersects"):
            key, sid, score, g = proposals[int(j)]
            review_only = score < 0.65
            if review_only and zone != "commercial":
                continue
            if frames[sid][0].covers(lot) and lot.intersection(g).area > 0:
                by_scene[(review_only, sid)].append((key, score, g))
        metres_squared = 111_320**2 * math.cos(math.radians(lot.centroid.y))
        for (review_only, sid), items in sorted(
            by_scene.items(), key=lambda kv: (kv[0][0], frames[kv[0][1]][1], kv[0][1])
        ):
            evidence = shared_cover(
                lot, [mapped[i] for i in indexes], [g for _, _, g in items], metres_squared
            )
            if evidence:
                common, area, share, agreement = evidence
                if review_only and (share < 0.5 or agreement < 0.8):
                    continue
                db.execute(
                    "INSERT INTO roof_cover VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (
                        surface,
                        sid,
                        reg.pack([ids[i] for i in sorted(indexes)]),
                        reg.pack([key for key, _, _ in items]),
                        reg.pack(common.__geo_interface__),
                        area,
                        share,
                        agreement,
                        int(review_only),
                        min(score for _, score, _ in items),
                    ),
                )
                break
