"""Link one observed roof to its separately bounded Mooroolbark premises."""

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass

from shapely import STRtree
from shapely.geometry import shape
from shapely.ops import unary_union

from .mooroolbark_support import overlap
from .property_register import pack, valid_polygon


@dataclass(frozen=True)
class Premise:
    pfi: int
    surface: int
    lot: object
    eligible: bool


def group_id(mapped, aerial):
    return hashlib.sha256(f"{mapped}/{aerial}".encode()).hexdigest()[:24]


def members(mapped, aerial, premises, frame, metres_squared, enclosing_context):
    """Use the actual area both outlines cover. An adjoining edge or an overlapping title cannot assign a shop."""
    if mapped.geom_type != "Polygon" or aerial.geom_type != "Polygon":
        return []
    common = mapped.intersection(aerial)
    if common.is_empty or common.area == 0:
        return []
    pieces = []
    for site in premises:
        part = valid_polygon(common.intersection(site.lot))
        if part is not None:
            pieces.append((site, part))
    accepted = []
    for site, part in pieces:
        area = part.area
        if not site.eligible or not frame.covers(site.lot) or area * metres_squared < 10:
            continue
        if area / site.lot.area < 0.25 or (
            area / common.area < 0.06 and area / site.lot.area < 0.6
        ):
            continue
        # Include ineligible properties in this check so overlapped or stacked premises cannot yield a false member.
        if any(
            other.pfi != site.pfi
            and part.intersection(g).area > 0.02 * min(area, g.area)
            and not enclosing_context(site.surface, other.surface)
            for other, g in pieces
        ):
            continue
        union = site.lot.intersection(mapped.union(aerial))
        agreement = area / union.area
        if agreement >= 0.65:
            accepted.append((site.pfi, part, agreement))
    return accepted


def dominant_pair(portion, mapped, aerial):
    """The pair explaining this parcel, even when a second footprint only nicks its edge."""

    def dominant(source):
        ranks = sorted(
            ((g.intersection(portion).area / portion.area, key) for key, g in source), reverse=True
        )
        if ranks and ranks[0][0] >= 0.85 and (len(ranks) == 1 or ranks[1][0] < 0.15):
            return ranks[0][1]
        return None

    m, a = dominant(mapped), dominant(aerial)
    return (m, a) if m and a else None


def index_premises(db, props, active_properties, mapped, ids, frames):
    lots = []
    for (
        pfi,
        pid,
        surface,
        pins,
    ) in db.execute("""SELECT o.pfi,o.government_property,p.surface,r.pin_count FROM official o
            JOIN property p ON p.id=o.government_property JOIN record r ON r.address_id=o.pfi
            WHERE o.active AND o.numbered ORDER BY o.pfi"""):
        unique = (
            active_properties[pid] == 1
            and len(props.titles[surface]) == 1
            and len(props.names[pid]) == 1
            and pid not in props.vertical
            and pins == 1
        )
        lots.append(Premise(pfi, surface, props.shapes[surface], unique))
    lots_tree = STRtree([s.lot for s in lots])
    mapped_by_id = dict(zip(ids, mapped, strict=True))
    mapped_tree = STRtree(mapped)
    arows = [
        (k, sid, score, shape(json.loads(raw)))
        for k, sid, score, raw in db.execute(
            "SELECT id,scene,score,geometry FROM aerial WHERE complete AND score>=.4 ORDER BY id"
        )
    ]
    air = {r[0]: r for r in arows}
    air_tree = STRtree([r[3] for r in arows])
    review_pairs = defaultdict(set)
    for pfi, m, a, raw in db.execute("""SELECT o.pfi,h.mapped_ids,h.aerial_ids,h.geometry
            FROM roof_cover h JOIN property p ON p.surface=h.surface JOIN official o ON o.government_property=p.id
            WHERE h.review_only AND o.active AND o.numbered"""):
        pair = dominant_pair(
            shape(json.loads(raw)),
            [(k, mapped_by_id[k]) for k in json.loads(m)],
            [(k, air[k][3]) for k in json.loads(a)],
        )
        if pair:
            review_pairs[pair].add(pfi)

    pairs = set(review_pairs)
    for key, geom in mapped_by_id.items():
        if len(lots_tree.query(geom, predicate="intersects")) < 2:
            continue
        options = [
            arows[i]
            for i in air_tree.query(geom, predicate="intersects")
            if arows[i][2] >= 0.65 and overlap(geom, arows[i][3]) >= 0.65
        ]
        if not options:
            continue
        best = min(options, key=lambda r: (frames[r[1]][1], -r[2], r[0]))
        observed = best[3]
        if any(overlap(observed, r[3]) < 0.65 for r in options):
            continue
        if any(
            ids[i] != key and overlap(observed, mapped[i]) >= 0.65
            for i in mapped_tree.query(observed, predicate="intersects")
        ):
            continue
        pairs.add((key, best[0]))

    for mid, aid in sorted(pairs):
        geom = mapped_by_id[mid]
        _, sid, _, observed = air[aid]
        plots = [
            lots[i] for i in lots_tree.query(geom.intersection(observed), predicate="intersects")
        ]
        scale = 111_320**2 * math.cos(math.radians(geom.centroid.y))
        grouped = members(geom, observed, plots, frames[sid][0], scale, props.enclosing_context)
        if len(grouped) < 2:
            continue
        portion = unary_union([g for _, g, _ in grouped]).area
        proposal = (mid, aid) in review_pairs
        if not proposal and portion < 0.65 * max(geom.area, observed.area):
            continue
        group = group_id(mid, aid)
        db.execute(
            "INSERT INTO premise_roof VALUES(?,?,?,?,?)",
            (group, mid, aid, overlap(geom, observed), int(proposal)),
        )
        db.executemany(
            "INSERT INTO premise_member VALUES(?,?,?,?,?)",
            [
                (group, pfi, pack(g.__geo_interface__), g.area * scale, agreement)
                for pfi, g, agreement in sorted(grouped, key=lambda r: r[0])
            ],
        )
