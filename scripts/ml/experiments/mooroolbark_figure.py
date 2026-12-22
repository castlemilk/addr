"""Map the original index and official roof coverage on the same suburb boundary."""

import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from shapely import get_parts
from shapely.geometry import Point, shape

from scripts.ml.mooroolbark_support import overlap
from scripts.ml.training.common import lonlat_to_pixel


def plot(db, geo, output):
    captured = db.execute("SELECT date FROM source WHERE provider='Vicmap Address'").fetchone()[0]
    date = (
        datetime.fromisoformat(captured)
        .astimezone(ZoneInfo("Australia/Melbourne"))
        .strftime("%d %B %Y")
    )
    boundary = shape(
        json.loads(db.execute("SELECT payload FROM metadata WHERE name='boundary'").fetchone()[0])
    )
    west, south, east, north = boundary.bounds
    origin = boundary.centroid
    sx, sy = 111.32 * math.cos(math.radians(origin.y)), 111.32

    def xy(lon, lat):
        return (lon - origin.x) * sx, (lat - origin.y) * sy

    previous = [
        (x, y)
        for x, y in geo.execute(
            "SELECT lon,lat FROM addresses WHERE state='VIC' AND suburb='MOOROOLBARK'"
        )
        if boundary.covers(Point(x, y))
    ]
    records = db.execute(
        "SELECT lon,lat,roof_evidence,address_result FROM coverage WHERE active AND numbered"
    ).fetchall()
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 6.4))
    fig.patch.set_facecolor("#fafaf6")
    fig.subplots_adjust(left=0.035, right=0.975, top=0.81, bottom=0.15, wspace=0.09)
    fig.text(
        0.04, 0.94, "Mooroolbark property coverage", fontsize=23, weight="bold", color="#13332c"
    )
    fig.text(
        0.04,
        0.895,
        f"Address points inside the official suburb boundary  ·  {date}",
        fontsize=10,
        color="#465951",
    )
    for axis in axes:
        axis.set_facecolor("#fafaf6")
        for part in get_parts(boundary):
            x, y = zip(*(xy(u, v) for u, v in part.exterior.coords), strict=True)
            axis.fill(x, y, color="#eef0e9", edgecolor="#89988c", linewidth=0.8, zorder=0)
        axis.set_xlim((west - origin.x) * sx - 0.15, (east - origin.x) * sx + 0.15)
        axis.set_ylim((south - origin.y) * sy - 0.12, (north - origin.y) * sy + 0.12)
        axis.set_aspect("equal")
        axis.axis("off")

    def dots(axis, rows, color, label):
        if rows:
            x, y = zip(*(xy(u, v) for u, v in rows), strict=True)
            axis.scatter(x, y, s=2.4, color=color, linewidths=0, label=f"{label}   {len(rows):,}")

    dots(axes[0], previous, "#33627f", "Locally indexed addresses")
    axes[0].set_title("Previous address index", fontsize=13, loc="left", weight="bold")
    axes[1].set_title("Current official address register", fontsize=13, loc="left", weight="bold")
    dots(
        axes[1],
        [(x, y) for x, y, _, r in records if r == "both_sources"],
        "#216a55",
        "Two sources agree on a roof",
    )
    dots(
        axes[1],
        [(x, y) for x, y, seen, r in records if seen and r != "both_sources"],
        "#ce9a3f",
        "Other on-site roof evidence",
    )
    dots(
        axes[1],
        [(x, y) for x, y, seen, _ in records if not seen],
        "#94485a",
        "Roof evidence still needed",
    )
    for axis in axes:
        axis.legend(
            loc="upper left",
            bbox_to_anchor=(-0.015, 0.01),
            frameon=False,
            fontsize=9,
            markerscale=4,
            labelspacing=0.5,
            handletextpad=0.4,
        )
    fig.savefig(output, dpi=165, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_cambridge(db, root, output):
    """Compare the parcel footprint and selected aerial roof against the same saved reviewer trace."""
    row = db.execute("""SELECT l.local_id,i.scene,i.image_sha,i.signature,f.geometry,a.geometry FROM coverage c
        JOIN local_link l ON l.pfi=c.pfi JOIN footprint f ON f.id=c.mapped_id JOIN aerial a ON a.id=c.aerial_id JOIN imagery i ON i.scene=a.scene
        WHERE c.street='CAMBRIDGE ROAD' AND c.number='27' AND c.unit='' AND c.address_result='both_sources' ORDER BY l.local_id LIMIT 1""").fetchone()
    if not row:
        output.unlink(missing_ok=True)
        return
    with closing(
        sqlite3.connect(f"file:{root / 'data/reviews/eyes/eyes.sqlite'}?mode=ro", uri=True)
    ) as refs:
        saved = refs.execute(
            """SELECT payload FROM "references" WHERE address_id=? AND tier IN ('T1','T2')
            AND json_extract(payload,'$.provenance')='crm:reviewer' AND json_extract(payload,'$.independent_geometry') ORDER BY ref_id LIMIT 1""",
            (row[0],),
        ).fetchone()
    if not saved:
        output.unlink(missing_ok=True)
        return
    folder = root / "data/scenes" / row[1]
    model = folder / "models" / f"{row[3]}.json"
    scene = json.loads((model if model.is_file() else folder / "latest.json").read_text())
    if scene["model_signature"] != row[3] or scene["image_sha256"] != row[2]:
        raise ValueError("Cambridge image or model identity changed.")
    reference = shape(json.loads(saved[0])["geometry_wgs84"])
    outlines = [shape(json.loads(r)) for r in row[4:]]

    def rings(g):
        return [
            lonlat_to_pixel(list(ring.coords), scene)
            for part in get_parts(g)
            for ring in (part.exterior, *part.interiors)
        ]

    box_pixels = [point for g in [*outlines, reference] for ring in rings(g) for point in ring]
    xs, ys = zip(*box_pixels, strict=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.8), facecolor="#fafaf6")
    fig.subplots_adjust(left=0.025, right=0.975, top=0.79, bottom=0.16, wspace=0.06)
    fig.text(0.035, 0.91, "27 Cambridge Road", weight="bold", fontsize=21, color="#19362d")
    with Image.open(folder / f"{row[2]}.png") as photo:
        for ax, title, candidate in zip(
            axes, ["Mapped building", "Selected aerial roof"], outlines, strict=True
        ):
            ax.imshow(photo)
            for polygon, style, color in [
                (candidate, "-", "#ffb64d"),
                (reference, "--", "#52f4e4"),
            ]:
                for ring in rings(polygon):
                    ax.plot(*zip(*ring, strict=True), linestyle=style, linewidth=1.8, color=color)
            ax.set_xlim(min(xs) - 18, max(xs) + 18)
            ax.set_ylim(max(ys) + 18, min(ys) - 18)
            ax.set_title(
                f"{title}   ·   {overlap(reference, candidate):.1%} overlap",
                loc="left",
                fontsize=11,
            )
            ax.axis("off")
    fig.legend(
        [Line2D([0], [0], color="#b87408", lw=2), Line2D([0], [0], color="#158b81", ls="--", lw=2)],
        ["Candidate outline", "Saved reviewer outline"],
        loc="lower center",
        ncol=2,
        frameon=False,
    )
    fig.savefig(output, dpi=155, facecolor=fig.get_facecolor())
    plt.close(fig)
