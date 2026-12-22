"""Draw two real address-to-building examples from the indexed layers and original reference geometry."""

import json
import math
import sqlite3
from contextlib import closing

import matplotlib
from shapely.affinity import affine_transform
from shapely.geometry import shape
from shapely.plotting import patch_from_polygon

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def draw_examples(db, root, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.25))
    fig.subplots_adjust(left=0.055, right=0.945, top=0.78, bottom=0.17, wspace=0.24)
    fig.patch.set_facecolor("#fbfaf7")
    fig.text(
        0.055, 0.93, "Linking an address to its roof", fontsize=22, weight="bold", color="#162d36"
    )
    colors = {"property": "#2869a7", "building": "#b36815", "review": "#6b3785", "pin": "#1a303a"}
    with closing(
        sqlite3.connect(f"file:{root / 'data/reviews/eyes/eyes.sqlite'}?mode=ro", uri=True)
    ) as refs:
        for ax, aid, name in zip(
            axes, (29790, 2028), ("27 Cambridge Road", "Harbour Esplanade"), strict=True
        ):
            row = db.execute("SELECT * FROM record WHERE address_id=?", (aid,)).fetchone()
            if not row or name.upper() not in row["full_address"].upper():
                raise ValueError(f"The saved example {name} is missing from this address register.")
            lon, lat = row["lon"], row["lat"]
            mx = 111320 * math.cos(math.radians(lat))
            transform = [mx, 0, 0, 111320, -lon * mx, -lat * 111320]
            title = json.loads(row["property_ids"])[0]
            surface, raw = db.execute(
                "SELECT s.id,s.geometry FROM property p JOIN surface s ON s.id=p.surface WHERE p.id=?",
                (title,),
            ).fetchone()
            land = affine_transform(shape(json.loads(raw)), transform)
            ax.add_patch(
                patch_from_polygon(
                    land, facecolor="#e0edf6", edgecolor=colors["property"], linewidth=2
                )
            )
            for (raw,) in db.execute(
                "SELECT f.geometry FROM intersection i JOIN footprint f ON f.id=i.footprint WHERE i.surface=?",
                (surface,),
            ):
                building = affine_transform(shape(json.loads(raw)), transform)
                ax.add_patch(
                    patch_from_polygon(
                        building,
                        facecolor="#efca95",
                        edgecolor=colors["building"],
                        linewidth=1.5,
                        alpha=0.8,
                    )
                )
            saved = refs.execute(
                """SELECT payload FROM "references" WHERE address_id=? AND tier IN ('T1','T2')
                                   AND json_extract(payload,'$.object_kind')='building' ORDER BY ref_id LIMIT 1""",
                (aid,),
            ).fetchone()
            if saved:
                roof = affine_transform(shape(json.loads(saved[0])["geometry_wgs84"]), transform)
                ax.add_patch(
                    patch_from_polygon(
                        roof, fill=False, edgecolor=colors["review"], linewidth=2, linestyle="--"
                    )
                )
            ax.scatter([0], [0], s=55, c=colors["pin"], edgecolors="white", linewidth=1, zorder=5)
            w, s, e, n = land.bounds
            radius = max(e - w, n - s) * 0.63
            cx, cy = (w + e) / 2, (s + n) / 2
            ax.set(xlim=(cx - radius, cx + radius), ylim=(cy - radius, cy + radius), aspect="equal")
            ax.set_facecolor("#f1f2ef")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#d8dedc")
            pin_text = (
                "one address at the pin"
                if row["pin_count"] == 1
                else f"{row['pin_count']} addresses at one pin"
            )
            ax.set_title(name, loc="left", fontsize=15, color="#162d36", weight="bold", pad=20)
            ax.text(
                0,
                1.018,
                f"{row['suburb'].title()}  ·  {pin_text}",
                transform=ax.transAxes,
                fontsize=9,
                color="#475c62",
            )
            length = 10 if radius < 50 else 25
            left, base = cx - radius * 0.87, cy - radius * 0.87
            ax.plot([left, left + length], [base, base], c=colors["pin"], lw=2)
            ax.text(left, base + 0.035 * radius, f"{length} m", fontsize=8, color=colors["pin"])
    keys = [
        Line2D([], [], color=colors["property"], lw=2, label="Official property"),
        Line2D([], [], color=colors["building"], lw=2, label="Mapped building"),
        Line2D([], [], color=colors["review"], lw=2, ls="--", label="Saved roof outline"),
        Line2D([], [], marker="o", ls="", color=colors["pin"], label="Address pin"),
    ]
    fig.legend(
        handles=keys,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.069),
        ncols=4,
        frameon=False,
        fontsize=9,
    )
    fig.text(
        0.5,
        0.039,
        "Vicmap Property · Microsoft Global ML Building Footprints · addr address and roof references",
        ha="center",
        fontsize=8,
        color="#53666b",
    )
    fig.savefig(output, dpi=175, facecolor=fig.get_facecolor())
    plt.close(fig)
