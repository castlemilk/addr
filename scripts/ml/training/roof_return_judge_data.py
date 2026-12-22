"""Cache independent, building-class laser returns from the later LINZ survey for judging only."""

import argparse
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from rasterio.warp import transform
from shapely.geometry import Point, shape

from ..scene_training import atomic_json
from . import christchurch_roof_returns as raw
from . import reserve_plane_roofs as fresh
from . import reserve_ridge_confirmation as preceding
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import saved

COMMIT = "8d51580f819b311ebb5bdddbef1269ceefb50977"
REPO = "repository-christchurch-lidar-point-cloud-2025"
API = f"https://data.linz.govt.nz/services/api/v1/repos/linz/{REPO}/query-points/{COMMIT}:{REPO}/"
ROOT = Path(".run/roof-surfaces-v21/verification") / COMMIT
REGISTER = fresh.MANIFEST.with_name("christchurch-judge-returns-v21.json")
SUBJECTS = {"1955783", "2110512"}
LOCAL = threading.local()


def session():
    if not hasattr(LOCAL, "http"):
        LOCAL.http = requests.Session()
    return LOCAL.http


def get_cell(args):
    x, y = args
    path = ROOT / "cells" / f"{x:.2f}_{y:.2f}.npz"
    if path.exists():
        return path
    params = dict(x=x, y=y, crs="native", radius=3.3, num_points=1000)
    for trial in range(8):
        try:
            response = session().get(API, params=params, timeout=(10, 40))
            response.raise_for_status()
            points = [p for p in response.json()["points"] if p["Classification"] == 6]
            break
        except (requests.RequestException, ValueError, KeyError):
            if trial == 7:
                raise
            time.sleep(min(18, 1.5**trial))
    if points:
        xx, yy = transform(
            "EPSG:4326", "EPSG:2193", [p["X"] for p in points], [p["Y"] for p in points]
        )
        # Store coordinates relative to the cell so float32 retains millimetres.
        xyz = np.column_stack([np.asarray(xx) - x, np.asarray(yy) - y, [p["Z"] for p in points]])
    else:
        xyz = np.empty((0, 3))
    raw.save_points(path, xyz.astype(np.float32))
    return path


def sites(row):
    roof = shape(row["geometry"])
    a, b, c, d = roof.bounds
    return [
        (x, y)
        for x in range(4 * math.floor(a / 4), math.ceil(c) + 4, 4)
        for y in range(4 * math.floor(b / 4), math.ceil(d) + 4, 4)
        if roof.distance(Point(x, y)) <= 3.1
    ]


def selection():
    return [r for r in saved(preceding.SHAPES) if r["id"] in SUBJECTS] + fresh.roster()[1]


def prepare(workers, *, rows=None, register=REGISTER, reservation=fresh.MANIFEST):
    rows = selection() if rows is None else rows
    bounds = {r["id"]: r["bounds"] for r in rows}
    by_roof = {r["id"]: sites(r) for r in rows}
    tiles = sorted(set().union(*map(set, by_roof.values())))
    print("Retrieving", len(tiles), "sample circles across", len(rows), "roofs", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(get_cell, tiles), 1):
            if i % 200 == 0:
                print(i, "sample circles ready", flush=True)
    hashes = {}
    for uid, cells in by_roof.items():
        west, _, _, north = bounds[uid]
        arrays = []
        for x, y in cells:
            with np.load(get_cell((x, y)), allow_pickle=False) as f:
                a = f["xyz"].astype(float)
            arrays.append(np.column_stack([a[:, 0] + (x - west), (north - y) - a[:, 1], a[:, 2]]))
        pts = np.unique(np.round(np.concatenate(arrays), 3), axis=0).astype(np.float32)
        path = ROOT / (raw.crop_key(uid, bounds[uid]) + ".npz")
        raw.save_points(path, pts)
        hashes[path.stem] = digest(path)
    card = dict(
        commit=COMMIT,
        licence="CC BY 4.0",
        source=API,
        reservation=digest(reservation),
        crops=hashes,
    )
    if register.exists() and read(register) != card:
        raise ValueError("Independent verification data changed")
    atomic_json(register, card)
    print(len(hashes), "roof verification crops ready", flush=True)


def points(uid, bounds, g, *, register=REGISTER):
    key = raw.crop_key(uid, bounds)
    path = ROOT / (key + ".npz")
    if read(register)["crops"][key] != digest(path):
        raise ValueError("Independent verification crop has changed")
    with np.load(path, allow_pickle=False) as f:
        return f["xyz"].astype(float) - [g / 2, g / 2, 0.0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=7)
    prepare(parser.parse_args().workers)
