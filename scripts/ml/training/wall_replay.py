"""Historical controls use the original upper outlines and full laser search."""

from concurrent.futures import ProcessPoolExecutor

from .collect_wall_sections import collected, file_for, paths, read, tile
from .reserve_wall_roofs import DEST


def tables(g):
    if g not in ("trial", "confirm"):
        return paths(g)
    folder = DEST / g
    sites = {r["tile"]: r["site"] for r in read(folder / "sources.json")["tiles"]}
    return [
        (g, t, s, sites[t], read(folder / "surfaces.json")["tiles"][t])
        for t, s, *_ in read(folder / "reserve.json")["tiles"]
    ]


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        for g in ("trial", "confirm"):
            work = []
            for task in tables(g):
                if file_for(g, task[1]).exists():
                    collected(task)
                else:
                    work.append(pool.submit(tile, task, None))
            for f in work:
                print(g, f.result())
