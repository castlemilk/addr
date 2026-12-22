"""Get the same registered image and footprint for each side of a roof comparison."""

from . import evaluate_roof_structure as old
from . import roof_face_labels as labels
from . import roof_faces_roster as panel


def jobs():
    yield ("human", "Mooroolbark", "")
    for tag, dataset in (("replay", panel.prior), ("fresh", panel)):
        for tile in dataset.TILES:
            yield tag, "Bern", tile
        for uid in sorted(dataset.roster()[1]):
            yield tag, "Christchurch", uid


def swiss(dataset, tile):
    ids = set(old.read(dataset.SWISS_IDS)["tiles"][tile])
    spec = old.read(dataset.BERN)["tiles"][tile]
    for uid, im, roof, g, shift, triangles in labels.crests.registered_roofs(
        dataset.FOLDER, tile, spec
    ):
        if str(uid) in ids:
            yield str(uid), im, roof, g, shift, triangles


def images(job):
    tag, region, key = job
    if tag == "human":
        for ident, im, roof, g, *_ in old.data.cases.local():
            yield ident[-1], im, roof, g
    elif region == "Bern":
        for uid, im, roof, g, *_ in swiss(panel if tag == "fresh" else panel.prior, key):
            yield uid, im, roof, g
    else:
        im, roof, g, *_ = (panel if tag == "fresh" else panel.prior).inputs(key)
        yield key, im, roof, g


def parent(tag, region, uid, im, roof, g):
    if tag == "fresh":
        layers = old.data.parent_graph(uid, region, im, roof, g)
        return old.model.compute(im, roof, g, layers)
    row = old.drawings()["fresh" if tag == "replay" else tag, region, uid]
    if row["input"] != old.data.cases.data.input_hash(im, roof, g):
        raise ValueError("The frozen v31 graph uses different input imagery")
    return row["versions"]["v31"]["automatic"]


def prepare(job):
    for uid, im, roof, g in images(job):
        old.data.parent_graph(uid, job[1], im, roof, g)
    print(*job, flush=True)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(7) as ex:
        list(ex.map(prepare, (job for job in jobs() if job[0] == "fresh")))
