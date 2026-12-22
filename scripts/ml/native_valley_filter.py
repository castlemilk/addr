"""Apply the independently benchmarked weak-valley filter to a v48.1 aerial drawing."""

from . import native_valley_model as model

VERSION = model.VERSION + "-filter"
CARD = model.CARD
DIGEST = model.DIGEST


def registered():
    return model.registered()


def predict(image, roof, g):
    card = registered()
    graph = model.base.previous.predict(image, roof, g)
    rows, form, weak, native, _ = model.prepare(image, roof, g, graph)
    drawing, actions = model.remove(graph, rows, form, weak, native, card["policy"])
    return {
        **drawing,
        "aerialValleyChanges": actions,
        "source": "aerial",
        "version": VERSION,
        "checkpointSha256": DIGEST(CARD),
    }
