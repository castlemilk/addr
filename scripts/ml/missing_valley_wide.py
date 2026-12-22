"""Expose the separately calibrated wider branch drawing in the scene comparison."""

from . import missing_valley_release as model

CARD = model.CARD
VERSION = model.VERSION + "-wide"
registered = model.registered


def predict(photo, roof, g):
    layer = model.predict(photo, roof, g, setting="wider")
    return {**layer, "version": VERSION}
