"""Retain the primary aerial's best valley unless a stronger second view clears the individual cutoff."""

VERSION = "valley-capture-choice-v1"


def prefer_other(primary, other, threshold):
    return other is not None and other >= threshold and (primary is None or other > primary)
