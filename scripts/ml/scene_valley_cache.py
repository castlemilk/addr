"""Reuse a machine drawing only after verifying its original image, scene, and registered model."""

import hashlib
import json

from . import valley_full_line_guard as baseline
from .scene_training import atomic_json


def _payload_hash(graph):
    packed = json.dumps(graph, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(packed).hexdigest()


def location(directory, scene_id, uid, raw, engine):
    digest = baseline.parent.earlier.digest(engine.CARD)
    key = dict(checkpoint=digest, scene=hashlib.sha256(raw).hexdigest(), object=uid)
    return directory / scene_id / (uid + "-" + engine.VERSION + ".json"), key


def read(path, key, engine):
    try:
        record = json.loads(path.read_bytes())
        graph = record["drawing"]
        if (
            record["key"] == key
            and graph["version"] == engine.VERSION
            and graph["checkpointSha256"] == key["checkpoint"]
            and record["sha256"] == _payload_hash(graph)
        ):
            return graph
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


def predict(directory, scene_id, uid, raw, photo, outline, gsd, engine, *, build=None, evidence=None):
    # The caller has already read and verified the source PNG against the scene.
    baseline.parent.field.parent.registered()
    baseline.parent.field.registered()
    baseline.parent.registered()
    baseline.registered()
    engine.registered()
    path, key = location(directory, scene_id, uid, raw, engine)
    if evidence is not None:
        key = {**key, "evidence": evidence}
    digest = key["checkpoint"]
    cached = read(path, key, engine)
    if cached is not None:
        return cached
    graph = (build or engine.predict)(photo, outline, gsd)
    if graph["version"] != engine.VERSION or graph["checkpointSha256"] != digest:
        raise ValueError("Endpoint drawing does not match its signed model")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path, dict(key=key, sha256=_payload_hash(graph), drawing=graph))
    except OSError:
        # A read-only runtime can still return the verified fresh inference.
        pass
    return graph


def predict_joint(directory, scene_id, uid, raw, photo, outline, gsd, engine):
    return _predict_from_parents(
        directory,
        scene_id,
        uid,
        raw,
        photo,
        outline,
        gsd,
        engine,
        engine.parent,
        engine.joins.aerial,
        engine.plane.field_model,
    )


def predict_crest_repair(directory, scene_id, uid, raw, photo, outline, gsd, engine):
    return _predict_from_parents(
        directory,
        scene_id,
        uid,
        raw,
        photo,
        outline,
        gsd,
        engine,
        engine.parent,
        engine.parent.parent,
        engine.parent.plane.field_model,
    )


def predict_bend_valleys(directory, scene_id, uid, raw, photo, outline, gsd, engine):
    return _predict_from_parents(
        directory, scene_id, uid, raw, photo, outline, gsd,
        engine, engine.parent, engine.parent.parent, engine.parent.parent.plane.field_model,
    )


def predict_gable_valleys(directory, scene_id, uid, raw, photo, outline, gsd, engine, surface):
    evidence = None
    if surface is not None:
        _, origin, cell, spec = surface
        evidence = dict(height=spec["heightSha256"], origin=list(map(float, origin)),
                        cell=float(cell), source=spec["source"])
    return _predict_from_parents(
        directory, scene_id, uid, raw, photo, outline, gsd, engine, engine.parent,
        engine.parent.parent, engine.parent.parent.plane.field_model,
        arguments={"surface": surface}, evidence=evidence,
    )


def _predict_from_parents(
    directory, scene_id, uid, raw, photo, outline, gsd, engine, current, earlier, field_model,
    *, arguments=None, evidence=None
):
    def build(image, roof, g):
        # Reuse only complete, authenticated image-only drawings of this very roof.
        # On a new roof the normal pipeline computes the two predecessors together.
        layers = []
        for parent in (current, earlier):
            parent.registered()
            path, key = location(directory, scene_id, uid, raw, parent)
            layer = read(path, key, parent)
            if layer is None:
                return engine.predict(image, roof, g, **(arguments or {}))
            layers.append(layer)
        field = field_model.infer(image, roof, g)
        return engine.complete(image, roof, g, field, *layers, **(arguments or {}))

    return predict(directory, scene_id, uid, raw, photo, outline, gsd, engine, build=build, evidence=evidence)
