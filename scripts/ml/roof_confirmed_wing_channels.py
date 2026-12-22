"""Require a second reading of a changed valley, preserving aerial-only removals for review."""

import json

import numpy as np

from . import roof_wing_layout_model as previous

channels = previous.channels
laser = channels.support
parent, DIGEST = previous.parent, previous.DIGEST
VERSION = "roof-wing-channels-v48-1"
CARD = previous.CARD.with_name(VERSION + ".json")


def signature():
    return dict(
        engine=DIGEST(__file__), previous=DIGEST(previous.CARD), signedHeights=DIGEST(laser.CARD)
    )


def registered():
    previous.registered()
    laser.registered()
    card = json.loads(CARD.read_bytes())
    if card["version"] != VERSION or card["sha256"] != signature():
        raise ValueError("Changed valley confirmation policy")
    return card


def evidence(im, roof, g, base, surface):
    obs = channels.Evidence(im, roof, g, surface)
    mode = "aerial" if obs.profile.height is None else "measured"
    config = previous.registered()["policy"][mode]
    rows, recess = channels.geometry.proposals(obs, base)
    if not rows:
        return mode, [], []
    tree = channels.heads(channels.registered()["sha256"]["weights"])[mode]
    pr = previous.parent_shape.estimates(channels.features(obs, rows, recess, base), tree)
    crops = previous.optical.Crops(im, roof, g)
    sha = DIGEST(previous.optical.IMAGE)
    px = None
    if config["pixels"]:
        px = previous.optical.predict(crops.patches([q["points"] for q in rows]), sha)
        pr = previous.combine(pr, px, config["pixels"])
    offers = channels.actions(rows, pr)
    graph, active = channels.apply(base, rows, offers, config["actions"], g)
    if not active or not previous.valid(graph, roof, g):
        return mode, rows, []
    accepted = set(active)
    offers = [q for q in offers if (q[0], q[2]) in accepted]
    indices = [j for _, _, j in offers]
    paths = [rows[j]["points"] for j in indices]
    optical = px[indices] if px is not None else previous.optical.predict(crops.patches(paths), sha)
    valley = optical[:, 1]
    other = optical[:, 2]
    if mode == "measured":
        x = laser.path_features(obs, paths)
        signed = previous.parent_shape.estimates(
            x, laser.weights(laser.registered()["sha256"]["weights"])
        )[:, 0].clip(0, 1)
        valley = np.sqrt(valley * signed)
        contradiction = np.sqrt((1 - optical[:, 1]) * (1 - signed))
    else:
        contradiction = np.zeros(len(indices))
    checks = []
    for i, (action, rank, j) in enumerate(offers):
        confidence = contradiction[i] if action == "withhold" else valley[i]
        if action == "relabel":
            confidence *= 1 - 0.45 * other[i]
        checks.append((action, float(rank), j, float(confidence)))
    return mode, rows, checks


def choose(base, rows, checks, rule, g):
    accepted = []
    review = []
    for action, rank, j, confidence in checks:
        threshold = rule.get(action)
        if threshold is not None and confidence >= threshold:
            accepted.append((action, rank, j))
        else:
            q = rows[j]
            review.append(
                dict(
                    action=action,
                    points=q["points"],
                    lineId=q.get("uid"),
                    confidence=round(confidence, 4),
                )
            )
    graph, actions = channels.apply(
        base, rows, accepted, dict.fromkeys(("add", "relabel", "withhold"), 0.0), g
    )
    return graph, [a for a, _ in actions], review


def revise(im, roof, g, base, trial, surface=None):
    card = registered()
    if not trial.get("wingChannels") or "gable" in trial["wingChannels"]:
        graph, actions, review = trial, trial.get("wingChannels", []), []
    else:
        mode, rows, checks = evidence(im, roof, g, base, surface)
        graph, actions, review = choose(base, rows, checks, card["policy"][mode], g)
        if actions and not previous.valid(graph, roof, g):
            graph, actions = base, []
    return {
        **graph,
        "wingChannels": actions,
        "wingChannelReview": review,
        "version": VERSION,
        "checkpointSha256": DIGEST(CARD),
    }


def predict(im, roof, g, surface=None):
    base = previous.parent_shape.predict(im, roof, g, surface)
    trial = previous.revise(im, roof, g, base, surface)
    return revise(im, roof, g, base, trial, surface)


def complete(im, roof, g, field, previous_graph, base, surface=None):
    earlier = previous.parent_shape.complete(im, roof, g, field, previous_graph, base, surface)
    trial = previous.revise(im, roof, g, earlier, surface)
    return revise(im, roof, g, earlier, trial, surface)
