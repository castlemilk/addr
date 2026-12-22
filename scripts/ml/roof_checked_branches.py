"""Require the same partial-support check for eave-to-crease stops as for other attached arms.

Applied to the completed proposal. If rejected, roll back the entire edit,
including its pending face subdivisions.
"""

from . import roof_branch_planes as trial

VERSION = "checked-branches-v1"
MINIMUM_SUPPORT = 0.65


def accept(change):
    return (
        not change or change.get("mode") != "dock" or change.get("support", 0.0) >= MINIMUM_SUPPORT
    )


def revise(graph, photo, shape, g):
    result = trial.revise(graph, photo, shape, g)
    return result if accept(result.get("branchPlanes")) else graph


def for_scene(root, scene, photo, roof, g, graph, *, include_wing_spans=False, **options):
    if include_wing_spans != "branch-planes":
        return trial.for_scene(
            root, scene, photo, roof, g, graph, include_wing_spans=include_wing_spans, **options
        )
    b = trial.parent.for_scene(
        root, scene, photo, roof, g, graph, include_wing_spans="shadow-planes", **options
    )
    if options.get("lock_eave"):
        return b
    return revise(b, photo, trial.planes.base.first.active(roof, b), g)
