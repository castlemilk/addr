import pytest
from scripts.ml.commercial_shared_roofs import allocate_portions
from shapely.geometry import box


def test_only_exclusive_intersections_are_allocated_and_common_cover_is_conserved():
    roofs = {"north": box(0, 0, 10, 5), "south": box(0, 6, 10, 10)}
    lots = {
        1: box(0, 0, 2, 4),
        2: box(3, 0, 5, 4),
        3: box(6, 4, 7, 7),  # touches both roofs with positive area
        4: box(8, 5, 9, 6),  # touches both eaves without covering either
    }
    assigned, unresolved, remainder = allocate_portions(roofs, lots, 10, 10)
    assert set(assigned) == {1, 2}
    assert all(side == "north" and area.equals(lots[key]) for key, (side, area) in assigned.items())
    assert unresolved == {3: ["north", "south"], 4: []}
    assert remainder["north"].area == 34 and remainder["south"].equals(roofs["south"])


def test_duplicate_roof_and_clipped_lot_are_rejected():
    roof = box(1, 1, 10, 10)
    with pytest.raises(ValueError, match="Overlapping source polygons"):
        allocate_portions({"a": roof, "copy": roof}, {1: box(2, 2, 3, 3)}, 12, 12)
    with pytest.raises(ValueError, match="Incomplete or invalid"):
        allocate_portions({"a": roof}, {1: box(-1, 1, 2, 2)}, 12, 12)
