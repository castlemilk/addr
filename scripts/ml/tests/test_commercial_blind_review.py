import hashlib
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

import pytest


SCRIPTS = Path(__file__).resolve().parents[3] / ".opencode/skills/addr-commercial-roof-review/scripts"


def script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_short_eave_discrepancy_can_escalate_nearly_identical_outlines():
    compare = script("compare_blind").compare
    previous = {"ring": [[0, 0], [95, 0], [95, 80], [0, 80]]}
    proposal = {"ring": [[0, 0], [95, 0], [95, 80], [9, 80], [9, 78], [0, 78]]}
    options = {"width": 100, "height": 100, "meters_per_pixel": 0.24}
    result = compare(previous, proposal, evidence_flags=["Corner hidden by a tree"], **options)
    assert result["iou"] > 0.99 and result["p95Px"] < 3 and result["routeToAstra"]
    assert compare(previous, None, evidence_flags=[], **options)["iou"] is None


@pytest.mark.parametrize("edge", [99, 100])
def test_matching_traces_that_follow_the_crop_edge_still_escalate(edge):
    compare = script("compare_blind").compare
    options = {"width": 100, "height": 100, "meters_per_pixel": 0.1, "evidence_flags": []}
    clipped = {"ring": [[40, 20], [edge, 25], [edge, 65], [35, 68]]}
    result = compare(clipped, clipped, **options)
    assert result["iou"] == pytest.approx(1) and result["p95Px"] == pytest.approx(0) and result["routeToAstra"]
    assert any("wider view" in reason for reason in result["reasons"])
    point_contact = {"ring": [[40, 20], [edge, 45], [35, 68]]}
    assert not compare(point_contact, point_contact, **options)["routeToAstra"]


def test_same_size_different_crops_are_rejected(tmp_path):
    compare = script("compare_blind").review
    contents = json.dumps({"sites": {"row": {"ring": [[0, 0], [5, 0], [0, 5]]}}}).encode()
    (tmp_path / "frozen.json").write_bytes(contents)
    entry = {"file": "frozen.json", "sha256": hashlib.sha256(contents).hexdigest(), "cropSha256": {"row": "a" * 64}}
    manifest = {"first": entry, "second": {**entry, "cropSha256": {"row": "b" * 64}},
                "cases": {"row": {"cropSha256": "a" * 64, "width": 10, "height": 10,
                                   "metersPerPixel": 0.24, "evidenceFlags": []}}}
    path = tmp_path / "comparison.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="same original crop"):
        compare(path)


def test_licence_lookup_uses_premises_suburb_and_preserves_address_suffixes(tmp_path):
    extract = script("licensed_premises").extract
    workbook = tmp_path / "licences.xlsx"
    columns = ["Licence Number", "Trading As", "Street Address", "Suburb", "Postal Suburb"]
    rows = [columns, ["17", "Example shop", "101A Sample Road", "MOOROOLBARK", "MONTROSE"],
            ["18", "Elsewhere", "12 Sample Road", "MONTROSE", "MOOROOLBARK"]]
    markup = []
    for i, values in enumerate(rows, 1):
        cells = [f'<c r="{col}{i}" t="inlineStr"><is><t>{value}</t></is></c>' for col, value in zip("ABCDE", values)]
        markup.append("<row>" + "".join(cells) + "</row>")
    with ZipFile(workbook, "w") as data:
        ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
        data.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{ns}"><sheetData>{"".join(markup)}</sheetData></worksheet>')
    result = extract(workbook, "Mooroolbark")
    assert result["records"] == [dict(zip(columns[:4], rows[1][:4]))]
