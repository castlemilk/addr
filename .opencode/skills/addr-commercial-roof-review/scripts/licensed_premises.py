"""Extract premises in one suburb from Victoria's published liquor licences by location workbook."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile


SHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
FIELDS = ("Licence Number", "Trading As", "Street Address", "Suburb")


def extract(workbook, suburb):
    suburb = suburb.strip().casefold()
    if not suburb:
        raise ValueError("Specify the premises suburb")
    records = []
    with ZipFile(workbook) as data:
        strings = []
        if "xl/sharedStrings.xml" in data.namelist():
            for item in ET.fromstring(data.read("xl/sharedStrings.xml")):
                strings.append("".join(part.text or "" for part in item.iter(SHEET + "t")))
        found_header = False
        for member in data.namelist():
            if not re.fullmatch(r"xl/worksheets/sheet[0-9]+\.xml", member):
                continue
            header = {}
            with data.open(member) as stream:
                for _, row in ET.iterparse(stream, events=("end",)):
                    if row.tag != SHEET + "row":
                        continue
                    cells = {}
                    for cell in row.findall(SHEET + "c"):
                        column = re.sub(r"[0-9]+$", "", cell.attrib["r"])
                        value = cell.findtext(SHEET + "v", default="")
                        kind = cell.get("t")
                        if kind == "s" and value:
                            value = strings[int(value)]
                        elif kind == "inlineStr":
                            value = "".join(t.text or "" for t in cell.iter(SHEET + "t"))
                        cells[column] = value.strip()
                    row.clear()
                    if set(FIELDS) <= set(cells.values()):
                        header = {name: col for col, name in cells.items() if name in FIELDS}
                        found_header = True
                    elif header and cells.get(header["Suburb"], "").casefold() == suburb:
                        records.append({name: cells.get(header[name], "") for name in FIELDS})
        if not found_header:
            raise ValueError("Workbook has no recognised premises table")
    return {"sourceSha256": hashlib.sha256(workbook.read_bytes()).hexdigest(), "records": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--suburb", required=True)
    args = parser.parse_args()
    print(json.dumps(extract(args.workbook, args.suburb), indent=2, ensure_ascii=False))
