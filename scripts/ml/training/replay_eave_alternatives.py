"""Compatibility for unresolved archival reads saved as null before the list schema."""

from unittest.mock import patch

from . import score_eave_alternatives as judge

OLD_READ = "2e1db2c2c4a9013aeb9b018df850483a1a739bfd3fcb86413a8ca80af8afff35"


def read(file):
    rows = judge.base.read(file)
    if file == judge.base.PRIOR / "visual-checks.json":
        if judge.digest(file) != OLD_READ:
            raise ValueError("Earlier labels changed")
        return [
            dict(row, points=[])
            if row["points"] is None and row["confidence"] == "unresolved"
            else row
            for row in rows
        ]
    return rows


if __name__ == "__main__":
    with patch.object(judge, "read", read):
        judge.score()
