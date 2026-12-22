"""Capture frozen visual features for the entire eligible local development pool only."""

from unittest.mock import patch

from .capture_landmark_eaves import OUT, WORK, old, read, verify


def main():
    verify()
    sources = read(OUT.parent / "local-returns/split.json")["rows"]
    rows = {
        k: r
        for k, r in sources.items()
        if r["role"] == "train"
        and k.isdigit()
        and not (WORK.parent / "roof-decoder/features" / (r["sha"] + ".npz")).exists()
    }

    def catalog(f):
        return rows if f == WORK / "catalog.json" else read(f)

    with patch.object(old, "WORK", WORK), patch.object(old, "read", catalog):
        old.main()


if __name__ == "__main__":
    main()
