"""Exercise failure and recovery using two real releases in a disposable directory."""

import os
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path

from .release import file_for, pointer, validate, verify
from .sources import BASE, check, digest, parse


def main():
    installed = Path(os.getenv("ADDR_SUBURBS_DIR", BASE)).resolve()
    active = pointer(installed)["active"]
    candidate = sys.argv[1] if len(sys.argv) > 1 else pointer(installed).get("previous")
    check(
        candidate and active != candidate, "Provide the hash of a second staged release"
    )
    prev = verify(installed, active)
    verify(installed, candidate)
    with tempfile.TemporaryDirectory(dir=installed) as temp:
        trial = Path(temp)
        (trial / "releases").mkdir()
        for version in (active, candidate):
            source = file_for(installed, version)
            os.link(source, file_for(trial, version))

        def run(*args, ok=True):
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.suburbs",
                    "--directory",
                    str(trial),
                    *args,
                ],
                capture_output=True,
                check=False,
                timeout=120,
            )
            check(
                (proc.returncode == 0) == ok,
                "Refresh verification failed for " + args[0],
            )
            status = parse((trial / "last-refresh.json").read_bytes())
            check(
                status["success"] == ok and status["action"] == args[0],
                "Incorrect refresh event",
            )

        run("activate", "--version", active)
        bad = trial / "bad.jsonl"
        bad.write_text('{"source":"unexpected"}\n')
        run("export", "--file", str(bad), ok=False)
        check(
            not (trial / "sources/official.jsonl").exists(),
            "Failed export persisted data",
        )
        run("refresh", ok=False)  # the disposable directory has no staged boundaries
        invalid = "0" * 64
        file_for(trial, invalid).write_bytes(b"truncated")
        run("activate", "--version", invalid, ok=False)
        check(pointer(trial)["active"] == active, "Failed job changed active data")
        run("activate", "--version", candidate)
        check(
            pointer(trial)["active"] == candidate
            and pointer(trial)["previous"] == active,
            "Wrong activation",
        )
        run("rollback")
        check(
            pointer(trial)["active"] == active
            and pointer(trial)["previous"] == candidate,
            "Wrong rollback",
        )
        with closing(
            sqlite3.connect(file_for(trial, candidate).as_uri() + "?mode=ro", uri=True)
        ) as db:
            try:
                validate(db, prev | {"marketRows": 2 * prev["marketRows"]})
            except ValueError as err:
                check(
                    "regression" in str(err),
                    "Unexpected error during coverage validation",
                )
            else:
                raise AssertionError("Accepted a market coverage regression")
        check(
            len((trial / "history.jsonl").read_text().splitlines()) == 6,
            "Missing refresh history",
        )
    check(
        pointer(installed)["active"] == active
        and digest(file_for(installed, active)) == active,
        "Concurrent change in installed releases",
    )
    print(
        "Verified bad import, failed refresh, digest rejection, regression checks, switch, rollback and monitoring."
    )


if __name__ == "__main__":
    main()
