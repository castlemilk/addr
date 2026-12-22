"""Build, check and switch an independent local suburb release."""

import argparse
import datetime as dt
import os
from pathlib import Path

from . import geometry, release, sources
from .sources import BASE, ROOT, atomic, encode, now


def run(args):
    base = args.directory.resolve()
    folder = base / "sources"
    shorted = args.shorted.resolve()
    action = args.action
    if action == "verify":
        version = args.version or release.pointer(base).get("active")
        return version, release.verify(base, version)
    if action == "export":
        sources.export(shorted, folder, args.file)
    elif action == "prepare":
        sources.postcodes(folder, args.download)
        geometry.prepare(shorted, folder, args.download)
    elif action in ("activate", "rollback"):
        version = (
            release.pointer(base).get("previous")
            if action == "rollback"
            else args.version
        )
        return version, release.publish(base, version, action == "rollback")
    elif action in ("stage", "refresh"):
        sales = sources.transactions(args.transactions, args.approval)
        return release.build(
            base,
            shorted,
            args.register.resolve(),
            args.geo.resolve(),
            sales,
            action == "refresh",
        )
    return None, {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "export",
            "prepare",
            "stage",
            "refresh",
            "activate",
            "rollback",
            "verify",
        ),
    )
    parser.add_argument(
        "--directory", type=Path, default=Path(os.getenv("ADDR_SUBURBS_DIR", BASE))
    )
    parser.add_argument("--shorted", type=Path, default=ROOT.parent / "shorted.com.au")
    parser.add_argument("--geo", type=Path, default=ROOT / "data/australia_geo.db")
    parser.add_argument(
        "--register", type=Path, default=ROOT / "data/property-register"
    )
    parser.add_argument(
        "--file",
        type=Path,
        help="Read a local official.sql export instead of querying Shorted",
    )
    parser.add_argument("--transactions", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download three public ABS files in prepare",
    )
    parser.add_argument("--version")
    args = parser.parse_args()
    with release.writer(args.directory):
        started = dt.datetime.now(dt.timezone.utc)
        status = {"action": args.action, "success": False}
        try:
            version, manifest = run(args)
            status.update(
                success=True, version=version, coverage=manifest.get("coverage")
            )
            if version:
                print(
                    encode(
                        {
                            **status,
                            "active": release.pointer(args.directory).get("active"),
                            "createdAt": manifest["createdAt"],
                            "issues": manifest["issues"],
                        }
                    )
                )
        except Exception as error:
            status["error"] = type(error).__name__
            raise
        finally:
            status.update(
                at=now(),
                durationSeconds=(
                    dt.datetime.now(dt.timezone.utc) - started
                ).total_seconds(),
            )
            if args.action != "verify":
                atomic(args.directory / "last-refresh.json", encode(status).encode())
                with (args.directory / "history.jsonl").open("a") as log:
                    print(encode(status), file=log)


if __name__ == "__main__":
    main()
