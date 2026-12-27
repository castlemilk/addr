import os
import re
import subprocess
import sys
from collections import Counter
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest

# Opt out before ONNX Runtime starts its uploader. The macOS worker can
# crash during shutdown, including in the separate training interpreter.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Some tests need the training packages, which are in an environment of their own, or research files that live on addr's
# own computer and that git ignores. Where one is missing the test is skipped and says which, as scripts/needs-data.mjs
# does for the Node tests. ADDR_REQUIRE_DATA=1 keeps it a failure. Nothing else is ever turned into a skip.
MAIN = REPO_ROOT / "scripts/ml/requirements-dev.txt"
TRAINING = REPO_ROOT / "scripts/ml/training/requirements-local.txt"
IMPORTED_AS = {"sklearn": "scikit-learn", "cv2": "opencv-python-headless", "PIL": "pillow"}
left_out = Counter()


def plain(name):
    return re.sub(r"[-_.]+", "-", name).lower()


@cache
def listed(file):
    """The packages a requirements file names, with those of the files it includes."""
    names = set()
    for line in file.read_text().splitlines():
        line = line.split("#")[0].strip()
        if line.startswith("-r "):
            names |= listed(file.parent / line[3:].strip())
        elif line:
            names.add(plain(re.match(r"[\w.-]+", line)[0]))
    return frozenset(names)


def installed(package):
    try:
        return bool(version(package))
    except PackageNotFoundError:
        return False


@cache
def git(*args):
    done = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, check=False)
    return done.returncode, done.stdout.strip()


def missing(error):
    """What this computer lacks, when that alone explains the error. None when the error is a fault."""
    while error is not None:
        if isinstance(error, ModuleNotFoundError) and error.name:
            module = error.name.split(".")[0]
            package = plain(IMPORTED_AS.get(module, module))
            if package in listed(TRAINING) - listed(MAIN) and not installed(package):
                return f"the training package {package} isn't installed here"
        elif isinstance(error, FileNotFoundError) and isinstance(error.filename, (str, os.PathLike)):
            path = Path(os.path.abspath(error.filename))
            if path.is_relative_to(REPO_ROOT) and not path.exists():
                name = path.relative_to(REPO_ROOT).as_posix()
                # Only this repo's own rules count, so a copy inside an ignored folder of another repo skips nothing.
                if git("rev-parse", "--show-toplevel") == (0, str(REPO_ROOT)) and \
                        not git("ls-files", "--", name)[1] and git("check-ignore", "-q", "--", name)[0] == 0:
                    return f"{name} isn't on this computer, and the repo doesn't hold it"
        # Only an error raised on purpose from another one ("raise ... from error") can stand for it.
        error = error.__cause__
    return None


def explain(report, call, path):
    if not report.failed or call.excinfo is None or os.environ.get("ADDR_REQUIRE_DATA") == "1":
        return
    reason = missing(call.excinfo.value)
    if reason:
        left_out[reason] += 1
        report.outcome = "skipped"
        report.longrepr = (str(path), 1, "Skipped: " + reason)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    explain(report, call, item.path)
    return report


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    report = yield
    call = getattr(report, "call", None)
    if call is not None:
        explain(report, call, getattr(collector, "path", ""))
    return report


def pytest_terminal_summary(terminalreporter):
    if not left_out:
        return
    packages = sum(n for reason, n in left_out.items() if reason.startswith("the training package"))
    files = left_out.total() - packages
    terminalreporter.write_line(
        f"Left out here: {packages} for training packages and {files} for files the repo doesn't hold (a test file counts once). "
        "Add -rs to see which, or set ADDR_REQUIRE_DATA=1 to fail on them.")
