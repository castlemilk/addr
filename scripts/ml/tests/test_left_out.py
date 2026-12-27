"""The rule in conftest.py that skips what this computer can't run. It must never hide a fault."""
import os
import subprocess
import sys

import pytest
from scripts.ml.tests import conftest as rule

IGNORED = rule.REPO_ROOT / "scripts/ml/data/fold-model/no-such-research-file.json"


def raised(action):
    with pytest.raises(BaseException) as caught:  # noqa: B017, PT011 - the rule reads whatever was raised
        action()
    return caught.value


def wrapped(cause):
    def action():
        raise ValueError("the model is unavailable") from cause
    return raised(action)


def test_a_training_package_is_named_only_when_it_is_really_missing(monkeypatch):
    monkeypatch.setattr(rule, "installed", lambda package: False)
    assert "scikit-learn" in rule.missing(ModuleNotFoundError("No module named 'sklearn'", name="sklearn.ensemble"))
    assert "torch" in rule.missing(ModuleNotFoundError("No module named 'torch'", name="torch"))
    monkeypatch.setattr(rule, "installed", lambda package: True)
    assert rule.missing(ModuleNotFoundError("No module named 'torch.typo'", name="torch.typo")) is None


@pytest.mark.parametrize("module", ["scripts.ml.no_such_module", "numpy", "PIL", "cv2", "no_such_package"])
def test_any_other_missing_module_stays_a_failure(module, monkeypatch):
    monkeypatch.setattr(rule, "installed", lambda package: False)
    assert rule.missing(ModuleNotFoundError(f"No module named {module!r}", name=module)) is None


def test_a_missing_file_that_git_ignores_is_named(monkeypatch):
    monkeypatch.chdir(rule.REPO_ROOT)
    name = IGNORED.relative_to(rule.REPO_ROOT).as_posix()
    assert name in rule.missing(raised(IGNORED.read_bytes))
    assert name in rule.missing(raised(lambda: open(name)))  # noqa: SIM115, PTH123 - a relative path, as open() reports it
    assert name in rule.missing(wrapped(raised(IGNORED.read_bytes)))


def test_every_other_missing_file_stays_a_failure(tmp_path, monkeypatch):
    # Not ignored: somebody forgot to add it.
    assert rule.missing(raised((rule.REPO_ROOT / "scripts/ml/no-such-file.json").read_bytes)) is None
    # In an ignored folder, but git holds it, so losing it is a fault.
    kept = "docs/mooroolbark-residential/reviewed-land-use.json"
    assert rule.git("ls-files", "--", kept)[1] == kept
    lost = FileNotFoundError(2, "No such file or directory", str(rule.REPO_ROOT / kept))
    monkeypatch.setattr(rule.Path, "exists", lambda self: False)
    assert rule.missing(lost) is None
    monkeypatch.undo()
    assert rule.missing(raised((tmp_path / "output.json").read_bytes)) is None
    assert rule.missing(FileNotFoundError("nothing was found")) is None
    # Here already: something else is wrong.
    monkeypatch.setattr(rule.Path, "exists", lambda self: True)
    assert rule.missing(raised(IGNORED.read_bytes)) is None


def test_an_error_met_while_handling_a_missing_file_stays_a_failure():
    def action():
        try:
            IGNORED.read_bytes()
        except FileNotFoundError:
            return {}["fault"]
    assert rule.missing(raised(action)) is None
    assert rule.missing(AssertionError()) is None


@pytest.mark.parametrize("strict", [False, True])
def test_the_run_reports_them(tmp_path, strict):
    (tmp_path / "test_reads.py").write_text(f"from pathlib import Path\ndef test_file(): Path({str(IGNORED)!r}).read_bytes()\n"
                                            "def test_fault(): assert 1 == 2\ndef test_fine(): pass\n")
    (tmp_path / "test_loads.py").write_text(f"open({str(IGNORED)!r})\ndef test_never(): pass\n")
    (tmp_path / "test_broken.py").write_text("import no_such_package\n")
    env = {**os.environ, "PYTHONPATH": str(rule.REPO_ROOT), "ADDR_REQUIRE_DATA": "1" if strict else ""}
    done = subprocess.run([sys.executable, "-m", "pytest", "-p", "scripts.ml.tests.conftest", "-p", "no:cacheprovider", "-q", "-rs",
                           "--continue-on-collection-errors", "--rootdir", str(tmp_path), str(tmp_path)],
                          cwd=rule.REPO_ROOT, env=env, capture_output=True, text=True, check=False)
    last = done.stdout.strip().splitlines()[-1]
    assert done.returncode == 1
    if strict:
        assert "2 failed, 1 passed, 2 errors" in last
    else:
        assert "1 failed, 1 passed, 2 skipped, 1 error" in last
        assert f"{IGNORED.name} isn't on this computer" in done.stdout
        assert "0 for training packages and 2 for files" in done.stdout
