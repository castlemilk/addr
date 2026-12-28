"""A scene's review.lock, shared with the app (src/lib/save-lock.ts) and internal/annotation/push.

Whoever makes the folder may write review.json. A save holds it for a moment and the app keeps touching its own, so one that
hasn't been touched for LEFT_SECONDS was left by a program that stopped halfway, and is cleared.
"""
import os
import shutil
import time
import uuid
from pathlib import Path

LEFT_SECONDS = 15*60


class Locked(Exception):
    """Another save has the scene, or took it while this one was asleep. Nothing was written."""


def _age(folder):
    try:
        return time.time()-Path(folder).stat().st_mtime
    except FileNotFoundError:
        return None


def saving(folder):
    """Whether a save is running in this scene folder. A lock that was left behind isn't one."""
    age = _age(Path(folder)/'review.lock')
    return age is not None and age < LEFT_SECONDS


class ReviewLock:
    """Takes the scene's lock, or raises Locked. Call `check` right before replacing a file: it raises Locked when this program
    slept so long that its lock was cleared, so it never writes over the save that came after. Always `release`."""

    def __init__(self, folder):
        self.path = Path(folder)/'review.lock'
        for last in (False, True):
            try:
                self.path.mkdir()
                break
            except FileExistsError:
                if last or saving(folder):
                    raise Locked(f'{self.path} is held by another save') from None
            # Moving it is one step, so only one program can clear it. Another may have cleared it and started since.
            old = self.path.with_name(f'review.lock.{uuid.uuid4()}')
            try:
                self.path.rename(old)
            except FileNotFoundError:
                continue
            if (_age(old) or 0) < LEFT_SECONDS:
                old.rename(self.path)
                continue
            shutil.rmtree(old)
        # Held open, so no later lock can be mistaken for this one.
        self._held = os.open(self.path, os.O_RDONLY)

    def _mine(self):
        try:
            return self.path.stat().st_ino == os.fstat(self._held).st_ino
        except FileNotFoundError:
            return False

    def check(self):
        if not self._mine():
            raise Locked(f'{self.path} was cleared while this save was stopped; nothing written')

    def release(self):
        if self._mine():
            shutil.rmtree(self.path)
        os.close(self._held)
