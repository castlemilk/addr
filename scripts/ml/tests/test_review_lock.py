import os
import time

import pytest

from scripts.ml.review_lock import LEFT_SECONDS, Locked, ReviewLock, saving


def old(lock, seconds):
    os.utime(lock, (time.time()-seconds,)*2)


def test_one_save_at_a_time(tmp_path):
    first = ReviewLock(tmp_path)
    assert saving(tmp_path)
    with pytest.raises(Locked):
        ReviewLock(tmp_path)
    first.check()
    first.release()
    assert list(tmp_path.iterdir()) == []


def test_a_cut_off_save_is_cleared_and_a_running_one_is_not(tmp_path):
    lock = tmp_path/'review.lock'
    lock.mkdir()
    old(lock, LEFT_SECONDS-60)
    with pytest.raises(Locked):
        ReviewLock(tmp_path)
    old(lock, LEFT_SECONDS+60)
    assert not saving(tmp_path)
    ReviewLock(tmp_path).release()
    assert list(tmp_path.iterdir()) == []


def test_a_save_that_lost_its_lock_stops_before_writing(tmp_path):
    slept = ReviewLock(tmp_path)
    old(tmp_path/'review.lock', LEFT_SECONDS+60)
    after = ReviewLock(tmp_path)
    with pytest.raises(Locked):
        slept.check()
    slept.release()
    after.check()
    after.release()
    assert list(tmp_path.iterdir()) == []
