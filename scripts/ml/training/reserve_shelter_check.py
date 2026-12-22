"""Use the next populated unused tiles at these sites for a second, one-time test."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from unittest.mock import patch

from . import collect_cover_options as data
from . import prepare_cover_roles as images
from . import reserve_cover_roofs as prev

NAME = "shelter"
OUT = prev.OUT / "layers"


@contextmanager
def active():
    with patch.multiple(prev, NAME=NAME, OUT=OUT), patch.object(data, "NAME", NAME):
        yield


def prepare():
    with active():
        prev.reserve()
        with ProcessPoolExecutor(3) as pool:
            print("profiles", sum(pool.map(images.collect, prev.jobs(NAME))), flush=True)
        data.collect(NAME)


if __name__ == "__main__":
    prepare()
