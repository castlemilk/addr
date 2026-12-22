"""Ask macOS to read ahead on large, fragmented indexes. Never parse or modify them.

Run as a short-lived helper. A direct open and close in the SQLite process
could release another reader's POSIX locks on the same file.
"""

import mmap
import os
import sys


def advise(path):
    with open(path, 'rb') as file:
        length = min(os.fstat(file.fileno()).st_size, 512 << 20)
        if length < 16 << 20:
            return
        with mmap.mmap(file.fileno(), length, access=mmap.ACCESS_READ) as pages:
            # One hint for the whole file can stop after the first window.
            step = 2 << 20
            for offset in range(0, length, step):
                pages.madvise(mmap.MADV_WILLNEED, offset, min(step, length - offset))


if __name__ == '__main__':
    for filename in sys.argv[1:]:
        try:
            advise(filename)
        except (AttributeError, OSError, ValueError):
            continue
