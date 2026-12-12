"""Bounded recovery for transient Windows locks during atomic file replacement."""

from __future__ import annotations

import os
import time


def atomic_replace(source: str | os.PathLike[str], destination: str | os.PathLike[str]) -> None:
    """Atomically replace a file, tolerating brief Windows reader/scanner locks.

    The caller must fully write, flush and close ``source`` first, normally in
    the destination directory. The destination is never removed to work around
    a lock: until ``os.replace`` succeeds the preceding file stays intact.

    Windows reports sharing locks as ERROR_ACCESS_DENIED (5),
    ERROR_SHARING_VIOLATION (32) or ERROR_LOCK_VIOLATION (33). Retry only those
    errors, at most six attempts with 0.1/0.2/0.4/0.8/1.6-second delays (3.1
    seconds total). A lasting permission/lock problem re-raises the final
    original error; other errors, including POSIX EACCES, fail immediately.
    The caller retains responsibility for cleaning up any leftover source.
    """
    delays = (0.1, 0.2, 0.4, 0.8, 1.6)
    for attempt in range(len(delays) + 1):
        try:
            os.replace(source, destination)
            return
        except OSError as error:
            if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == len(delays):
                raise
            time.sleep(delays[attempt])


__all__ = ["atomic_replace"]
