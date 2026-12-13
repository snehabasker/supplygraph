"""Staged publish of the DuckDB warehouse: change a copy, then swap it in atomically.

The API opens the warehouse read-only on every request. A process writing the file in place
holds DuckDB's write lock, and readers fail until it finishes. So anything that changes a
*served* warehouse (the nightly CronJob, the in-cluster `resolve` worker) works like this:

1. remember the warehouse's fingerprint and copy it to a staging file next to it;
2. change the staging copy (readers keep using the old file);
3. under the publish lock, check the fingerprint again and `os.replace` the copy into place.

If something else published in between (the nightly pipeline, another worker), step 3 raises
`StalePublish` instead of overwriting newer data with a change made to older data. The worker
retries it, so the job re-runs on the new warehouse. Every step is idempotent, so this is safe.

The lock is `flock(2)` on `<warehouse>.publish.lock`, the same lock the CronJob's shell script
takes with `flock(1)` (deploy/helm/.../pipeline-script.yaml). It is released by the kernel when
the holder dies, so a killed pod never leaves the warehouse locked. See docs/adr/0022.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

log = logging.getLogger(__name__)

STAGING_INFIX = ".staging-"
# Staging files older than this were left by a killed process: no job runs this long
# (worker.py: task_time_limit is 35 minutes).
STALE_STAGING_SECONDS = 2 * 3600


class StalePublish(RuntimeError):
    """The warehouse changed while a staged copy was being modified. Transient: retry."""


class PublishBusy(RuntimeError):
    """Another process held the publish lock for too long. Transient: retry."""


def lock_path(target: Path) -> Path:
    return target.with_name(target.name + ".publish.lock")


def fingerprint(path: Path) -> tuple[int, int, int] | None:
    """Changes whenever the file is replaced or rewritten; None if it does not exist."""
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return st.st_ino, st.st_size, st.st_mtime_ns


def _try_lock(fd: int) -> bool:
    try:
        import fcntl
    except ImportError:  # Windows: lock the first byte instead
        import msvcrt

        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


@contextmanager
def publish_lock(target: Path, timeout: float = 120.0, poll: float = 0.2) -> Iterator[None]:
    """Hold the publish lock of `target`. Raises PublishBusy after `timeout` seconds."""
    path = lock_path(target)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o664)
    try:
        deadline = time.monotonic() + timeout
        while not _try_lock(fd):
            if time.monotonic() >= deadline:
                raise PublishBusy(f"{path} held for more than {timeout:.0f}s")
            time.sleep(poll)
        yield  # closing the descriptor releases the lock
    finally:
        os.close(fd)


def sweep_stale_staging(target: Path, older_than: float = STALE_STAGING_SECONDS) -> list[Path]:
    """Delete staging copies left behind by killed processes."""
    removed = []
    cutoff = time.time() - older_than
    for p in target.parent.glob(target.name + STAGING_INFIX + "*"):
        try:
            if p.stat().st_mtime < cutoff:
                p.unlink()
                removed.append(p)
        except FileNotFoundError:
            pass
    if removed:
        log.warning("removed %d stale staging file(s): %s", len(removed),
                    ", ".join(p.name for p in removed))
    return removed


@contextmanager
def staged(target: Path, lock_timeout: float = 120.0) -> Iterator[Path]:
    """Yield a private copy of `target` to modify; publish it when the block exits cleanly.

    The caller must close its connections to the copy before the block ends. On an
    exception, or a `StalePublish` / `PublishBusy`, the copy is deleted and `target` is
    untouched.
    """
    if not target.exists():
        raise FileNotFoundError(f"no warehouse to stage at {target}")
    sweep_stale_staging(target)
    stage = target.with_name(f"{target.name}{STAGING_INFIX}{os.getpid()}-{time.time_ns()}")
    before = fingerprint(target)
    shutil.copyfile(target, stage)
    try:
        yield stage
        with publish_lock(target, timeout=lock_timeout):
            if fingerprint(target) != before:
                raise StalePublish(f"{target} was replaced while this job ran; retry on the "
                                   "new version")
            os.replace(stage, target)
        log.info("published %s", target)
    finally:
        for leftover in (stage, stage.with_name(stage.name + ".wal")):
            leftover.unlink(missing_ok=True)
