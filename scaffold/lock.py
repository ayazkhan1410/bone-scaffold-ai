"""A lock that stops two runs from changing the same files at once."""

import os
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def only_one(name: str, message: str):
    """Hold the named lock, or exit with the message if another run has it.

    The operating system frees the lock when the program ends, even after a
    crash, so a stale lock can never block the next run.
    """
    with open(Path.home() / f".bone_scaffold_{name}.lock", "a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(message) from None
        yield
