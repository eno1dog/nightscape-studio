"""Small file-system helpers shared by the export paths.

Every writer in this package uses :func:`atomic_write`: bytes are written to a
hidden temporary file in the destination directory and moved into place with
``os.replace`` only after the writer succeeded.  A cancelled export, a full
disk or a dead encoder therefore cannot truncate or delete a file that was
already there.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator


def part_path(path: str) -> str:
    """Return the hidden sibling used while writing ``path``."""
    folder = os.path.dirname(os.path.abspath(path)) or "."
    name = os.path.basename(path)
    root, ext = os.path.splitext(name)
    return os.path.join(folder, f".{root}.part{ext}")


@contextlib.contextmanager
def atomic_write(path: str) -> Iterator[str]:
    """Yield a temporary path and replace ``path`` with it on success.

    The extension is preserved so format inference (Pillow, ffmpeg) still
    works.  The temporary file is removed on any failure.
    """
    folder = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(folder, exist_ok=True)
    tmp = part_path(path)
    remove(tmp)
    try:
        yield tmp
        os.replace(tmp, path)
    except BaseException:
        remove(tmp)
        raise


def remove(path: str) -> None:
    """Delete ``path`` if it exists, ignoring permission/race errors."""
    try:
        if os.path.isfile(path):
            os.remove(path)
    except OSError:
        pass
