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
import secrets
import stat
import tempfile
from collections.abc import Iterator


def part_path(path: str) -> str:
    """Return an unpredictable hidden sibling used while writing ``path``.

    The random token matters when the destination directory is writable by
    somebody else: a predictable ``.name.part.ext`` can be replaced with a
    symlink that the writer then truncates through.
    """
    folder = os.path.dirname(os.path.abspath(path)) or "."
    name = os.path.basename(path)
    root, ext = os.path.splitext(name)
    token = secrets.token_hex(8)
    return os.path.join(folder, f".{root}.{token}.part{ext}")


def _default_file_mode() -> int:
    """The mode a normal ``open(..., "w")`` would have produced."""
    mask = os.umask(0)
    os.umask(mask)
    return 0o666 & ~mask


def _apply_destination_mode(tmp: str, path: str) -> None:
    """Give the replacement the destination's mode, or the usual default.

    ``mkstemp`` deliberately creates the temporary as 0600.  Replacing an
    existing exported file should preserve its permissions; a new file should
    get the normal umask-derived mode rather than becoming unreadable to the
    rest of the user's tools.
    """
    try:
        info = os.lstat(path)
        mode = stat.S_IMODE(info.st_mode) if stat.S_ISREG(info.st_mode) \
            else _default_file_mode()
    except OSError:
        mode = _default_file_mode()
    os.chmod(tmp, mode)


def _fsync_file(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_directory(folder: str) -> None:
    """Best-effort directory sync so the rename survives a crash."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(folder, flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


@contextlib.contextmanager
def atomic_write(path: str) -> Iterator[str]:
    """Yield a private temporary path and replace ``path`` with it on success.

    ``tempfile.mkstemp`` creates the temporary with ``O_EXCL``, so a planted
    symlink or file can never be opened through.  The extension is preserved so
    format inference (Pillow, ffmpeg) still works.  Data is fsynced before the
    atomic rename and the directory afterwards (best effort).  The temporary is
    removed on any failure.
    """
    folder = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(folder, exist_ok=True)
    root, ext = os.path.splitext(os.path.basename(path))
    prefix = f".{root}." if root else "."
    fd, tmp = tempfile.mkstemp(
        dir=folder, prefix=prefix, suffix=f".part{ext}")
    os.close(fd)
    try:
        yield tmp
        _fsync_file(tmp)
        _apply_destination_mode(tmp, path)
        os.replace(tmp, path)
        _fsync_directory(folder)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def remove(path: str) -> None:
    """Delete ``path`` if it exists, ignoring permission/race errors."""
    try:
        if os.path.isfile(path):
            os.remove(path)
    except OSError:
        pass
