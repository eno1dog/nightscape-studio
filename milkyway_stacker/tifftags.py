"""TIFF tags shared by the result and export writers."""

from __future__ import annotations

import numpy as np

# Identity transfer table (stored code -> linear light), i.e. "no tone curve".
# TIFF tag 301 holds 3 * 2**BitsPerSample SHORTs: all red entries, then all
# green, then all blue.  An interleaved table writes the wrong samples into
# each channel, so the three ramps are tiled, not repeated.


def linear_transfer(bits: int = 16) -> np.ndarray:
    levels = 1 << int(bits)
    return np.tile(np.arange(levels, dtype=np.uint16), 3)


def extra_tags(icc: bytes | None, linear: bool,
               bits: int = 16) -> list[tuple] | None:
    """Build ``tifffile`` ``extratags`` for an sRGB or linear image."""
    tags: list[tuple] = []
    if icc is not None:
        tags.append((34675, "B", len(icc), icc, True))
    if linear:
        table = linear_transfer(bits)
        tags.append((301, "H", int(table.size), table, True))
    return tags or None
