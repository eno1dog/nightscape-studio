"""Sky-region masks: boundary line, gradient band, or painted irregular mask."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field

import numpy as np

try:  # optional fast resize
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from PIL import Image


def _resize(arr: np.ndarray, w: int, h: int, nearest: bool = False) -> np.ndarray:
    if arr.shape[1] == w and arr.shape[0] == h:
        return arr
    if cv2 is not None:
        interp = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
        if arr.ndim == 2:
            return cv2.resize(arr, (w, h), interpolation=interp)
        return cv2.resize(arr, (w, h), interpolation=interp)
    im = Image.fromarray(arr)
    im = im.resize((w, h), Image.NEAREST if nearest else Image.BILINEAR)
    return np.asarray(im)


@dataclass
class SkyMask:
    """A sky selection.

    ``kind`` is one of ``all``, ``boundary``, ``gradient`` or ``irregular``.
    ``line`` and ``gradient`` are fractions of the image height (0 = top).
    ``small`` is a uint8 mask (255 = sky) at preview resolution for irregular.
    """

    kind: str = "all"
    line: float = 0.62
    gradient: float = 0.0
    small: np.ndarray | None = None

    # ------------------------------------------------------------------ alpha
    def alpha(self, height: int, width: int, dtype=np.float32) -> np.ndarray:
        """Return a 0..1 sky weight map at the requested size."""
        if self.kind == "all" or self.kind is None:
            return np.ones((height, width), dtype=dtype)

        if self.kind in ("boundary", "gradient"):
            ys = np.arange(height, dtype=np.float32)[:, None]
            line_y = float(np.clip(self.line, 0.0, 1.0)) * height
            grad_h = max(0.0, float(self.gradient)) * height
            if grad_h <= 0.5:
                a = (ys < line_y).astype(np.float32)
            else:
                a = np.clip((line_y + grad_h - ys) / grad_h, 0.0, 1.0)
            a = np.broadcast_to(a, (height, width)).astype(dtype, copy=False)
            return a

        if self.kind == "irregular" and self.small is not None:
            small = self.small
            if small.ndim == 3:
                small = small[..., 0]
            a = _resize(small.astype(np.float32), width, height)
            return np.clip(a / 255.0, 0.0, 1.0).astype(dtype, copy=False)

        return np.ones((height, width), dtype=dtype)

    # ------------------------------------------------------------------ utils
    def is_all(self) -> bool:
        return self.kind in (None, "all")

    def copy(self) -> "SkyMask":
        return SkyMask(
            kind=self.kind,
            line=self.line,
            gradient=self.gradient,
            small=None if self.small is None else self.small.copy(),
        )

    def label(self) -> str:
        if self.is_all():
            return "All sky"
        if self.kind == "boundary":
            return f"Line at {self.line * 100:.0f}% height"
        if self.kind == "gradient":
            return f"Line {self.line * 100:.0f}% + {self.gradient * 100:.0f}% gradient"
        if self.kind == "irregular":
            pct = 0.0
            if self.small is not None:
                pct = 100.0 * float(np.count_nonzero(self.small > 127)) / self.small.size
            return f"Brush mask ({pct:.0f}% sky)"
        return "All sky"

    # ------------------------------------------------------------- serializing
    def to_dict(self) -> dict:
        data: dict = {
            "kind": self.kind,
            "line": float(self.line),
            "gradient": float(self.gradient),
        }
        if self.small is not None:
            im = Image.fromarray(self.small)
            buf = io.BytesIO()
            im.save(buf, format="PNG", optimize=True)
            data["small_png"] = base64.b64encode(buf.getvalue()).decode("ascii")
        return data

    @classmethod
    def from_dict(cls, data: dict | None) -> "SkyMask":
        if not data:
            return cls()
        mask = cls(
            kind=data.get("kind", "all"),
            line=float(data.get("line", 0.62)),
            gradient=float(data.get("gradient", 0.0)),
        )
        png = data.get("small_png")
        if png:
            try:
                raw = base64.b64decode(png)
                mask.small = np.array(Image.open(io.BytesIO(raw)).convert("L"))
            except Exception:
                mask.small = None
        return mask


@dataclass
class SessionState:
    star_paths: list[str] = field(default_factory=list)
    dark_paths: list[str] = field(default_factory=list)
    flat_paths: list[str] = field(default_factory=list)
    bias_paths: list[str] = field(default_factory=list)
    base_index: int = -1
    output_path: str = ""
    mask: SkyMask = field(default_factory=SkyMask)
    settings: dict = field(default_factory=dict)

    def to_json_dict(self) -> dict:
        return {
            "version": 1,
            "star_paths": self.star_paths,
            "dark_paths": self.dark_paths,
            "flat_paths": self.flat_paths,
            "bias_paths": self.bias_paths,
            "base_index": self.base_index,
            "output_path": self.output_path,
            "mask": self.mask.to_dict(),
            "settings": self.settings,
        }

    @classmethod
    def from_json_dict(cls, data: dict) -> "SessionState":
        return cls(
            star_paths=list(data.get("star_paths", [])),
            dark_paths=list(data.get("dark_paths", [])),
            flat_paths=list(data.get("flat_paths", [])),
            bias_paths=list(data.get("bias_paths", [])),
            base_index=int(data.get("base_index", -1)),
            output_path=str(data.get("output_path", "")),
            mask=SkyMask.from_dict(data.get("mask")),
            settings=dict(data.get("settings", {})),
        )
