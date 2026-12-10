"""Nightscape recipes: keep an edit non-destructively on disk.

A recipe stores the frame lists, sky mask, stacking options, develop state and
export defaults.  The current format is JSON with a ``.nsp`` extension.  The
reader also accepts the older ``.mws.json`` sessions written by Milky Way
Stacker so nothing is lost when upgrading.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .config import APP_NAME, APP_VERSION, DevelopSettings, ExportSettings, StackSettings
from .mask import SkyMask

RECIPE_EXTENSION = ".nsp"
RECIPE_FILTER = (
    "Nightscape recipe (*.nsp *.mws.json *.json);;"
    "Nightscape recipe (*.nsp);;Legacy sessions (*.mws.json);;All files (*)"
)


class RecipeError(RuntimeError):
    pass


@dataclass
class Recipe:
    version: int = 2
    star_paths: list[str] = field(default_factory=list)
    dark_paths: list[str] = field(default_factory=list)
    flat_paths: list[str] = field(default_factory=list)
    bias_paths: list[str] = field(default_factory=list)
    base_index: int = -1
    output_path: str = ""
    mask: SkyMask = field(default_factory=SkyMask)
    stack: StackSettings = field(default_factory=StackSettings)
    develop: DevelopSettings = field(default_factory=DevelopSettings)
    export: ExportSettings = field(default_factory=ExportSettings)
    created: str = ""

    # ------------------------------------------------------------- serialize
    def to_dict(self) -> dict:
        return {
            "app": APP_NAME,
            "app_version": APP_VERSION,
            "version": self.version,
            "created": self.created or datetime.now(timezone.utc).isoformat(),
            "star_paths": list(self.star_paths),
            "dark_paths": list(self.dark_paths),
            "flat_paths": list(self.flat_paths),
            "bias_paths": list(self.bias_paths),
            "base_index": int(self.base_index),
            "output_path": self.output_path,
            "mask": self.mask.to_dict(),
            "stack": self.stack.to_dict(),
            "develop": self.develop.to_dict(),
            "export": self.export.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Recipe":
        if not isinstance(data, dict):
            raise RecipeError("This file does not contain a Nightscape recipe.")
        # v1 sessions stored the stack options under "settings".
        stack_data = data.get("stack")
        if stack_data is None:
            stack_data = data.get("settings")
        try:
            stack = StackSettings.from_dict(stack_data or {})
            develop = DevelopSettings.from_dict(data.get("develop"))
            export = ExportSettings.from_dict(data.get("export"))
            mask = SkyMask.from_dict(data.get("mask"))
        except Exception as exc:
            raise RecipeError(f"Could not read the recipe settings:\n{exc}") from exc
        try:
            base_index = int(data.get("base_index", -1))
        except (TypeError, ValueError):
            base_index = -1
        return cls(
            version=int(data.get("version", 1)),
            star_paths=[str(p) for p in data.get("star_paths", [])],
            dark_paths=[str(p) for p in data.get("dark_paths", [])],
            flat_paths=[str(p) for p in data.get("flat_paths", [])],
            bias_paths=[str(p) for p in data.get("bias_paths", [])],
            base_index=base_index,
            output_path=str(data.get("output_path", "")),
            mask=mask,
            stack=stack,
            develop=develop,
            export=export,
            created=str(data.get("created", "")),
        )

    # ------------------------------------------------------------------- io
    def save(self, path: str) -> str:
        low = path.lower()
        if not (low.endswith(RECIPE_EXTENSION) or low.endswith(".json")):
            path = path + RECIPE_EXTENSION
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        self.created = self.created or datetime.now(timezone.utc).isoformat()
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)
        return path

    @classmethod
    def load(cls, path: str) -> "Recipe":
        if not os.path.isfile(path):
            raise RecipeError(f"Recipe not found:\n{path}")
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise RecipeError(f"Could not open the recipe:\n{exc}") from exc
        return cls.from_dict(data)

    # --------------------------------------------------------------- helpers
    def missing_files(self) -> list[str]:
        out: list[str] = []
        for paths in (self.star_paths, self.dark_paths, self.flat_paths,
                      self.bias_paths):
            for path in paths:
                if not os.path.isfile(path):
                    out.append(path)
        return out

    def describe(self) -> str:
        bits = [f"{len(self.star_paths)} light frames"]
        if self.dark_paths:
            bits.append(f"{len(self.dark_paths)} darks")
        if self.flat_paths:
            bits.append(f"{len(self.flat_paths)} flats")
        if self.bias_paths:
            bits.append(f"{len(self.bias_paths)} bias")
        if self.stack.mode == "trails":
            bits.append("star trails")
        elif self.stack.mode == "milky":
            bits.append("milky way")
        else:
            bits.append("deep sky")
        if not self.develop.is_neutral():
            bits.append("developed")
        return " · ".join(bits)


def default_recipe_path(star_paths: list[str]) -> str:
    if star_paths:
        folder = os.path.dirname(star_paths[0])
        stem = os.path.splitext(os.path.basename(star_paths[0]))[0]
        return os.path.join(folder, f"{stem}{RECIPE_EXTENSION}")
    return os.path.join(os.path.expanduser("~"), f"nightscape{RECIPE_EXTENSION}")
