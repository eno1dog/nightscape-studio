"""Nightscape recipes: keep an edit non-destructively on disk.

A recipe stores the frame lists, sky mask, stacking options, develop state and
export defaults.  The current format is JSON with a ``.nsp`` extension.  The
reader also accepts the older ``.mws.json`` sessions written by Milky Way
Stacker so nothing is lost when upgrading.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .config import APP_NAME, APP_VERSION, DevelopSettings, ExportSettings, StackSettings
from .fileio import atomic_write
from .mask import SkyMask

RECIPE_EXTENSION = ".nsp"
RECIPE_FILTER = (
    "Nightscape recipe (*.nsp *.mws.json *.json);;"
    "Nightscape recipe (*.nsp);;Legacy sessions (*.mws.json);;All files (*)"
)


class RecipeError(RuntimeError):
    pass


def _reject_non_finite(value, where: str = "recipe") -> None:
    """Reject NaN/Infinity anywhere in a decoded recipe.

    ``json`` accepts these non-standard tokens, and they later turn into
    confusing ``ValueError``/``OverflowError`` failures (or silently poison a
    setting).  Report the offending field instead.
    """
    if isinstance(value, float):
        if not math.isfinite(value):
            raise RecipeError(f"{where} contains a non-finite number.")
    elif isinstance(value, dict):
        for key, item in value.items():
            _reject_non_finite(item, f"{where}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_non_finite(item, f"{where}[{index}]")


def _path_list(data: dict, key: str) -> list[str]:
    """Read a frame-path field, accepting a single path or a list of paths."""
    value = data.get(key, [])
    if isinstance(value, str):
        return [value]
    if not isinstance(value, list):
        raise RecipeError(
            f'"{key}" must be a file path or a list of file paths.')
    paths: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise RecipeError(
                f'"{key}" must contain only file paths, not '
                f"{type(item).__name__}.")
        paths.append(item)
    return paths


def _int_field(data: dict, key: str, default: int) -> int:
    if key not in data:
        return default
    value = data[key]
    if value is None:
        raise RecipeError(f'"{key}" must be an integer, not null.')
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise RecipeError(f'"{key}" must be a whole number.')
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError as exc:
            raise RecipeError(f'"{key}" must be an integer.') from exc
    raise RecipeError(f'"{key}" must be an integer.')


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
        _reject_non_finite(data)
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
            version = _int_field(data, "version", 1)
            base_index = _int_field(data, "base_index", -1)
            star_paths = _path_list(data, "star_paths")
            dark_paths = _path_list(data, "dark_paths")
            flat_paths = _path_list(data, "flat_paths")
            bias_paths = _path_list(data, "bias_paths")
            output = data.get("output_path", "")
            if output is None:
                output = ""
            elif not isinstance(output, str):
                raise RecipeError('"output_path" must be a file path.')
            created = data.get("created", "")
            if created is None:
                created = ""
            elif not isinstance(created, str):
                raise RecipeError('"created" must be a timestamp string.')
        except RecipeError:
            raise
        except Exception as exc:
            raise RecipeError(f"Could not read the recipe:\n{exc}") from exc
        return cls(
            version=version,
            star_paths=star_paths,
            dark_paths=dark_paths,
            flat_paths=flat_paths,
            bias_paths=bias_paths,
            base_index=base_index,
            output_path=output,
            mask=mask,
            stack=stack,
            develop=develop,
            export=export,
            created=created,
        )

    # ------------------------------------------------------------------- io
    def save(self, path: str) -> str:
        low = path.lower()
        if not (low.endswith(RECIPE_EXTENSION) or low.endswith(".json")):
            path = path + RECIPE_EXTENSION
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        self.created = self.created or datetime.now(timezone.utc).isoformat()
        payload = self.to_dict()
        with atomic_write(path) as tmp:
            try:
                with open(tmp, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, indent=2, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise RecipeError(
                    f"Could not save the recipe:\n{exc}") from exc
        return path

    @classmethod
    def load(cls, path: str) -> "Recipe":
        if not os.path.isfile(path):
            raise RecipeError(f"Recipe not found:\n{path}")
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError, RecursionError) as exc:
            raise RecipeError(f"Could not open the recipe:\n{path}\n\n{exc}") from exc
        try:
            return cls.from_dict(data)
        except RecipeError as exc:
            raise RecipeError(f"Could not read the recipe:\n{path}\n\n{exc}") from exc
        except Exception as exc:  # never let a corrupt file escape raw
            raise RecipeError(
                f"Could not read the recipe:\n{path}\n\n{exc}") from exc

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
