"""Export finished images, frame sequences and time-lapse videos.

The images handed to this module are already display-referred sRGB data in the
0..1 range.  ``save_image`` optionally re-encodes that data for linear
delivery, but never applies a tone curve of its own.

Video writing pipes raw ``rgb24`` frames to the system ``ffmpeg`` binary so the
application does not need any Python video dependency.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
import warnings
from collections.abc import Callable, Iterable
from itertools import chain
from typing import Any

import numpy as np
from PIL import Image, PngImagePlugin

from .config import COLOR_SPACES
from .fileio import atomic_write, part_path, remove as _remove
from .imageops import resize, tpdf_dither
from .tifftags import extra_tags

try:  # pragma: no cover - ImageCms is present in normal Pillow installs
    from PIL import ImageCms
except Exception:  # pragma: no cover
    ImageCms = None

try:
    import tifffile
except Exception:  # pragma: no cover - tifffile is a hard requirement in practice
    tifffile = None


ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]

_FORMAT_EXTENSIONS = {
    "tiff": ".tif",
    "tiff8": ".tif",
    "jpeg": ".jpg",
    "png": ".png",
    "fits": ".fits",
}

_IMAGE_SUFFIXES = {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".bmp",
                   ".fit", ".fits", ".fts"}

_CODECS = {
    "h264": ("libx264", ".mp4"),
    "hevc": ("libx265", ".mp4"),
    "prores": ("prores_ks", ".mov"),
}

_RESOLUTIONS = {"4k": 3840, "1080p": 1920, "720p": 1280}

_VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}


class ExportError(RuntimeError):
    """Raised when an export cannot be completed."""


# ------------------------------------------------------------------ helpers
def _known_format(fmt: str) -> str:
    fmt = (fmt or "").lower()
    if fmt not in _FORMAT_EXTENSIONS:
        raise ExportError(f"Unknown export format: {fmt!r}")
    return fmt


def _format_suffixes(fmt: str) -> set[str]:
    if fmt in ("tiff", "tiff8"):
        return {".tif", ".tiff"}
    if fmt == "jpeg":
        return {".jpg", ".jpeg"}
    if fmt == "fits":
        return {".fit", ".fits", ".fts"}
    return {".png"}


def ensure_extension(path: str, fmt: str) -> str:
    """Return ``path`` with the extension that belongs to ``fmt``.

    A recognised image extension that does not match the requested format is
    replaced.  Paths without an extension get one appended.
    """
    fmt = _known_format(fmt)
    suffix = _FORMAT_EXTENSIONS[fmt]
    root, current = os.path.splitext(path)
    low = current.lower()
    if low in _format_suffixes(fmt):
        return path
    if low in _IMAGE_SUFFIXES:
        return root + suffix
    return path + suffix


def _to_display_float(image: Any) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ExportError("An image must be an HxWx3 RGB array.")
    arr = arr[..., :3]
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) * (1.0 / 255.0)
    if arr.dtype == np.uint16:
        return arr.astype(np.float32) * (1.0 / 65535.0)
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.nan_to_num(
            arr.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=0.0
        )
        return np.clip(arr, 0.0, 1.0)
    raise ExportError(f"Unsupported image dtype: {arr.dtype}")


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)
    low = x / 12.92
    high = np.power((x + 0.055) / 1.055, 2.4)
    return np.where(x <= 0.04045, low, high).astype(np.float32)


def _encode_for_space(image: np.ndarray, space: str) -> np.ndarray:
    """Display sRGB 0..1 -> the requested output encoding."""
    if space not in COLOR_SPACES:
        raise ExportError(f"Unknown colour space: {space!r}")
    if space == "srgb":
        return np.clip(image, 0.0, 1.0)
    return _srgb_to_linear(image)


def _to_u8(image: np.ndarray) -> np.ndarray:
    return np.clip(image * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _to_u16(image: np.ndarray) -> np.ndarray:
    return np.clip(image * 65535.0 + 0.5, 0, 65535).astype(np.uint16)


def _srgb_icc_profile() -> bytes | None:
    """Return the sRGB ICC profile bytes, or ``None`` when unavailable."""
    if ImageCms is None:
        return None
    try:
        profile = ImageCms.ImageCmsProfile(
            ImageCms.createProfile("sRGB")
        ).tobytes()
        return profile or None
    except Exception:  # pragma: no cover - broken/old Pillow
        return None


def _make_parent(path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)


def _progress(progress: ProgressFn | None, frac: float, message: str) -> None:
    if progress is not None:
        progress(max(0.0, min(1.0, float(frac))), message)


# --------------------------------------------------------------- single file
def save_image(
    display: Any,
    path: str,
    fmt: str = "tiff",
    quality: int = 95,
    color_space: str = "srgb",
    metadata: str = "",
    resize_percent: int = 100,
    *,
    dither: bool = True,
    subsampling: int = 0,
) -> str:
    """Save one display-referred sRGB image and return the final path.

    8-bit outputs are triangular-PDF dithered by default before quantisation
    (``dither=False`` disables it).  16-bit TIFF output is never dithered.
    JPEGs use 4:4:4 chroma (``subsampling=0``), progressive encoding and an
    embedded sRGB ICC profile; the 16-bit TIFF and PNG paths embed it too when
    Pillow can create the profile.
    """
    fmt = _known_format(fmt)
    if color_space == "adobe":  # legacy recipes: the option was mislabelled
        color_space = "srgb"
    if color_space not in COLOR_SPACES:
        raise ExportError(f"Unknown colour space: {color_space!r}")
    if color_space == "linear" and fmt not in ("tiff", "fits"):
        raise ExportError(
            "Linear output needs 16-bit TIFF or FITS: 8-bit formats cannot "
            "hold a linear tone curve without posterising the sky."
        )

    image = _to_display_float(display)
    percent = float(resize_percent)
    if percent <= 0:
        raise ExportError("resize_percent must be greater than zero.")
    if abs(percent - 100.0) > 1e-9:
        width = max(1, int(round(image.shape[1] * percent / 100.0)))
        height = max(1, int(round(image.shape[0] * percent / 100.0)))
        image = resize(image, width, height, area=True)

    if fmt == "fits":
        # ``image`` is always display-referred sRGB, whatever colour space the
        # caller asked for, and FITS is expected to be scene-linear.  Decode
        # the transfer curve in both cases: writing the sRGB-encoded pixels as
        # if they were linear make the file ~2.2 stops too bright.
        from .fitsio import write_fits
        linear_image = _encode_for_space(image, "linear")
        return write_fits(
            ensure_extension(path, "fits"), linear_image, float32=True)

    encoded = _encode_for_space(image, color_space)
    # Tag sRGB output only; a linear file must not carry an sRGB profile that
    # would make colour-managed viewers undo the encoding.
    icc = _srgb_icc_profile() if color_space == "srgb" else None
    linear = color_space == "linear"
    path = ensure_extension(path, fmt)

    with atomic_write(path) as tmp:
        if fmt == "tiff":
            # 16-bit output keeps full precision: never dither before quantising.
            data = _to_u16(encoded)
            if tifffile is not None:
                tifffile.imwrite(
                    tmp,
                    np.ascontiguousarray(data),
                    photometric="rgb",
                    resolution=(300, 300),
                    description=metadata or None,
                    extratags=extra_tags(icc, linear),
                )
            else:  # pragma: no cover - fallback for a minimal install
                kwargs = {"icc_profile": icc} if icc is not None else {}
                Image.fromarray(data).save(
                    tmp, compression="tiff_deflate", **kwargs
                )
            return path

        dithered = tpdf_dither(encoded) if dither else np.clip(encoded, 0.0, 1.0)

        if fmt == "tiff8":
            data8 = np.ascontiguousarray(_to_u8(dithered))
            if tifffile is not None:
                tifffile.imwrite(
                    tmp,
                    data8,
                    photometric="rgb",
                    resolution=(300, 300),
                    compression="deflate",
                    description=metadata or None,
                    extratags=extra_tags(icc, False),
                )
            else:  # pragma: no cover - minimal install
                kwargs = {"icc_profile": icc} if icc is not None else {}
                Image.fromarray(data8).save(
                    tmp, compression="tiff_deflate", **kwargs
                )
            return path

        rgb8 = np.ascontiguousarray(_to_u8(dithered))
        image_out = Image.fromarray(rgb8)
        if fmt == "jpeg":
            exif = image_out.getexif()
            if metadata:
                exif[0x010E] = metadata  # ImageDescription
            kwargs = {"icc_profile": icc} if icc is not None else {}
            image_out.save(
                tmp,
                format="JPEG",
                quality=int(max(1, min(100, quality))),
                subsampling=int(max(0, min(2, subsampling))),
                progressive=True,
                exif=exif,
                dpi=(300, 300),
                **kwargs,
            )
            return path

        # PNG
        info = PngImagePlugin.PngInfo()
        if metadata:
            info.add_text("Description", metadata)
        kwargs = {"icc_profile": icc} if icc is not None else {}
        image_out.save(tmp, format="PNG", optimize=True, pnginfo=info, **kwargs)
        return path


# ----------------------------------------------------------------- sequence
def _sequence_fraction(index: int, total: int | None) -> float:
    if total:
        return min(1.0, index / float(total))
    return 1.0 - math.exp(-index / 25.0)


def _sequence_frames(folder: str, prefix: str, suffixes: set[str]) -> dict[int, str]:
    """Existing numbered frames of one export, keyed by index."""
    found: dict[int, str] = {}
    try:
        names = os.listdir(folder)
    except OSError:
        return found
    head = prefix + "_"
    for name in names:
        if not name.startswith(head):
            continue
        root, ext = os.path.splitext(name)
        if ext.lower() not in suffixes:
            continue
        digits = root[len(head):]
        if len(digits) == 5 and digits.isdigit():
            found[int(digits)] = os.path.join(folder, name)
    return found


def save_sequence(
    frames: Iterable[Any],
    folder: str,
    fmt: str = "tiff",
    prefix: str = "Nightscape",
    quality: int = 95,
    color_space: str = "srgb",
    metadata: str = "",
    resize_percent: int = 100,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
    *,
    overwrite: bool = True,
    log: Callable[[str], None] | None = None,
) -> list[str]:
    """Write numbered frames (``prefix_00001.ext``) into ``folder``.

    Frames are written atomically one by one, so cancelling leaves complete
    files, never a half-written frame.  Files left over from an earlier, longer
    export are *never deleted*: ``Nightscape_00001.tif`` is a generic name that
    another project's export can also use, so the folder is not proof of
    ownership.  Higher-numbered leftovers are reported through ``log`` (or a
    warning) instead; the returned list is the exact set of frames this run
    wrote, and the movie encoder consumes that list, so a stale file can never
    end up in a movie.
    """
    fmt = _known_format(fmt)
    if color_space == "adobe":  # legacy recipes
        color_space = "srgb"
    if color_space not in COLOR_SPACES:
        raise ExportError(f"Unknown colour space: {color_space!r}")
    if color_space == "linear" and fmt not in ("tiff", "fits"):
        raise ExportError(
            "Linear output needs 16-bit TIFF or FITS: 8-bit formats cannot "
            "hold a linear tone curve without posterising the sky."
        )
    os.makedirs(folder, exist_ok=True)
    suffixes = _format_suffixes(fmt)
    percent = int(max(1, min(400, int(resize_percent or 100))))

    existing = _sequence_frames(folder, prefix, suffixes)
    if existing and not overwrite:
        raise ExportError(
            f"{folder} already contains {len(existing)} {prefix} frames. "
            "Choose another folder or confirm replacing them."
        )

    try:
        total: int | None = len(frames)  # type: ignore[arg-type]
    except TypeError:
        total = None

    paths: list[str] = []
    _progress(progress, 0.0, "Exporting frames…")
    for index, frame in enumerate(frames, start=1):
        if cancel is not None and cancel():
            raise InterruptedError("Export cancelled.")
        target = os.path.join(folder, f"{prefix}_{index:05d}")
        paths.append(
            save_image(
                frame,
                target,
                fmt=fmt,
                quality=quality,
                color_space=color_space,
                metadata=metadata,
                resize_percent=percent,
            )
        )
        _progress(
            progress,
            _sequence_fraction(index, total),
            f"Saving frame {index}" + (f" of {total}" if total else ""),
        )

    # Report, but never delete, frames from an earlier, longer export.  A file
    # with this prefix is not necessarily ours (the prefix is generic), and
    # another project's ``Nightscape_00001.tif`` lives in exactly the same
    # place.  The caller gets the exact list it wrote, and the movie encoder
    # uses that list, so leftovers cannot leak into an exported movie.
    leftovers = sorted(
        path
        for index, path in _sequence_frames(folder, prefix, suffixes).items()
        if index > len(paths)
    )
    if leftovers:
        message = (
            f"{folder} still holds {len(leftovers)} {prefix} frame(s) numbered "
            f"above {len(paths)} from an earlier export; they were left in "
            "place."
        )
        if log is not None:
            log(message)
        else:
            warnings.warn(message, RuntimeWarning, stacklevel=2)

    _progress(progress, 1.0, f"Exported {len(paths)} frames.")
    return paths


# -------------------------------------------------------------------- video
# A Finder/Dock launch inherits launchd's minimal PATH, which has no Homebrew
# or MacPorts directory in it.  Probe the usual install locations directly so
# an installed ffmpeg is not reported missing.
_FFMPEG_LOCATIONS = (
    "/opt/homebrew/bin/ffmpeg",     # Homebrew (Apple silicon)
    "/usr/local/bin/ffmpeg",        # Homebrew (Intel)
    "/opt/local/bin/ffmpeg",        # MacPorts
)


def ffmpeg_path() -> str | None:
    """Return the path of an installed ffmpeg binary, if there is one."""
    found = shutil.which("ffmpeg")
    if found is not None:
        return found
    home = os.path.expanduser("~")
    candidates = chain(
        _FFMPEG_LOCATIONS,
        (os.path.join(home, sub, "ffmpeg")
         for sub in (".local/bin", "bin", "Applications/bin")),
    )
    for candidate in candidates:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def video_available() -> bool:
    return ffmpeg_path() is not None


def _video_path(path: str, codec: str) -> str:
    suffix = _CODECS[codec][1]
    root, current = os.path.splitext(path)
    if not current:
        return path + suffix
    if current.lower() in _VIDEO_SUFFIXES:
        return root + suffix
    return path + suffix


def _frame_to_u8(frame: Any) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ExportError("Every video frame must be an HxWx3 RGB array.")
    arr = arr[..., :3]
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
        data = np.clip(arr, 0.0, 1.0) * 255.0 + 0.5
    elif arr.dtype == np.uint16:
        data = arr.astype(np.float32) * (255.0 / 65535.0) + 0.5
    elif np.issubdtype(arr.dtype, np.integer):
        max_value = float(np.iinfo(arr.dtype).max)
        data = arr.astype(np.float32) * (255.0 / max_value) + 0.5
    else:
        raise ExportError(f"Unsupported video frame dtype: {arr.dtype}")
    return np.ascontiguousarray(np.clip(data, 0, 255).astype(np.uint8))


def _target_size(width: int, height: int, resolution: str, even: bool) -> tuple[int, int]:
    key = (resolution or "original").lower()
    if key not in ("original", *_RESOLUTIONS):
        raise ExportError(f"Unknown video resolution: {resolution!r}")
    scale = 1.0
    if key != "original":
        longest = max(width, height)
        if longest > 0:
            scale = min(1.0, _RESOLUTIONS[key] / float(longest))
    out_w = max(1, int(round(width * scale)))
    out_h = max(1, int(round(height * scale)))
    if even:
        out_w = max(2, out_w - out_w % 2)
        out_h = max(2, out_h - out_h % 2)
    return out_w, out_h


def _crf_for_quality(quality: int) -> int:
    """Map 1..100 onto CRF 51..12 (lower CRF = better)."""
    q = max(1, min(100, int(quality)))
    return int(round(51.0 - (q - 1) * (39.0 / 99.0)))


def _close_stdin(process: subprocess.Popen) -> None:
    if process.stdin is None:
        return
    try:
        process.stdin.close()
    except Exception:
        pass


def _read_stderr(process: subprocess.Popen,
                 stream: Any | None = None) -> str:
    """Read whatever the encoder logged to its stderr sink."""
    stream = stream if stream is not None else process.stderr
    if stream is None:
        return ""
    try:
        # The log file has to be rewound first; a pipe cannot seek.
        stream.seek(0)
    except Exception:
        pass
    try:
        return stream.read().decode("utf-8", "replace").strip()
    except Exception:
        return ""


def _terminate(process: subprocess.Popen,
               stream: Any | None = None) -> str:
    """Stop ffmpeg cleanly, wait for it, and return whatever it printed."""
    _close_stdin(process)
    if process.poll() is None:
        try:
            process.terminate()
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            try:
                process.wait(timeout=5)
            except Exception:
                pass
        except Exception:
            pass
    return _read_stderr(process, stream)


def _stop(process: subprocess.Popen, stream: Any | None, tmp: str) -> str:
    """Abort an encode: stop ffmpeg, drop the partial file, close the log."""
    error = _terminate(process, stream)
    _remove(tmp)
    if stream is not None:
        try:
            stream.close()
        except Exception:
            pass
    return error


def _read_still(path: str) -> np.ndarray:
    """Read one saved frame as an RGB array suitable for video."""
    suffix = os.path.splitext(path)[1].lower()
    if suffix in (".tif", ".tiff") and tifffile is not None:
        data = tifffile.imread(path)
        if data.ndim == 2:
            data = np.repeat(data[..., None], 3, axis=2)
        return data[..., :3]
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def encode_image_files(
    paths: list[str],
    path: str,
    fps: int = 30,
    codec: str = "h264",
    resolution: str = "original",
    quality: int = 95,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> str:
    """Encode an ordered list of already-written frames into a movie.

    The time-lapse stack writes each finished window to disk, so assembling the
    movie from those files lets a long sequence be interrupted and resumed
    without holding every frame in RAM.
    """
    paths = [str(p) for p in paths if str(p)]
    if not paths:
        raise ExportError("No frames to encode.")

    def frames() -> Iterable[np.ndarray]:
        for index, frame_path in enumerate(paths):
            if cancel is not None and cancel():
                raise InterruptedError("Export cancelled.")
            _progress(
                progress,
                _sequence_fraction(index, len(paths)) * 0.35,
                f"Reading frame {index + 1} of {len(paths)}",
            )
            yield _read_still(frame_path)

    # ``encode_video`` reports its own 0..1 progress for the encode half.
    def encode_progress(fraction: float, message: str) -> None:
        _progress(progress, 0.35 + 0.65 * max(0.0, min(1.0, fraction)),
                  message)

    return encode_video(
        frames(), path, fps=fps, codec=codec, resolution=resolution,
        quality=quality, progress=encode_progress, cancel=cancel,
    )


def encode_video(
    frames: Iterable[Any],
    path: str,
    fps: int = 30,
    codec: str = "h264",
    resolution: str = "original",
    quality: int = 95,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> str:
    """Encode RGB frames to a video with the system ffmpeg binary."""
    codec = (codec or "").lower()
    if codec not in _CODECS:
        raise ExportError(f"Unknown video codec: {codec!r}")
    executable = ffmpeg_path()
    if executable is None:
        raise ExportError(
            "ffmpeg was not found. Install ffmpeg (for example with "
            "`brew install ffmpeg`) to export videos."
        )
    if int(fps) <= 0:
        raise ExportError("fps must be greater than zero.")

    iterator = iter(frames)
    try:
        first = next(iterator)
    except StopIteration:
        raise ExportError("No frames to encode.") from None
    first8 = _frame_to_u8(first)

    try:
        total: int | None = len(frames)  # type: ignore[arg-type]
    except TypeError:
        total = None

    encoder, _ = _CODECS[codec]
    # Every delivery codec here needs even dimensions (ProRes 422 included).
    even = True
    width, height = _target_size(first8.shape[1], first8.shape[0], resolution, even)
    path = _video_path(path, codec)
    _make_parent(path)
    tmp = part_path(path)
    _remove(tmp)
    _progress(progress, 0.0, "Starting video encoder…")

    command = [
        executable,
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(int(fps)),
        "-i",
        "-",
        "-an",
        "-c:v",
        encoder,
    ]
    if codec == "prores":
        command += ["-profile:v", "3", "-pix_fmt", "yuv422p10le"]
    else:
        command += ["-crf", str(_crf_for_quality(quality))]
        command += ["-pix_fmt", "yuv420p", "-preset", "medium"]
        if codec == "hevc":
            command += ["-tag:v", "hvc1"]
    command += ["-movflags", "+faststart", tmp]

    # ffmpeg's diagnostics go to a temporary file, not a pipe.  A pipe nobody
    # drains fills its 64 KiB buffer and blocks the encoder in the middle of
    # the stream, and this loop only checks cancel between frames -- so a burst
    # of encoder warnings used to hang the export.  A regular file cannot fill
    # up, so the encode keeps streaming and the log is read after ``wait``.
    errfile = tempfile.TemporaryFile()
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=errfile,
        )
    except BaseException:
        errfile.close()
        _remove(tmp)
        raise

    done = 0
    try:
        for frame in chain((first,), iterator):
            if cancel is not None and cancel():
                raise InterruptedError("Export cancelled.")
            data = _frame_to_u8(frame)
            if data.shape[1] != width or data.shape[0] != height:
                data = _frame_to_u8(resize(data, width, height, area=True))
            process.stdin.write(data.tobytes())  # type: ignore[union-attr]
            done += 1
            _progress(
                progress,
                _sequence_fraction(done, total),
                f"Encoding frame {done}" + (f" of {total}" if total else ""),
            )
    except InterruptedError:
        _stop(process, errfile, tmp)
        raise
    except BrokenPipeError:
        error = _stop(process, errfile, tmp)
        raise ExportError(
            "ffmpeg stopped while encoding" + (f": {error}" if error else ".")
        ) from None
    except ExportError:
        _stop(process, errfile, tmp)
        raise
    except Exception:
        _stop(process, errfile, tmp)
        raise

    _close_stdin(process)
    code = process.wait()
    error = _read_stderr(process, errfile)
    errfile.close()
    if code != 0:
        _remove(tmp)
        detail = error or f"exit code {code}"
        raise ExportError(f"ffmpeg failed: {detail}")

    os.replace(tmp, path)
    _progress(progress, 1.0, "Video export complete.")
    return path
