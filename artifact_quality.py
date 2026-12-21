"""Bounded raster decoding and objective empty-image checks, without model calls."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

CONTENT_ISSUE_PREFIX = "artifact_content_invalid: "
RASTER_TYPES = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}
RASTER_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass(frozen=True)
class RasterCheck:
    valid: bool
    reason: str = ""
    width: int | None = None
    height: int | None = None
    format: str = ""


def is_raster(filename: str, media_type: str = "") -> bool:
    return Path(filename).suffix.lower() in RASTER_SUFFIXES or media_type in RASTER_TYPES


def inspect_raster(
    path: Path, *, media_type: str = "", max_pixels: int | None = 16_000_000, max_bytes: int | None = 16 * 1024**2
) -> RasterCheck:
    """Check every pixel of a static image, compositing transparency onto white.

    Uniform or fully transparent rasters are empty deliverables. This does not
    assess scientific correctness or reject sparse plots using a density cutoff.
    Callers run decoding in a thread; originals are never rewritten.
    """
    width = height = None
    image_format = ""
    try:
        if max_bytes is not None and path.stat().st_size > max_bytes:
            return RasterCheck(False, "image_file_exceeds_limit")
        with Image.open(path, formats=list(RASTER_TYPES.values())) as image:
            width, height = image.size
            image_format = image.format or ""
            if max_pixels is not None and width * height > max_pixels:
                return RasterCheck(False, "image_pixels_exceed_limit", width, height, image_format)
            if RASTER_TYPES.get(media_type, image_format) != image_format:
                return RasterCheck(False, "image_format_mismatch", width, height, image_format)
            if getattr(image, "n_frames", 1) != 1:
                return RasterCheck(False, "animated_image_requires_explicit_preview", width, height, image_format)
            image.verify()
        with Image.open(path, formats=list(RASTER_TYPES.values())) as image:
            image.load()
            rgba = image.convert("RGBA")
            try:
                alpha = rgba.getchannel("A")
                try:
                    if alpha.getextrema()[1] == 0:
                        return RasterCheck(False, "fully_transparent_image", width, height, image_format)
                    visible = Image.new("RGB", image.size, "white")
                    try:
                        visible.paste(rgba, mask=alpha)
                        if all(low == high for low, high in visible.getextrema()):
                            return RasterCheck(False, "uniform_image", width, height, image_format)
                    finally:
                        visible.close()
                finally:
                    alpha.close()
            finally:
                rgba.close()
        return RasterCheck(True, width=width, height=height, format=image_format)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        return RasterCheck(False, f"image_decode_failed:{type(error).__name__}", width, height, image_format)


def content_issues(artifact) -> tuple[str, ...]:
    return tuple(note for note in getattr(artifact, "notes", ()) if note.startswith(CONTENT_ISSUE_PREFIX))
