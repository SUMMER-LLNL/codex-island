# Copyright (c) 2026, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# SPDX-License-Identifier: Apache-2.0

"""Images the agent views or generates: read them, and show them inline in a terminal.

Terminals that speak iTerm2's inline image protocol (iTerm2, WezTerm, and xterm.js with its
image addon) draw an image sent as an ``OSC 1337 ; File=...`` escape where the cursor is. A
thumbnail is sent rather than the image itself, so a session's terminal output stays small.
"""

from __future__ import annotations

import base64
import io
import mimetypes
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Largest image read from the agent's workspace or a generation result, in bytes.
MAX_IMAGE_BYTES = 5 * 1024 * 1024

#: Largest image decoded for a thumbnail, in pixels (about 160 MB as RGBA); larger images
#: get no thumbnail. Image files are compressed, so MAX_IMAGE_BYTES alone does not bound it.
MAX_THUMBNAIL_SOURCE_PIXELS = 40_000_000

#: Largest thumbnail, in pixels and in encoded bytes.
THUMBNAIL_WIDTH = 640
THUMBNAIL_HEIGHT = 320
THUMBNAIL_BYTES = 256 * 1024

#: Codex item types that carry an image.
IMAGE_ITEM_TYPES = frozenset({"imageView", "imageGeneration"})


class ImageError(Exception):
    """An image item whose image cannot be shown; the message says why."""


@dataclass(frozen=True)
class Image:
    """An image an item refers to: where it came from, and its bytes."""

    verb: str  # "viewed" or "generated"
    path: str  # as the agent reported it; empty for a generated image with no file
    data: bytes
    mime_type: str

    @property
    def name(self) -> str:
        return Path(self.path).name if self.path else "generated.png"


@dataclass(frozen=True)
class Thumbnail:
    """A reduced copy of an image, small enough to send inline."""

    data: bytes
    mime_type: str
    width: int
    height: int
    #: The size of the image it was made from.
    source_width: int
    source_height: int


def image_label(item: Any) -> tuple[str, str] | None:
    """``(verb, path)`` for an image item (``path`` may be empty), or None for any other item."""
    kind = getattr(item, "type", None)
    if kind == "imageView":
        return "viewed", path_text(getattr(item, "path", None))
    if kind == "imageGeneration":
        return "generated", path_text(getattr(item, "saved_path", None))
    return None


def read_image(item: Any, workspace: Path | None = None) -> Image | None:
    """The image an ``imageView`` or ``imageGeneration`` item refers to; None for other items.

    A viewed image is read from its path (relative paths are taken from ``workspace``); a
    generated one from its saved path, else from its base64 result. Raises ``ImageError``
    when the image cannot be read, is not an image, or is larger than ``MAX_IMAGE_BYTES``.
    """
    label = image_label(item)
    if label is None:
        return None
    verb, path = label
    encoded = None if path else getattr(item, "result", None)
    try:
        if encoded:
            data, mime_type = base64.b64decode(encoded, validate=True), "image/png"
        elif not path:
            raise ImageError("no image was returned")
        else:
            file = Path(path)
            if not file.is_absolute() and workspace is not None:
                file = workspace / file
            mime_type = mimetypes.guess_type(file.name)[0] or ""
            if not mime_type.startswith("image/"):
                raise ImageError("not an image")
            if file.stat().st_size > MAX_IMAGE_BYTES:
                raise ImageError("too large to show")
            data = file.read_bytes()
    except (OSError, ValueError) as error:
        raise ImageError(f"could not be read: {error}") from error
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageError("too large to show")
    return Image(verb, path, data, mime_type)


def thumbnail(data: bytes) -> Thumbnail | None:
    """A copy of the image in ``data`` within ``THUMBNAIL_WIDTH`` x ``THUMBNAIL_HEIGHT``
    pixels and ``THUMBNAIL_BYTES`` bytes, or None if it cannot be decoded (an SVG, say) or
    has more than ``MAX_THUMBNAIL_SOURCE_PIXELS`` pixels.

    The image is reduced while it is decoded, so a large one never sits in memory at full
    size. PNG is tried first (sharp for plots and diagrams), then JPEG at falling quality,
    then smaller sizes until it fits.
    """
    from PIL import Image as PILImage
    from PIL import UnidentifiedImageError

    try:
        with PILImage.open(io.BytesIO(data)) as source:
            source_size = source.size
            if source.width * source.height > MAX_THUMBNAIL_SOURCE_PIXELS:
                return None
            source.thumbnail((THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT))  # the first frame, reduced
            picture = source.convert("RGBA")
    except (UnidentifiedImageError, OSError, ValueError, PILImage.DecompressionBombError):
        return None
    while True:
        for encoded, mime_type in _encodings(picture):
            if len(encoded) <= THUMBNAIL_BYTES:
                return Thumbnail(encoded, mime_type, *picture.size, *source_size)
        if min(picture.size) <= 16:
            return None
        picture = picture.resize((max(1, picture.width * 3 // 4), max(1, picture.height * 3 // 4)))


def _encodings(picture: Any):
    """``picture`` as PNG, then as JPEG at falling quality (``(bytes, mime type)``, lazily)."""
    from PIL import Image as PILImage

    yield _encode(picture, "PNG", optimize=True), "image/png"
    # JPEG has no transparency: transparent areas go white, as on a page, not black.
    opaque = PILImage.new("RGB", picture.size, "white")
    opaque.paste(picture, mask=picture.getchannel("A"))
    for quality in (85, 70, 55):
        yield _encode(opaque, "JPEG", quality=quality), "image/jpeg"


def _encode(picture: Any, format: str, **options: Any) -> bytes:
    buffer = io.BytesIO()
    picture.save(buffer, format=format, **options)
    return buffer.getvalue()


def inline_image(thumb: Thumbnail, name: str = "") -> str:
    """``thumb`` as an iTerm2 inline image escape, followed by a line break. No size is
    given, so the terminal draws it at its own size, shrunk to fit a narrower terminal.
    Terminals without the protocol ignore the escape."""
    args = [f"size={len(thumb.data)}", "inline=1"]
    if name:
        args.insert(0, "name=" + base64.b64encode(name.encode()).decode("ascii"))
    payload = base64.b64encode(thumb.data).decode("ascii")
    return f"\x1b]1337;File={';'.join(args)}:{payload}\x07\n"


def terminal_shows_images(stream: Any = None) -> bool:
    """Whether ``stream`` (default stdout) is a terminal known to draw inline images."""
    stream = stream if stream is not None else sys.stdout
    isatty = getattr(stream, "isatty", None)
    if not (isatty and isatty()):
        return False
    program = os.environ.get("TERM_PROGRAM", "")
    return program in ("iTerm.app", "WezTerm") or os.environ.get("LC_TERMINAL") == "iTerm2"


def path_text(obj: Any) -> str:
    """A path field of a codex item as text (the SDK wraps some paths in a RootModel)."""
    root = getattr(obj, "root", None)
    return str(root if root is not None else obj or "")
