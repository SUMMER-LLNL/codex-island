# Copyright (c) 2026, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# SPDX-License-Identifier: Apache-2.0

import base64
import io
import random

import pytest
from notifications import completed, item
from PIL import Image as PILImage
from rich.console import Console

from codex_island.cli import Recorder
from codex_island.images import (
    THUMBNAIL_BYTES,
    THUMBNAIL_HEIGHT,
    THUMBNAIL_WIDTH,
    ImageError,
    inline_image,
    read_image,
    terminal_shows_images,
    thumbnail,
)


def png(width, height, *, noisy=False):
    picture = PILImage.new("RGB", (width, height), "steelblue")
    if noisy:  # does not compress: forces the thumbnail down to its byte budget
        rng = random.Random(0)
        picture.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(width * height)])
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    return buffer.getvalue()


def view(path):
    return completed(item("imageView", id="v1", path=str(path))).payload.item.root


def generation(**fields):
    fields = {"id": "g1", "status": "completed", "result": "", **fields}
    return completed(item("imageGeneration", **fields)).payload.item.root


# ----------------------------------------------------------------------
# Reading the image an item refers to
# ----------------------------------------------------------------------


def test_a_viewed_image_is_read_from_the_workspace(tmp_path):
    (tmp_path / "plot.png").write_bytes(png(4, 4))

    image = read_image(view("plot.png"), tmp_path)

    assert (image.verb, image.name, image.mime_type) == ("viewed", "plot.png", "image/png")
    assert image.data == png(4, 4)


def test_a_generated_image_without_a_file_uses_its_base64_result():
    image = read_image(generation(result=base64.b64encode(png(4, 4)).decode("ascii")))

    assert (image.verb, image.name, image.data) == ("generated", "generated.png", png(4, 4))


@pytest.mark.parametrize(
    "name, content, reason",
    [
        ("missing.png", None, "could not be read"),
        ("notes.txt", b"text", "not an image"),
        ("huge.png", b"x" * (5 * 1024 * 1024 + 1), "too large to show"),
    ],
)
def test_an_unusable_image_says_why(tmp_path, name, content, reason):
    if content is not None:
        (tmp_path / name).write_bytes(content)

    with pytest.raises(ImageError, match=reason):
        read_image(view(tmp_path / name))


def test_other_items_have_no_image():
    assert read_image(completed(item("agentMessage", id="m1", text="hi")).payload.item.root) is None


# ----------------------------------------------------------------------
# Thumbnails
# ----------------------------------------------------------------------


@pytest.mark.parametrize("noisy", [False, True])
def test_a_thumbnail_fits_its_size_and_byte_budget(noisy):
    thumb = thumbnail(png(1600, 1200, noisy=noisy))

    assert thumb.width <= THUMBNAIL_WIDTH and thumb.height <= THUMBNAIL_HEIGHT
    assert len(thumb.data) <= THUMBNAIL_BYTES
    assert (thumb.source_width, thumb.source_height) == (1600, 1200)
    assert PILImage.open(io.BytesIO(thumb.data)).size == (thumb.width, thumb.height)


def test_a_small_image_is_not_enlarged():
    thumb = thumbnail(png(40, 20))

    assert (thumb.width, thumb.height, thumb.mime_type) == (40, 20, "image/png")


def test_an_image_too_large_to_decode_has_no_thumbnail(monkeypatch):
    from codex_island import images

    monkeypatch.setattr(images, "MAX_THUMBNAIL_SOURCE_PIXELS", 100 * 100 - 1)

    assert thumbnail(png(100, 100)) is None
    assert thumbnail(png(99, 100)) is not None


def test_transparent_areas_turn_white_in_a_jpeg_thumbnail(monkeypatch):
    from codex_island import images

    picture = PILImage.new("RGBA", (40, 20), (0, 0, 0, 0))
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    monkeypatch.setattr(images, "THUMBNAIL_BYTES", 1)  # nothing fits: every encoding is tried
    encodings = list(images._encodings(picture))

    jpeg = PILImage.open(io.BytesIO(encodings[-1][0])).convert("RGB")
    assert encodings[-1][1] == "image/jpeg" and min(jpeg.getpixel((20, 10))) > 240


def test_an_image_that_cannot_be_decoded_has_no_thumbnail():
    assert thumbnail(b"<svg xmlns='http://www.w3.org/2000/svg'/>") is None


def test_the_inline_image_escape_carries_the_thumbnail():
    thumb = thumbnail(png(40, 20))

    escape = inline_image(thumb, "plot.png")

    head, payload = escape.removeprefix("\x1b]1337;File=").removesuffix("\x07\n").split(":", 1)
    args = dict(arg.split("=", 1) for arg in head.split(";"))
    assert base64.b64decode(payload) == thumb.data
    assert base64.b64decode(args["name"]) == b"plot.png"
    assert args["size"] == str(len(thumb.data)) and args["inline"] == "1"
    assert "width" not in args and "height" not in args  # the terminal fits it to its width


class Tty(io.StringIO):
    def isatty(self):
        return True


@pytest.mark.parametrize(
    "env, stream, shows",
    [
        ({"TERM_PROGRAM": "iTerm.app"}, Tty(), True),
        ({"TERM_PROGRAM": "WezTerm"}, Tty(), True),
        ({"LC_TERMINAL": "iTerm2"}, Tty(), True),  # iTerm2 over ssh
        ({"TERM_PROGRAM": "Apple_Terminal"}, Tty(), False),
        ({"TERM_PROGRAM": "iTerm.app"}, io.StringIO(), False),  # output is not a terminal
    ],
)
def test_inline_images_are_used_only_in_terminals_that_draw_them(monkeypatch, env, stream, shows):
    monkeypatch.delenv("TERM_PROGRAM", raising=False)
    monkeypatch.delenv("LC_TERMINAL", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    assert terminal_shows_images(stream) is shows


# ----------------------------------------------------------------------
# The CLI's recorder
# ----------------------------------------------------------------------


def record(tmp_path, note, *, thumbnails):
    console = Console(file=io.StringIO(), force_terminal=False, no_color=True, width=120)
    recorder = Recorder(
        tmp_path, console, json_out=False, show_reasoning=True, thumbnails=thumbnails, workspace=tmp_path
    )
    recorder.emit(note)
    recorder.close()
    return console.file.getvalue(), (tmp_path / "transcript.log").read_text()


def test_the_cli_draws_a_thumbnail_on_the_terminal_only(tmp_path):
    (tmp_path / "plot.png").write_bytes(png(800, 600))

    shown, transcript = record(tmp_path, completed(item("imageView", id="v1", path="plot.png")), thumbnails=True)

    assert "👁 viewed image plot.png" in shown and "\x1b]1337;File=" in shown
    assert "👁 viewed image plot.png" in transcript and "1337" not in transcript


def test_the_cli_lists_images_without_thumbnails_by_default(tmp_path):
    (tmp_path / "plot.png").write_bytes(png(8, 8))

    shown, _ = record(tmp_path, completed(item("imageView", id="v1", path="plot.png")), thumbnails=False)

    assert "👁 viewed image plot.png" in shown and "1337" not in shown


def test_the_cli_says_why_an_image_has_no_thumbnail(tmp_path):
    shown, _ = record(tmp_path, completed(item("imageView", id="v1", path="missing.png")), thumbnails=True)

    assert "could not be read" in shown and "1337" not in shown


def test_the_cli_shows_a_generated_image(tmp_path):
    (tmp_path / "out.png").write_bytes(png(8, 8))
    note = completed(item("imageGeneration", id="g1", status="completed", result="", savedPath="out.png"))

    shown, _ = record(tmp_path, note, thumbnails=True)

    assert "🖼 generated image out.png" in shown and "\x1b]1337;File=" in shown
