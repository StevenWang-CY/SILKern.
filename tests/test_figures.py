"""The committed figures are what their generators draw, and every label can be read."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("fontTools", reason="drawing needs fonttools (the dev or docs extra)")
from figure_style import DARK, LIGHT, Figure  # noqa: E402  (tools/ is on pytest's path)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def drawn(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("assets")
    for script in ("render_figures.py", "render_brand.py"):
        subprocess.run([sys.executable, ROOT / "tools" / script], check=True, cwd=ROOT,
                       env={**os.environ, "SILKERN_ASSETS_DIR": str(out)})
    return out


def _drawings(folder: Path) -> dict[str, str]:
    """Each SVG without its font data, whose bytes depend on the fontTools release."""
    return {path.name: re.sub(r"base64,[A-Za-z0-9+/=]+", "", path.read_text())
            for path in folder.glob("*.svg")}


def test_committed_figures_match_a_fresh_drawing(drawn) -> None:
    committed, fresh = _drawings(ROOT / "assets"), _drawings(drawn)
    assert sorted(committed) == sorted(fresh)
    stale = [name for name in fresh if committed[name] != fresh[name]]
    assert not stale, f"run the generators in tools/ and commit {stale}"


@pytest.mark.parametrize("spoil, reason", [
    (lambda s: s.text(370, 50, "past the edge"), "leaves the canvas"),
    (lambda s: s.text(20, 62, "too close"), "touches"),
    (lambda s: s.rect(0, 0, 90, 90, "paper"), "beneath a shape"),
    (lambda s: s.line([(0, 80), (30, 10)]), "crossed by"),
])
def test_a_label_that_would_be_hard_to_read_is_refused(spoil, reason) -> None:
    s = Figure(400, 100, "title", "description")
    s.rect(0, 0, 90, 90, "paper")  # A shape drawn before the label is its background.
    s.text(20, 50, "label")
    s.line([(0, 80), (60, 60)])
    s.check()
    spoil(s)
    with pytest.raises(ValueError, match=reason):
        s.check()


@pytest.mark.parametrize("theme", [LIGHT, DARK], ids=["light", "dark"])
def test_text_has_contrast_in_both_themes(theme) -> None:
    def luminance(color: str) -> float:
        channels = (int(color[i : i + 2], 16) / 255 for i in (1, 3, 5))
        linear = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
        return sum(w * c for w, c in zip((0.2126, 0.7152, 0.0722), linear, strict=True))

    strands = [("ink", f"{hue}-w") for hue in ("blue", "orange", "green", "violet")]
    for text, behind in (("ink", "paper"), ("soft", "paper"), ("mute", "paper"), ("changed", "paper"),
                         ("ink", "ground"), ("soft", "ground"), ("ink", "kernel"), *strands):
        low, high = sorted((luminance(theme[text]), luminance(theme[behind])))
        assert (high + 0.05) / (low + 0.05) >= 4.5, (text, behind)
