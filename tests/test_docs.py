"""The documentation stays true: links resolve, examples run, and tables match the records."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from urllib.parse import unquote

import pytest
from render_tables import tables  # tools/ is on pytest's path

ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS = sorted([*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md"), *(
    ROOT / name / "README.md" for name in ("assets", "evidence", "tools/fonts"))])
FENCE = re.compile(r"^```(\w*)[^\n]*\n(.*?)^```[ \t]*$", re.M | re.S)
LINK = re.compile(r"\]\(([^)\s]+)\)|\b(?:href|src|srcset)=\"([^\"]+)\"")

each_document = pytest.mark.parametrize("document", DOCUMENTS, ids=lambda p: str(p.relative_to(ROOT)))


def _anchors(path: Path) -> set[str]:
    """GitHub's anchor for each heading."""
    headings = re.findall(r"^#{1,6} +(.+?) *$", FENCE.sub("", path.read_text()), re.M)
    plain = (re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading) for heading in headings)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in plain}


@each_document
def test_relative_links_and_anchors_resolve(document) -> None:
    broken = []
    for match in LINK.findall(FENCE.sub("", document.read_text())):
        link = "".join(match)
        if re.match(r"[a-z]+:", link):
            continue
        target, _, anchor = link.partition("#")
        path = (document.parent / unquote(target)).resolve() if target else document
        if not path.exists() or (anchor and anchor not in _anchors(path)):
            broken.append(link)
    assert not broken


def _cuda() -> bool:
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("triton") is None:
        return False
    import torch

    return torch.cuda.is_available()


@each_document
def test_python_examples_run(document) -> None:
    """In order and in one namespace, as a reader would paste them."""
    namespace: dict = {}
    ran = 0
    for language, block in FENCE.findall(document.read_text()):
        if language != "python":
            continue
        if "import mlx" in block and importlib.util.find_spec("mlx") is None:
            continue
        if "import torch" in block and not _cuda():
            continue
        exec(compile(block, str(document), "exec"), namespace)
        ran += 1
    if not ran:
        pytest.skip("no example here runs on this machine")


def test_the_report_holds_the_tables_of_the_records() -> None:
    report = (ROOT / "docs" / "report.md").read_text()
    for table in tables():
        assert table in report, f"run tools/render_tables.py and paste:\n{table}"
