"""The documentation stays true: links resolve, examples run, and tables match the records."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from urllib.parse import unquote

import pytest
from render_tables import quotes  # tools/ is on pytest's path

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


def test_the_report_quotes_the_records() -> None:
    report = " ".join((ROOT / "docs" / "report.md").read_text().split())
    for quote in quotes():
        assert " ".join(quote.split()) in report, f"tools/render_tables.py prints:\n{quote}"
    record = json.loads((ROOT / "evidence" / "decode-qwen3-1.7b.json").read_text())
    for name, arm in record["arms"].items():
        same = arm["identical_after_step"]
        if name.startswith("strands") or name == "per-rank/1":
            assert set(same) == {record["requests"]}  # "With strands none does."
        else:
            assert same[383] <= record["requests"] / 10  # "Nine of ten answers change."
