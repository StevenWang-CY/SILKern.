"""The documentation stays true: links resolve, examples run, and tables match the records."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

import pytest
from render_tables import closest, latent, layer_table, narrowed  # tools/ is on pytest's path

from silkern.verify import cuda_unavailable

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


def _examples():
    for document in DOCUMENTS:
        blocks = [text for language, text in FENCE.findall(document.read_text()) if language == "python"]
        for number, block in enumerate(blocks, 1):
            needs = {"import mlx": pytest.mark.mlx, "import torch": pytest.mark.gpu}
            yield pytest.param(block, id=f"{document.name}-{number}",
                               marks=[mark for text, mark in needs.items() if text in block])


@pytest.mark.parametrize("example", list(_examples()))
def test_python_examples_run(example) -> None:
    """Each on its own, as a reader would paste it."""
    if "import mlx" in example:
        pytest.importorskip("mlx.core")
    if "import torch" in example and (reason := cuda_unavailable()):
        pytest.skip(reason)
    exec(compile(example, "example", "exec"), {})


@pytest.mark.mlx
@pytest.mark.parametrize("ranks", [2, 8])
def test_ranks_in_separate_processes_print_one_digest(tmp_path, ranks) -> None:
    """The guide's program: every process holds its part of the cache, and a collective joins them."""
    if not pytest.importorskip("mlx.core").metal.is_available():
        pytest.skip("no Metal GPU")
    program = tmp_path / "ranks.py"
    program.write_text(next(
        text for _, text in FENCE.findall((ROOT / "docs" / "guide.md").read_text())
        if "mx.distributed" in text))
    # The launcher counts up from this port, one for each rank. The system hands out none of
    # these by itself, so they are free unless this test runs elsewhere at the same time.
    port = 20000 + 16 * (os.getpid() % 700) + ranks

    def digests(*launch) -> list[str]:
        run = subprocess.run([*launch, sys.executable, program], capture_output=True, text=True,
                             timeout=120, env={**os.environ, "PYTHONPATH": str(ROOT)})
        assert run.returncode == 0 and run.stdout, run.stderr
        return run.stdout.split()

    alone = digests()
    together = digests(Path(sys.executable).with_name("mlx.launch"), "-n", str(ranks), "-p", str(port))
    assert len(alone) == 1 and together == alone * ranks


def test_the_report_quotes_the_records() -> None:
    report = (ROOT / "docs" / "report.md").read_text()
    for quoted in (layer_table(), closest(), narrowed(), latent()):
        assert re.sub(r"\s+", " ", quoted) in re.sub(r"\s+", " ", report), quoted
    record = json.loads((ROOT / "evidence" / "decode-qwen3-1.7b.json").read_text())
    arms = record["arms"]
    for ranks in (1, 2, 4, 8):
        strands, usual = arms[f"strands/{ranks}"], arms[f"per-rank/{ranks}"]
        assert set(strands["identical_after_step"]) == {record["requests"]}  # "With SILKern none does."
        if ranks > 1:  # "Nine of ten generations change."
            assert usual["identical_after_step"][383] <= record["requests"] / 10
        assert strands["fastest_step_s"] < 1.1 * usual["fastest_step_s"]  # "Less than 10 % longer."
