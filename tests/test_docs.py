"""The documentation stays true: links resolve, examples run, and tables match the records."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from urllib.parse import unquote

import pytest
from render_tables import EVIDENCE, filled, quotes, record  # tools/ is on pytest's path

from silkern import __version__
from silkern.verify import MATRIX, cuda_unavailable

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


def test_the_documents_quote_the_records() -> None:
    for name, passages in quotes().items():
        text = (ROOT / name).read_text()
        assert filled(text, passages) == text, f"run tools/render_tables.py, which updates {name}"


def test_a_document_keeps_its_words_and_has_to_have_them() -> None:
    text = "It is 1.2 to … times as\nfast on 4. Then more."
    assert filled(text, ["It is 1.5 to 3 times as fast on 8"]) == (
        "It is 1.5 to 3 times as\nfast on 8. Then more.")
    with pytest.raises(ValueError, match="must say once: It was 7 times"):
        filled(text, ["It was 7 times"])


def test_every_device_that_the_report_names_passed() -> None:
    devices = [path.stem.removeprefix("conformance-") for path in EVIDENCE.glob("conformance-*.json")]
    report = " ".join((ROOT / "docs" / "report.md").read_text().lower().split())
    assert len(devices) == 9  # An M5 Max and eight GPUs by NVIDIA.
    for device in devices:
        conformance = record(f"conformance-{device}")
        name = re.sub(r"apple |nvidia |tesla |geforce |-sxm4.*| nvl", "", conformance["device"].lower())
        assert name in report
        checks = [cell["checks"] for cell in conformance["cells"]]
        assert conformance["ok"] and len(checks) == 2 * len(MATRIX)
        assert any("one_kind" in names for names in checks)


def test_the_evidence_is_complete_and_of_this_major_version() -> None:
    """Another major version has other bits, so its records say nothing about these kernels."""
    listed = dict(reversed(line.split()) for line in (EVIDENCE / "SHA256SUMS").read_text().splitlines())
    files = {path.name: path.read_bytes() for path in EVIDENCE.glob("*.json")}
    assert listed == {name: sha256(data).hexdigest() for name, data in files.items()}
    described = (EVIDENCE / "README.md").read_text()
    for name, data in files.items():
        contents = json.loads(data)
        version = contents.get("metadata", contents)["silkern"]
        assert version.split(".")[0] == __version__.split(".")[0], name
        assert f"`{name}`" in described
