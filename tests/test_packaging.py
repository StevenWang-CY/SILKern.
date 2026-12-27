"""The distribution: what it exports, what it needs, and what its files say about it."""

from __future__ import annotations

import ast
import pkgutil
import re
import subprocess
import sys
import tomllib
from importlib import import_module
from pathlib import Path

import pytest

import silkern

ROOT = Path(__file__).resolve().parent.parent
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())
MODULES = [f"silkern.{module.name}" for module in pkgutil.iter_modules(silkern.__path__)]


@pytest.mark.parametrize("name", MODULES)
def test_every_module_imports_without_a_gpu_stack(name) -> None:
    import_module(name)


def test_the_public_surface_is_sorted_and_resolves() -> None:
    assert silkern.__all__ == sorted(set(silkern.__all__))
    assert all(hasattr(silkern, name) for name in silkern.__all__)


def _defines(module: str, name: str) -> bool:
    """Whether ``module`` has ``name``, even if only with Triton installed."""
    loaded = import_module(module)
    tree = ast.parse(Path(loaded.__file__).read_text())
    return hasattr(loaded, name) or any(getattr(node, "name", None) == name for node in ast.walk(tree))


def test_every_name_imported_from_silkern_exists() -> None:
    """GPU files are skipped without a GPU, so a stale import in one would go unnoticed."""
    imported = [
        (path.name, node.module, alias.name)
        for folder in ("tests", "bench", "tools") for path in (ROOT / folder).glob("*.py")
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "silkern"
        for alias in node.names
    ]
    assert imported
    assert not [(path, module, name) for path, module, name in imported if not _defines(module, name)]


def test_every_file_names_the_same_release() -> None:
    version = PROJECT["project"]["version"]
    assert silkern.__version__ == version
    for name, form in {
        "README.md": f"version = {{{version}}}", "CITATION.cff": f'version: "{version}"',
        "CHANGELOG.md": f"## {version} ",
    }.items():
        assert form in (ROOT / name).read_text(), name
    wheel = f"releases/download/v{version}/silkern-{version}-py3-none-any.whl"
    for name in ("README.md", "docs/guide.md", "docs/package-description.md"):
        text = (ROOT / name).read_text()
        assert wheel in text, name
        assert set(re.findall(r"/(?:blob|tag|download)/v([\d.]+)/", text)) == {version}, name


def test_the_package_description_links_work_outside_the_repository() -> None:
    text = (ROOT / PROJECT["project"]["readme"]).read_text()
    links = re.findall(r"\]\(([^)\s]+)\)", text)
    assert links and all(link.startswith("https://") for link in links)


def test_annotations_ship_with_the_package() -> None:
    assert (Path(silkern.__file__).parent / "py.typed").is_file()


def test_the_base_install_needs_no_optional_package() -> None:
    subprocess.run([sys.executable, "-c", """
import importlib.abc, sys

class Absent(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in ('mlx', 'torch', 'triton'):
            raise ModuleNotFoundError(name)

sys.meta_path.insert(0, Absent())
import silkern
assert silkern.localize_reference(
    [0], [[3]], [[0, 1]], block_size=2, dcp_size=2, dcp_rank=0) == ([[6, -1]], [1])
for call in (silkern.localize_mlx, silkern.localize_cuda):
    try:
        call(None, None, None, block_size=2, dcp_size=2, dcp_rank=0)
    except silkern.SilkernError as error:
        assert 'install silkern[' in str(error)
    else:
        raise AssertionError('a missing backend must say what to install')
"""], check=True)


def test_the_source_distribution_lists_every_tracked_file() -> None:
    """The explicit list keeps local folders out; it must not leave project files behind."""
    listed = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    if listed.returncode:
        pytest.skip("not a git checkout")
    tracked = {path.split("/")[0] for path in listed.stdout.splitlines()}
    included = {path.strip("/") for path in PROJECT["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]}
    added_by_hatch = {"pyproject.toml", ".gitignore", *PROJECT["project"]["license-files"]}
    assert tracked - {".github"} == included | added_by_hatch
