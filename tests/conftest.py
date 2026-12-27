"""One fixture runs a test on every backend this machine has."""

from __future__ import annotations

import pytest

from silkern import verify
from silkern.errors import SilkernError


def _mlx(metal: bool):
    try:
        backend = verify.MLXBackend(metal=False)
    except SilkernError as exc:
        pytest.skip(str(exc))
    if not metal:
        return backend
    if not backend.mx.metal.is_available():
        pytest.skip("no Metal GPU")
    return verify.MLXBackend(metal=True)


def _cuda():
    reason = verify.cuda_unavailable()
    if reason:
        pytest.skip(reason)
    return verify.CUDABackend()


BACKENDS = {
    "reference": verify.Backend,
    "mlx-cpu": lambda: _mlx(metal=False),
    "metal": lambda: _mlx(metal=True),
    "cuda": _cuda,
}
MARKS = {"mlx-cpu": pytest.mark.mlx, "metal": pytest.mark.mlx, "cuda": pytest.mark.gpu}


def _parameters(names):
    return [pytest.param(name, marks=MARKS.get(name, ()), id=name) for name in names]


@pytest.fixture(params=_parameters(BACKENDS))
def backend(request) -> verify.Backend:
    """Every backend; all of them localize."""
    return BACKENDS[request.param]()


@pytest.fixture(params=_parameters(["reference", "metal", "cuda"]))
def attending(request) -> verify.Backend:
    """The backends that also compute attention."""
    return BACKENDS[request.param]()
