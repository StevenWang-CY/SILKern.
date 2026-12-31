"""Try to prove a backend wrong on the machine that will run it.

Each cell builds one logical KV cache and one selection, then splits the cache
over every degree of parallelism the strands allow. A degree gets its own block
tables and its own physical layout, and every slot that holds no token is NaN, so
a wrong address cannot go unnoticed. The checks are equalities, not tolerances:

``localize``   slots and counts equal the reference's, on every rank of every degree
``attention``  the output has the reference's bits
``degrees``    the output has the same bits at every degree
``folded``     so it has when each rank folds its own parts before sending them
``divided``    and however the work is divided between the cores of the GPU
``batch``      each row alone gives the bits it gives inside the batch
``repeat``     a second evaluation, on inputs in another memory layout, changes nothing
``one_kind``   with ``portable=False``, a row has the same bits at every degree, alone and
               however the work is divided, and they lie close to the reference's

CUDA adds graph replay, allocation and guarded buffers. A failing cell is reported with
its geometry, never raised.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from silkern import reference
from silkern.errors import SilkernError
from silkern.float32 import single
from silkern.geometry import integer
from silkern.reference import CHAINS

CHECKS = ("localize", "attention", "degrees", "folded", "divided", "batch", "repeat")
#: The two ways the CUDA backend localizes: a whole row at once, or tile by tile.
ARMS = ("row_stable", "tiled_stable")

@dataclass(frozen=True, slots=True)
class Cell:
    """One geometry to check, on every number of ranks that ``max_ranks`` or its strands allow."""

    width: int
    block_size: int = 16
    interleave: int = 1
    strands: int = 32
    batch: int = 3
    heads: int = 2
    groups: int = 1
    key_dim: int = 32
    value_dim: int = 32
    dtype: str = "float32"
    max_ranks: int | None = None

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if name != "dtype" and (name, value) != ("max_ranks", None):
                integer(name, value)

    @property
    def degrees(self) -> tuple[int, ...]:
        return tuple(2**i for i in range((self.max_ranks or self.strands).bit_length()))

    @property
    def geometry(self) -> dict[str, int | None]:
        """What ``localize`` has to know besides the rank."""
        return dict(block_size=self.block_size, dcp_interleave=self.interleave,
                    strands=self.strands, max_ranks=self.max_ranks)


#: Widths straddle a chunk (8), a SIMD group (32), one column per Metal thread (512), a whole row
#: per CUDA program (4096), and the limit. 17 rows are too many to share between CUDA programs.
#: In one cell four strands share every run of tokens. Between one and nine heads share keys
#: and values, which have between 32 and 576 channels. Eight share short ones and long ones,
#: which the kernels load in another order. Some cells of either kind have long strands, so that every
#: kernel rescales what it has summed, and tensor cores multiply more than once for a chain. One of
#: these is in float16, the only type that the tensor cores of every GPU can multiply.
MATRIX = (
    Cell(width=1, strands=1),
    Cell(width=7, batch=17, heads=4, groups=2, value_dim=64),
    Cell(width=33, block_size=8, interleave=4, strands=4, heads=8, key_dim=192, value_dim=160),
    Cell(width=40, batch=2, heads=16, groups=2, key_dim=256, value_dim=256, dtype="float16"),
    Cell(width=60, strands=2, batch=1, heads=9, key_dim=576, value_dim=512, dtype="bfloat16"),
    Cell(width=255, block_size=32, interleave=32, strands=16, heads=3, dtype="bfloat16", max_ranks=4),
    Cell(width=257, block_size=64, interleave=2, heads=8, groups=2, dtype="float16"),
    Cell(width=300, strands=4, heads=8, key_dim=128, value_dim=128, dtype="float16"),
    Cell(width=300, strands=4, batch=2, heads=8, key_dim=256, value_dim=256, dtype="bfloat16"),
    Cell(width=513, block_size=64, key_dim=128, value_dim=96, dtype="bfloat16"),
    Cell(width=2048, block_size=64, batch=2, key_dim=64, value_dim=64, dtype="bfloat16"),
    Cell(width=4097, block_size=64, batch=1, heads=1, dtype="float16"),
    Cell(width=16384, block_size=64, batch=1, heads=1, strands=8),
)


@dataclass
class CellReport:
    backend: str
    geometry: dict[str, Any]
    checks: dict[str, bool] = field(default_factory=dict)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.checks) and all(self.checks.values())


@dataclass
class Report:
    """The outcome of a sweep; truthy only when every cell ran and passed every check."""

    backend: str
    device: str = "none"
    cells: list[CellReport] = field(default_factory=list)
    skipped: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.skipped is None and bool(self.cells) and all(cell.ok for cell in self.cells)

    def __bool__(self) -> bool:
        return self.ok

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "ok": self.ok}

    def summary(self) -> str:
        if self.skipped is not None:
            return f"silkern conformance ({self.backend}) skipped: {self.skipped}"
        passed = sum(cell.ok for cell in self.cells)
        lines = [f"silkern conformance ({self.backend}) on {self.device}: "
                 f"{passed}/{len(self.cells)} cells passed"]
        for cell in self.cells:
            if not cell.ok:
                failed = [name for name, passed in cell.checks.items() if not passed]
                shape = " ".join(f"{key}={value}" for key, value in cell.geometry.items())
                lines.append(f"  FAIL {cell.backend}: {cell.error or ', '.join(failed)}  [{shape}]")
        return "\n".join(lines)


class Backend:
    """What the engine needs from a backend. This one is the reference itself.

    ``array`` puts nested lists on the device, and ``layout=1`` in a different memory
    layout holding the same values. The other methods take and return device arrays.
    """

    name = "reference"
    device = "Python"
    attention = True
    metadata: dict[str, Any] = {}
    #: How far the output of ``portable=False`` may lie from the reference, for values drawn from
    #: N(0, 1), and whether it rounds the queries to the type of the cache.
    near, rounds_queries = 2**-14, False

    def divisions(self, cell: Cell, segments: int) -> list[dict[str, Any]]:
        """Options of ``attend`` that divide the work on so many segments in other ways. By itself,
        ``attend`` follows the size of the launch, which is small in every cell."""
        return []

    def array(self, data: list, dtype: str = "int32", layout: int = 0) -> Any:
        return data

    def cache(self, keys: list, values: list, dtype: str, layout: int = 0) -> Sequence[Any]:
        """Keys and values on the device."""
        return [self.array(x, dtype, layout) for x in (keys, values)]

    def tolist(self, array: Any) -> list:
        return array

    def localize(self, req_ids, block_table, tokens, **geometry) -> tuple[Any, Any]:
        return reference.localize_reference(req_ids, block_table, tokens, **geometry)

    def attend(self, queries, keys, values, slots, counts, **options) -> reference.Partial:
        return reference.attend_reference(queries, keys, values, slots, counts, **options)

    def fold(self, partial: reference.Partial) -> reference.Partial:
        return reference.fold_reference(partial)

    def combine(self, partials: Sequence[reference.Partial]) -> Any:
        return reference.combine_reference(partials)

    def extra(self, fixture: Fixture) -> dict[str, bool]:
        return {}


class Fixture:
    """A logical cache, one selection over it, and its split at any degree."""

    REQUESTS = 3

    def __init__(self, cell: Cell, seed: int) -> None:
        self.cell, self.seed, self.rng = cell, seed, random.Random(seed)
        # Whole blocks at every degree, and enough tokens that selections spread over many.
        # As many tokens as one span holds follow them, in blocks that are not mapped.
        self.span = cell.strands * cell.block_size
        self.length = self.span * math.ceil(min(cell.width, 1024) / self.span)
        self.req_ids = [self.rng.randrange(self.REQUESTS) for _ in range(cell.batch)]
        self.tokens = [self._selection() for _ in range(cell.batch)]
        if cell.batch > 1:  # The last row routes nowhere: no survivors, all zeros.
            self.req_ids[-1] = self.REQUESTS
        self.queries = self._floats(cell.batch, cell.heads, cell.key_dim, full=True)
        for row, heads in enumerate(self.queries):  # Every other head is sharp: most weights vanish.
            heads[row % 2 :: 2] = [[16 * x for x in query] for query in heads[row % 2 :: 2]]
        full = cell.dtype == "float32"
        self.keys = [self._floats(self.length, cell.groups, cell.key_dim, full=full)
                     for _ in range(self.REQUESTS)]
        self.values = [self._floats(self.length, cell.groups, cell.value_dim, full=full, sparse=True)
                       for _ in range(self.REQUESTS)]

    def _selection(self) -> list[int]:
        """Unsorted, with repeats, negatives, and positions that are not mapped or past the table."""
        dropped = (-1, -7, self.length, self.length + 5, self.length + self.span)
        return [
            self.rng.randrange(self.length) if self.rng.random() < 0.85 else self.rng.choice(dropped)
            for _ in range(self.cell.width)
        ]

    def _floats(self, rows: int, middle: int, dim: int, *, full: bool, sparse: bool = False) -> list:
        """Random values: 24-bit significands, or 8-bit ones that every cache dtype can hold.

        In ``sparse`` ones the share of zeros grows with the channel, up to almost all. What
        is left of a sum after its weight has all but vanished shows in the last channels.
        """
        def draw(channel: int) -> float:
            if sparse and self.rng.random() < channel / dim:
                return 0.0
            return single(self.rng.gauss(0.0, 1.5)) if full else self.rng.randrange(-255, 256) / 64

        return [[[draw(c) for c in range(dim)] for _ in range(middle)] for _ in range(rows)]

    def split(self, degree: int, rank: int) -> tuple[list, list, list]:
        """``(block_table, keys, values)`` of one rank, scattered over physical blocks."""
        cell = self.cell
        per_request = self.length // degree // cell.block_size
        physical = list(range(per_request * self.REQUESTS + 2))
        random.Random(self.seed * 1000 + degree * 10 + rank).shuffle(physical)
        size = len(physical) * cell.block_size
        keys = [[[math.nan] * cell.key_dim] * cell.groups for _ in range(size)]
        values = [[[math.nan] * cell.value_dim] * cell.groups for _ in range(size)]
        table = [physical[r * per_request : (r + 1) * per_request] + [-1] * (cell.strands // degree)
                 for r in range(self.REQUESTS)]
        for request, blocks in enumerate(table):
            for local in range(per_request * cell.block_size):
                period, lane = divmod(local, cell.interleave)
                token = (period * degree + rank) * cell.interleave + lane
                slot = blocks[local // cell.block_size] * cell.block_size + local % cell.block_size
                keys[slot] = self.keys[request][token]
                values[slot] = self.values[request][token]
        return table, keys, values


def _same(a: Any, b: Any) -> bool:
    """Equality to the last bit: NaN never passes, and zeros compare with their sign."""
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(_same, a, b))
    return a == b and math.copysign(1.0, a) == math.copysign(1.0, b)


def _close(a: Any, b: Any, near: float) -> bool:
    if isinstance(a, list):
        return len(a) == len(b) and all(_close(x, y, near) for x, y in zip(a, b, strict=True))
    return abs(a - b) <= near


def _run(backend: Backend, cell: Cell, seed: int) -> CellReport:
    report = CellReport(backend.name, asdict(cell))
    try:
        report.checks = _check(backend, Fixture(cell, seed))
    except Exception as exc:  # A lazy runtime error belongs to the cell that caused it.
        report.error = f"{type(exc).__name__}: {exc}"
    return report


def _check(backend: Backend, fixture: Fixture) -> dict[str, bool]:
    cell = fixture.cell
    correct = Backend()
    checks = dict.fromkeys(CHECKS if backend.attention else ("localize", "repeat"), True)
    want = nearby = first = first_of_kind = None
    for degree in cell.degrees:
        partials, again = [], []
        ways = backend.divisions(cell, cell.strands // degree)
        divided = [[] for _ in ways]
        for rank in range(degree):
            table, keys, values = fixture.split(degree, rank)
            geometry = dict(dcp_size=degree, dcp_rank=rank, **cell.geometry)
            expected = correct.localize(fixture.req_ids, table, fixture.tokens, **geometry)
            for layout in (0, 1):
                slots, counts = backend.localize(
                    *(backend.array(x, layout=layout) for x in (fixture.req_ids, table, fixture.tokens)),
                    **geometry,
                )
                same = (backend.tolist(slots), backend.tolist(counts)) == expected
                checks["repeat" if layout else "localize"] &= same
                if backend.attention:
                    floats = [backend.array(fixture.queries, "float32", layout),
                              *backend.cache(keys, values, cell.dtype, layout)]
                    (again if layout else partials).append(backend.attend(*floats, slots, counts))
                    if layout == 0:
                        for way, parts in zip(ways, divided, strict=True):
                            parts.append(backend.attend(*floats, slots, counts, **way))
            if degree == 1 and backend.attention:
                want = correct.combine([correct.attend(fixture.queries, keys, values, *expected)])
                checks["batch"] = _rows_alone(backend, fixture, floats, slots, counts, want)
                nearby = want
                if backend.rounds_queries:
                    rounded = backend.tolist(backend.array(fixture.queries, cell.dtype))
                    nearby = correct.combine([correct.attend(rounded, keys, values, *expected)])
        if not backend.attention:
            continue
        got = backend.tolist(backend.combine(partials))
        first = got if first is None else first
        checks["attention"] &= _same(got, want)
        checks["degrees"] &= _same(got, first)
        checks["folded"] &= _same(
            backend.tolist(backend.combine([backend.fold(p) for p in partials])), first
        )
        for way, parts in zip(ways, divided, strict=True):
            other = backend.tolist(backend.combine(parts))
            if "portable" in way:
                if first_of_kind is None:
                    first_of_kind = other
                    checks["one_kind"] = _rows_alone(
                        backend, fixture, floats, slots, counts, other, **way)
                checks["one_kind"] &= (
                    _same(other, first_of_kind) and _close(other, nearby, backend.near))
            else:
                checks["divided"] &= _same(other, first)
        checks["repeat"] &= _same(backend.tolist(backend.combine(again)), first)
    return {**checks, **backend.extra(fixture)}


def _rows_alone(backend, fixture, floats, slots, counts, want, **options) -> bool:
    queries, keys, values = floats
    return all(
        _same(
            backend.tolist(backend.combine([backend.attend(
                queries[row : row + 1], keys, values, slots[row : row + 1], counts[row : row + 1],
                **options,
            )])),
            [want[row]],
        )
        for row in range(fixture.cell.batch)
    )


def run(backend: Backend, cells: Sequence[Cell] = MATRIX, *, seed: int = 0) -> Report:
    """Check ``backend`` on every cell."""
    cells = list(cells)
    if not cells or not all(isinstance(cell, Cell) for cell in cells):
        raise SilkernError("cells must be a nonempty sequence of Cell")
    from silkern import __version__

    return Report(
        backend=backend.name, device=backend.device,
        cells=[_run(backend, cell, seed + index) for index, cell in enumerate(cells)],
        metadata={"silkern": __version__, "python": platform.python_version(),
                  "platform": platform.platform(), "seed": seed, **backend.metadata},
    )


class MLXBackend(Backend):
    """Metal on the GPU, or MLX's own operations on the CPU for localization alone."""

    def __init__(self, *, metal: bool) -> None:
        from silkern import mlx

        self.api, self.mx = mlx, mlx._load_mlx()
        self.stream = self.mx.default_stream(self.mx.gpu if metal else self.mx.cpu)
        self.attention = metal
        self.name = "metal" if metal else "mlx-cpu"
        info = self.mx.device_info(self.mx.gpu if metal else self.mx.cpu)
        self.device = info.get("device_name", self.name)
        self.metadata = {"mlx": self.mx.__version__}

    def array(self, data, dtype="int32", layout=0):
        mx, s = self.mx, self.stream
        array = mx.array(data, dtype=mx.int32 if dtype == "int32" else mx.float32)
        array = array.astype(getattr(mx, dtype), stream=s)
        if layout:  # Every other element of an array twice as wide.
            array = mx.repeat(array, 2, axis=-1, stream=s)[..., ::2]
        return array

    def tolist(self, array):
        return array.tolist()

    def divisions(self, cell, segments):
        members = cell.heads // cell.groups
        ways = [dict(shared=n, chains=c) for n in (1, 2, 4) if n < 2 * members for c in (1, 2)]
        ways += [dict(parts=segments)]
        return [*ways, *(dict(portable=False, **way) for way in ways)]

    def localize(self, *arrays, **geometry):
        return self.api.localize_mlx(*arrays, **geometry, stream=self.stream)

    def attend(self, *arrays, **options):
        return self.api.attend_mlx(*arrays, **options, stream=self.stream)

    def fold(self, partial):
        return self.api.fold_mlx(partial, stream=self.stream)

    def combine(self, partials):
        return self.api.combine_mlx(partials, stream=self.stream)


class CUDABackend(Backend):
    """The Triton kernels on the current CUDA device; ``tile_size`` forces tiled localization."""

    GUARD = 64
    near, rounds_queries = 2**-6, True  # Tensor cores take queries and weights in 16 bits.

    def __init__(self, tile_size: int | None = None) -> None:
        import torch

        from silkern import cuda

        self.torch, self.api, self.tile_size = torch, cuda, tile_size
        self.name = ARMS[bool(tile_size)]
        self.device = torch.cuda.get_device_name()
        self.metadata = {"torch": torch.__version__, "triton": cuda.triton.__version__}

    def array(self, data, dtype="int32", layout=0):
        array = self.torch.tensor(data, dtype=getattr(self.torch, dtype), device="cuda")
        # The kernels need contiguous memory; the other layout starts inside a larger buffer.
        return self.torch.cat([array[:1], array])[1:] if layout else array

    def cache(self, keys, values, dtype, layout=0):
        cache = super().cache(keys, values, dtype)
        if layout:  # Side by side in one tensor, so the rows of each lie apart.
            cache = self.torch.cat(cache, -1).split([x.shape[-1] for x in cache], -1)
        return cache

    def tolist(self, array):
        return array.tolist()

    def divisions(self, cell, segments):
        members, chains = cell.heads // cell.groups, CHAINS * segments
        ways = [dict(shared=n, parts=chains // leaves) for n, leaves in ((1, 8), (2, 4), (4, 2), (8, 1))
                if n < 2 * members and leaves <= chains]
        if getattr(self.torch, cell.dtype) in self.api._product_dtypes(self.torch):
            ways += [dict(portable=False, parts=chains // leaves)
                     for leaves in (1, 2, 4, 8) if leaves <= chains]
        return ways

    def localize(self, *arrays, **geometry):
        return self.api.localize_cuda(*arrays, **geometry, tile_size=self.tile_size)

    def attend(self, *arrays, **options):
        return self.api.attend_cuda(*arrays, **options)

    def fold(self, partial):
        return self.api.fold_cuda(partial)

    def combine(self, partials):
        return self.api.combine_cuda(partials)

    def _guarded(self, shape, dtype):
        """A buffer inside a larger one, so that a write past either end leaves a mark."""
        size = math.prod(shape)
        whole = self.torch.full((size + 2 * self.GUARD,), 7, dtype=dtype, device="cuda")
        return whole[self.GUARD : self.GUARD + size].view(shape), whole

    def extra(self, fixture: Fixture) -> dict[str, bool]:
        """``replay``: a captured graph follows inputs rewritten in place. ``allocation``: with
        the caller's buffers no launch allocates. ``guards``: nothing is written past them."""
        torch, cell = self.torch, fixture.cell
        fixtures = [Fixture(cell, fixture.seed + 7919), fixture]
        staged, wanted = [], []
        for each in fixtures:
            table, keys, values = each.split(1, 0)
            staged.append([
                self.array(x, dtype) for x, dtype in (
                    (each.req_ids, "int32"), (table, "int32"), (each.tokens, "int32"),
                    (each.queries, "float32"), (keys, cell.dtype), (values, cell.dtype))])
            chosen = reference.localize_reference(
                each.req_ids, table, each.tokens, dcp_size=1, dcp_rank=0, **cell.geometry)
            wanted.append(reference.combine_reference(
                [reference.attend_reference(each.queries, keys, values, *chosen)]))
        bound = [x.clone() for x in staged[1]]
        part = (cell.strands, cell.batch, cell.heads)
        tile = self.tile_size or self.api.DEFAULT_TILE
        shapes = [
            ((cell.batch, cell.width), torch.int32), ((cell.batch, cell.strands), torch.int32),
            (self.api.workspace_shape(cell.batch, cell.width, cell.strands, tile), torch.int32),
            ((*part, cell.value_dim), torch.float32), (part, torch.float32), (part, torch.float32),
            ((cell.batch, cell.heads, cell.value_dim), torch.float32),
        ]
        buffers, guarded = zip(*(self._guarded(*shape) for shape in shapes), strict=True)
        slots, counts, workspace, *partial, output = buffers

        def launch() -> None:
            self.api.localize_cuda(
                *bound[:3], dcp_size=1, dcp_rank=0, **cell.geometry, tile_size=self.tile_size,
                out=(slots, counts), workspace=workspace)
            state = self.api.attend_cuda(  # As in a large launch, where most heads share a program.
                *bound[3:], slots, counts, shared=8, out=reference.Partial(*partial))
            self.api.combine_cuda([state], out=output)

        launch()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        launch()
        steady = before == torch.cuda.memory_allocated() == torch.cuda.max_memory_allocated()
        graph = torch.cuda.CUDAGraph()
        gc.disable()  # Collecting a loaded Triton kernel would invalidate the capture.
        try:
            with torch.cuda.graph(graph):
                launch()
        finally:
            gc.enable()
        replayed = True
        for turn in (0, 1, 0):
            for tensor, values in zip(bound, staged[turn], strict=True):
                tensor.copy_(values)
            for buffer in buffers:
                buffer.fill_(-(2**31) if buffer.dtype == torch.int32 else math.nan)
            graph.replay()
            torch.cuda.synchronize()
            replayed &= _same(output.tolist(), wanted[turn])
        edges = [torch.cat([whole[: self.GUARD], whole[-self.GUARD :]]) for whole in guarded]
        return {"replay": replayed, "allocation": steady,
                "guards": all(bool((edge == 7).all()) for edge in edges)}


def cuda_unavailable() -> str | None:
    """Why CUDA cannot be checked here, or None."""
    from silkern.cuda import _load_torch

    try:
        torch = _load_torch()
    except SilkernError as exc:
        return str(exc)
    return None if torch.cuda.is_available() else "no CUDA device is available"


def conformance(
    cells: Sequence[Cell] = MATRIX, *, seed: int = 0, arms: Sequence[str] = ARMS,
    tile_size: int = 256,
) -> Report:
    """Check the CUDA kernels on the current device. Without one the report is a skip."""
    unknown = set(arms) - set(ARMS)
    if unknown or not arms:
        raise SilkernError(f"arms must be among {ARMS}")
    reason = cuda_unavailable()
    if reason:
        return Report("cuda", skipped=reason)
    reports = [
        run(CUDABackend(tile_size if arm == "tiled_stable" else None), cells, seed=seed)
        for arm in ARMS if arm in arms
    ]
    return _joined("cuda", reports)


def conformance_mlx(cells: Sequence[Cell] = MATRIX, *, seed: int = 0) -> Report:
    """Check Metal, and MLX's CPU path for localization. Without Metal the report is a skip,
    but the CPU cells still run and are listed."""
    try:
        backends = [MLXBackend(metal=False)]
    except SilkernError as exc:
        return Report("mlx", skipped=str(exc))
    metal = backends[0].mx.metal.is_available()
    if metal:
        backends.append(MLXBackend(metal=True))
    report = _joined("mlx", [run(backend, cells, seed=seed) for backend in backends])
    return report if metal else replace(report, skipped="no Metal GPU; attention was not checked")


def _joined(name: str, reports: Sequence[Report]) -> Report:
    cells = [cell for report in reports for cell in report.cells]
    return replace(reports[-1], backend=name, cells=cells)


def _command_line(
    name: str, check: Callable[..., Report], argv: Sequence[str] | None, *, cuda: bool = False
) -> int:
    parser = argparse.ArgumentParser(
        prog=name, description=__doc__.split("\n", 1)[0],
        epilog="Exits 0 when every cell passed or the backend is unavailable, 1 when a cell "
               "failed, and 3 when --require-device finds no backend.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, help="rows per cell, instead of each cell's own")
    parser.add_argument("--json", action="store_true", help="print the whole report")
    parser.add_argument("--require-device", action="store_true")
    if cuda:
        parser.add_argument("--arm", action="append", choices=ARMS, help="repeatable")
        parser.add_argument("--tile-size", type=int, default=256, help="for tiled_stable")
    options = parser.parse_args(argv)
    more = {"arms": options.arm or ARMS, "tile_size": options.tile_size} if cuda else {}
    try:
        cells = MATRIX if options.batch is None else [replace(c, batch=options.batch) for c in MATRIX]
        report = check(cells, seed=options.seed, **more)
    except SilkernError as exc:
        parser.error(str(exc))
    print(json.dumps(report.to_dict(), indent=2) if options.json else report.summary())
    if any(not cell.ok for cell in report.cells):
        return 1
    return 3 if report.skipped and options.require_device else 0


def main(argv: Sequence[str] | None = None) -> int:
    """``silkern-verify``: check the CUDA backend."""
    return _command_line("silkern-verify", conformance, argv, cuda=True)


def main_mlx(argv: Sequence[str] | None = None) -> int:
    """``silkern-verify-mlx``: check the Apple silicon backend."""
    return _command_line("silkern-verify-mlx", conformance_mlx, argv)
