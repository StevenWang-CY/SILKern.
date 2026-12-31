"""The verifier fails what it should: each broken backend trips the checks that cover it."""

from __future__ import annotations

import json
import random
from unittest.mock import patch

import pytest

from silkern import SilkernError, conformance, conformance_mlx, float32, verify
from silkern.cuda import FEW_ROWS
from silkern.reference import Partial
from silkern.verify import MATRIX, Backend, Cell

CELLS = (Cell(width=90, strands=8), next(c for c in MATRIX if c.heads // c.groups == 8),
         next(c for c in MATRIX if c.width > 40 and c.key_dim == 256))


class Shuffled(Backend):
    """Atomic slot reservation: the right set, in whatever order the writers arrive."""

    def localize(self, *arrays, **geometry):
        slots, counts = super().localize(*arrays, **geometry)
        for row, lengths in zip(slots, counts, strict=True):
            start = 0
            for length in lengths:
                row[start : start + length] = random.sample(row[start : start + length], length)
                start += length
        return slots, counts


class OneStrandPerRank(Backend):
    """The usual practice: a rank reduces all it owns, then the ranks merge."""

    def attend(self, queries, keys, values, slots, counts, **options):
        whole = [[sum(lengths)] for lengths in counts]
        return super().attend(queries, keys, values, slots, whole, **options)


class NeighboursFirst(Backend):
    """Folds rank 0 with rank 1 before rank 0 with rank n/2."""

    def combine(self, partials):
        if len(partials) == 4:
            partials = [partials[i] for i in (0, 2, 1, 3)]
        return super().combine(partials)


class NextSlot(Backend):
    """Reads one slot too far, which is NaN or another token's row."""

    def attend(self, queries, keys, values, slots, counts, **options):
        moved = [[slot if slot < 0 else min(slot + 1, len(keys) - 1) for slot in row] for row in slots]
        return super().attend(queries, keys, values, moved, counts, **options)


class BatchDependent(Backend):
    """Off by one unit in the last place when a row is computed alone."""

    def attend(self, queries, *arrays, **options):
        partial = super().attend(queries, *arrays, **options)
        if len(queries) > 1:
            return partial
        nudged = [[[[v * (1 + 2**-23) for v in head] for head in row] for row in part]
                  for part in partial.values]
        return partial._replace(values=nudged)


class LayoutShows(Backend):
    """Off by one unit in the last place when its arrays lie in memory in another way."""

    def array(self, data, dtype="int32", layout=0):
        self.layout = layout
        return super().array(data, dtype, layout)

    def attend(self, *arrays, **options):
        partial = super().attend(*arrays, **options)
        nudge = 1 + self.layout * 2**-23
        return partial._replace(values=[[[[v * nudge for v in head] for head in row] for row in part]
                                        for part in partial.values])


class Flaky(Backend):
    """Ignores new inputs and replays its first answer."""

    seen = None

    def combine(self, partials):
        self.seen = self.seen or super().combine(partials)
        return self.seen


class Unmapped(Backend):
    """Takes a block that is not mapped for the first one."""

    def localize(self, req_ids, block_table, tokens, **geometry):
        table = [[max(block, 0) for block in row] for row in block_table]
        return super().localize(req_ids, table, tokens, **geometry)


class Unsettled(Backend):
    """Keeps what is left of a value after its weight has all but vanished."""

    def combine(self, partials):
        with patch("silkern.reference.settle", lambda x: x):
            return super().combine(partials)


class HeavyTail(Backend):
    """Gets small weights wrong: logits have to differ by a lot to show it."""

    def attend(self, *arrays, **options):
        def power(n):
            return 1.0 if -58 < n < -35 else float32.power_of_two(n)

        with patch("silkern.reference.power_of_two", power):
            return super().attend(*arrays, **options)


class ManyHeads(Backend):
    """Goes wrong only when more than four heads share their keys and values."""

    def attend(self, queries, keys, *arrays, **options):
        partial = super().attend(queries, keys, *arrays, **options)
        if len(queries[0]) // len(keys[0]) <= 4:
            return partial
        return partial._replace(weight=[[[2 * w for w in row] for row in part] for part in partial.weight])


class ForgetsWhatFollows(Backend):
    """Drops all but 32 tokens of a strand, two chains of sixteen, if its keys are long."""

    def attend(self, queries, keys, values, slots, counts, **options):
        if len(keys[0][0]) < 256:
            return super().attend(queries, keys, values, slots, counts, **options)
        rows = []
        for row, lengths in zip(slots, counts, strict=True):
            start, kept = 0, []
            for length in lengths:
                kept += row[start : start + min(length, 32)]
                start += length
            rows.append(kept + [-1] * (len(row) - len(kept)))
        few = [[min(length, 32) for length in lengths] for lengths in counts]
        return super().attend(queries, keys, values, rows, few, **options)


class FourAtOnce(Backend):
    """Goes wrong only when a program reduces four heads, which no launch of this size does by itself."""

    def divisions(self, cell, segments):
        return [dict(shared=n) for n in (1, 2, 4, 8)]

    def attend(self, *arrays, shared=None):
        partial = super().attend(*arrays)
        if shared != 4:
            return partial
        return partial._replace(weight=[[[2 * w for w in row] for row in part] for part in partial.weight])


class OneKind(Backend):
    """With ``portable=False``, too, every bit is the reference's."""

    def divisions(self, cell, segments):
        return [dict(portable=False)]

    def attend(self, *arrays, portable=True):
        partial = super().attend(*arrays)
        if portable:
            return partial
        change = self.change(len(partial.weight))
        return partial._replace(
            weight=[[[w * change for w in row] for row in part] for part in partial.weight])

    def change(self, segments):
        return 1.0


class RanksShow(OneKind):
    """The sum of the weights follows the number of threads, and that the number of ranks."""

    def change(self, segments):
        return 1 + segments * 2**-20


class AloneShows(OneKind):
    """Other bits when a row is computed alone, and only with ``portable=False``."""

    def attend(self, queries, *arrays, portable=True):
        partial = super().attend(queries, *arrays, portable=portable)
        if portable or len(queries) > 1:
            return partial
        return partial._replace(weight=[[[w * (1 + 2**-20) for w in row] for row in part]
                                        for part in partial.weight])


class FarOff(OneKind):
    """The same bits everywhere, but the wrong ones."""

    def change(self, segments):
        return 1.5


@pytest.mark.parametrize("mutant, caught", [
    (Backend, set()),
    (Unmapped, {"localize", "attention"}),
    (Unsettled, {"attention"}),
    (HeavyTail, {"attention"}),
    (ManyHeads, {"attention"}),
    (ForgetsWhatFollows, {"attention"}),
    (FourAtOnce, {"divided"}),
    (OneKind, set()),
    (RanksShow, {"one_kind"}),
    (FarOff, {"one_kind"}),
    (AloneShows, {"one_kind"}),
    (Shuffled, {"localize", "attention", "degrees", "repeat"}),
    (OneStrandPerRank, {"attention", "degrees"}),
    (NeighboursFirst, {"attention", "degrees", "folded"}),
    (NextSlot, {"attention", "batch"}),
    (BatchDependent, {"batch"}),
    (LayoutShows, {"repeat"}),
    (Flaky, {"batch"}),
])
def test_each_mutant_trips_its_checks(mutant, caught) -> None:
    report = verify.run(mutant(), CELLS)
    failed = {name for cell in report.cells for name, passed in cell.checks.items() if not passed}
    assert caught <= failed and bool(report) is (not caught), report.summary()


def test_an_error_belongs_to_its_cell() -> None:
    class Broken(Backend):
        def fold(self, partial: Partial) -> Partial:
            raise RuntimeError("lost the device")

    report = verify.run(Broken(), CELLS[:1])
    assert report.cells[0].error == "RuntimeError: lost the device"
    assert "FAIL reference: RuntimeError: lost the device" in report.summary()


def test_a_sweep_needs_cells() -> None:
    for cells in ([], [dict(width=1)]):
        with pytest.raises(SilkernError):
            verify.run(Backend(), cells)


def test_the_matrix_has_few_and_many_rows_and_heads() -> None:
    """The CUDA backend has a way to localize each number of rows. Both backends have a kernel for
    each number of heads that share a program, and load rows of 256 channels or more ahead."""
    batches = [cell.batch for cell in MATRIX]
    assert min(batches) <= FEW_ROWS < max(batches)
    assert {min(cell.heads // cell.groups, 8) for cell in MATRIX} >= {1, 2, 4, 8}
    crowded = [cell for cell in MATRIX if cell.heads // cell.groups >= 8]
    assert {(c.key_dim >= 256, c.value_dim >= 256) for c in crowded} == {(False, False), (True, True)}
    long = [c for c in crowded if c.width > 48 * c.strands]  # A chain of tensor cores takes 16 of every 32.
    assert {(c.key_dim >= 256, c.dtype) for c in long} == {(False, "float16"), (True, "bfloat16")}


@pytest.mark.mlx
@pytest.mark.parametrize("cell", MATRIX, ids=lambda cell: f"{cell.width}-{cell.dtype}")
def test_apple_silicon_conforms(cell) -> None:
    pytest.importorskip("mlx.core")
    report = conformance_mlx([cell])
    assert all(cell.ok for cell in report.cells), report.summary()


@pytest.mark.gpu
@pytest.mark.parametrize("cell", MATRIX, ids=lambda cell: f"{cell.width}-{cell.dtype}")
def test_cuda_conforms(cell) -> None:
    report = conformance([cell])
    if report.skipped:
        pytest.skip(report.skipped)
    assert report, report.summary()


def test_command_line(capsys, monkeypatch) -> None:
    def check(passed, skipped=None):
        cells = [] if skipped else [verify.CellReport("reference", {"width": 1}, {"localize": passed})]
        return lambda cells_, **_: verify.Report("reference", cells=cells, skipped=skipped)

    def status(check, *argv):
        monkeypatch.setattr(verify, "conformance", check)
        return verify.main(argv)

    assert status(check(True)) == 0
    assert status(check(False)) == 1
    assert status(check(True, "no device")) == 0
    assert status(check(True, "no device"), "--require-device") == 3
    capsys.readouterr()
    assert status(check(True), "--json") == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    for wrong in (("--arm", "atomic"), ("--batch", "0")):
        with pytest.raises(SystemExit) as usage:
            status(check(True), *wrong)
        assert usage.value.code == 2


def test_command_line_options_reach_the_sweep(monkeypatch) -> None:
    seen = {}

    def check(cells, **options):
        seen.update(options, batches={cell.batch for cell in cells})
        return verify.Report("cuda", skipped="recorded")

    monkeypatch.setattr(verify, "conformance", check)
    assert verify.main(["--arm", "row_stable", "--tile-size", "256", "--batch", "2"]) == 0
    assert seen == {"seed": 0, "arms": ["row_stable"], "tile_size": 256, "batches": {2}}
