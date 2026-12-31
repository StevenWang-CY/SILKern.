"""How a KV cache is split: one validated description shared by every backend."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

from silkern.errors import SilkernError

INT32_MAX = 2**31 - 1

#: Widest selection row a backend accepts.
MAX_ROW_WIDTH = 16384
#: Most strands a row can be divided into; also the count the examples use.
MAX_STRANDS = 32


def integer(name: str, value: object, low: int = 1, high: int = INT32_MAX) -> int:
    """``value`` as a Python int in ``[low, high]``; booleans and floats are rejected."""
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise SilkernError(f"{name} must be an integer, not {type(value).__name__}")
    value = int(value)  # NumPy integers wrap around; Python integers do not.
    if not low <= value <= high:
        raise SilkernError(f"{name} must be in [{low}, {high}], got {value}")
    return value


def one_of(name: str, value: object, allowed: tuple[int, ...]) -> int:
    """``value`` as a Python int, if it is one of those that are ``allowed``."""
    value = integer(name, value, low=-INT32_MAX)
    if value not in allowed:
        raise SilkernError(f"{name} must be {', '.join(map(str, allowed[:-1]))} or {allowed[-1]}")
    return value


@dataclass(frozen=True, slots=True)
class Geometry:
    """One rank's view of a paged KV cache that ``dcp_size`` ranks share.

    Runs of ``dcp_interleave`` tokens are dealt out in turn: run ``i`` belongs to rank
    ``i % dcp_size``. Strands divide the tokens further, first by ``i % max_ranks``. If
    there are more strands than that, :attr:`split` of them share every run, and token
    ``t`` belongs to number ``t % split``. Because ``dcp_size`` divides ``max_ranks``, a
    strand never spans two ranks, and its tokens are the same at every degree of
    parallelism.
    """

    block_size: int
    dcp_size: int
    dcp_rank: int
    dcp_interleave: int
    strands: int
    max_ranks: int

    @classmethod
    def of(
        cls, *, block_size: int, dcp_size: int, dcp_rank: int,
        dcp_interleave: int = 1, strands: int | None = None, max_ranks: int | None = None,
    ) -> Geometry:
        block_size = integer("block_size", block_size)
        dcp_size = integer("dcp_size", dcp_size)
        dcp_rank = integer("dcp_rank", dcp_rank, 0, dcp_size - 1)
        dcp_interleave = integer("dcp_interleave", dcp_interleave)
        integer("dcp_size * dcp_interleave", dcp_size * dcp_interleave)
        if block_size % dcp_interleave:
            raise SilkernError("block_size must be divisible by dcp_interleave")
        if strands is None:
            if max_ranks is not None:
                raise SilkernError("max_ranks needs strands")
            strands = max_ranks = dcp_size
        else:
            strands = integer("strands", strands, 1, MAX_STRANDS)
            if strands & (strands - 1) or strands % dcp_size:
                raise SilkernError(
                    f"strands must be a power of two divisible by dcp_size={dcp_size}, got {strands}"
                )
            max_ranks = strands if max_ranks is None else integer("max_ranks", max_ranks, 1, strands)
            if strands % max_ranks or max_ranks % dcp_size:
                raise SilkernError(
                    f"max_ranks must divide strands={strands} and be divisible by "
                    f"dcp_size={dcp_size}, got {max_ranks}"
                )
            if dcp_interleave % (strands // max_ranks):
                raise SilkernError(
                    f"{strands // max_ranks} strands cannot share a run of {dcp_interleave} tokens: "
                    "dcp_interleave must be divisible by strands / max_ranks"
                )
        return cls(block_size, dcp_size, dcp_rank, dcp_interleave, strands, max_ranks)

    @property
    def segments(self) -> int:
        """Strands this rank owns, and so segments in each localized row."""
        return self.strands // self.dcp_size

    @property
    def split(self) -> int:
        """Strands that share every run of ``dcp_interleave`` tokens."""
        return self.strands // self.max_ranks
