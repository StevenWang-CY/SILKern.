"""How a KV cache is split: one validated description shared by every backend."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

from silkern.errors import LocalizationError

INT32_MAX = 2**31 - 1

#: Widest selection row a backend accepts.
MAX_ROW_WIDTH = 16384
#: Most strands a row can be divided into; also the count the examples use.
MAX_STRANDS = 32


def integer(name: str, value: object, low: int = 1, high: int = INT32_MAX) -> int:
    """``value`` as a Python int in ``[low, high]``; booleans and floats are rejected."""
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise LocalizationError(f"{name} must be an integer, not {type(value).__name__}")
    value = int(value)  # NumPy integers wrap around; Python integers do not.
    if not low <= value <= high:
        raise LocalizationError(f"{name} must be in [{low}, {high}], got {value}")
    return value


@dataclass(frozen=True, slots=True)
class Geometry:
    """One rank's view of a paged KV cache that ``dcp_size`` ranks share.

    Token ``t`` belongs to rank ``(t // dcp_interleave) % dcp_size``. ``strands``
    divides the tokens further, into ``(t // dcp_interleave) % strands``. Because
    ``dcp_size`` divides ``strands``, a strand never spans two ranks, and its
    tokens are the same at every degree of parallelism.
    """

    block_size: int
    dcp_size: int
    dcp_rank: int
    dcp_interleave: int
    strands: int

    @classmethod
    def of(
        cls, *, block_size: int, dcp_size: int, dcp_rank: int,
        dcp_interleave: int = 1, strands: int | None = None,
    ) -> Geometry:
        block_size = integer("block_size", block_size)
        dcp_size = integer("dcp_size", dcp_size)
        dcp_rank = integer("dcp_rank", dcp_rank, 0, dcp_size - 1)
        dcp_interleave = integer("dcp_interleave", dcp_interleave)
        integer("dcp_size * dcp_interleave", dcp_size * dcp_interleave)
        if block_size % dcp_interleave:
            raise LocalizationError("block_size must be divisible by dcp_interleave")
        if strands is None:
            strands = dcp_size
        else:
            strands = integer("strands", strands, 1, MAX_STRANDS)
            if strands & (strands - 1) or strands % dcp_size:
                raise LocalizationError(
                    f"strands must be a power of two divisible by dcp_size={dcp_size}, got {strands}"
                )
        return cls(block_size, dcp_size, dcp_rank, dcp_interleave, strands)

    @property
    def segments(self) -> int:
        """Strands this rank owns, and so segments in each localized row."""
        return self.strands // self.dcp_size
