"""Print what ``docs/report.md`` quotes from the records in ``evidence/``.

    python tools/render_tables.py

``tests/test_docs.py`` fails when the report says anything else.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

EVIDENCE = Path(os.environ.get("SILKERN_EVIDENCE_DIR") or Path(__file__).parents[1] / "evidence")


def layer_table(apple: dict, nvidia: dict) -> str:
    """Microseconds of one selected-attention layer, by shape, device and method."""
    lines = [
        "| Queries × tokens | M5 Max, gather first | M5 Max, SILKern | T4, gather first | T4, SILKern |",
        "|---|---:|---:|---:|---:|",
    ]
    for rows in zip(apple["layer"], nvidia["layer"], strict=True):
        name = f"{rows[0]['batch']} × {rows[0]['width']}"
        name += ", float32" if rows[0]["dtype"] == "float32" else ""
        times = [row["arms"][arm]["us"] for row in rows for arm in ("gather_sdpa", "silkern")]
        lines.append("| " + " | ".join([name, *(f"{t:.0f}" for t in times)]) + " |")
    return "\n".join(lines)


def strand_cost(record: dict) -> str:
    """What dividing a row into 32 strands adds to localizing it, over all shapes."""
    extra = [row["arms"]["silkern_32_strands"]["us"] - row["arms"]["silkern"]["us"]
             for row in record["localization"]]
    return f"{min(extra):.0f} to {max(extra):.0f} µs"


def quotes() -> tuple[str, ...]:
    apple, nvidia = (json.loads((EVIDENCE / f"cost-{name}.json").read_text())
                     for name in ("apple-m5-max", "nvidia-t4"))
    return (layer_table(apple, nvidia), f"{strand_cost(apple)} on the M5 Max",
            f"{strand_cost(nvidia)} on the T4")


if __name__ == "__main__":
    print(*quotes(), sep="\n\n")
