"""Print the table of ``docs/report.md`` from the records in ``evidence/``.

    python tools/render_tables.py

``tests/test_docs.py`` fails when the report says anything else.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

EVIDENCE = Path(os.environ.get("SILKERN_EVIDENCE_DIR") or Path(__file__).parents[1] / "evidence")


def layer_table() -> str:
    """Microseconds of one sparse-attention layer, gathering first and with SILKern."""
    apple, nvidia = (json.loads((EVIDENCE / f"cost-{name}.json").read_text())["layer"]
                     for name in ("apple-m5-max", "nvidia-t4"))
    lines = ["| Queries × tokens | Apple M5 Max | NVIDIA T4 |", "|---|---:|---:|"]
    for rows in zip(apple, nvidia, strict=True):
        name = f"{rows[0]['batch']} × {rows[0]['width']}"
        name += ", float32" if rows[0]["dtype"] == "float32" else ""
        cells = (f"{row['arms']['gather_sdpa']['us']:.0f} → {row['arms']['silkern']['us']:.0f}" for row in rows)
        lines.append("| " + " | ".join([name, *cells]) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(layer_table())
