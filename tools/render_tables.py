"""Print the table of ``docs/report.md`` from the records in ``evidence/``.

    python tools/render_tables.py

``tests/test_docs.py`` fails when the report says anything else.
"""

from __future__ import annotations

import json
from pathlib import Path

EVIDENCE = Path(__file__).parents[1] / "evidence"


def layers(device: str) -> list[tuple[str, int, float, float]]:
    """Model, queries, and microseconds of a layer: with the faster way to gather, and SILKern."""
    rows = json.loads((EVIDENCE / f"cost-{device}.json").read_text())["layer"]
    return [
        (row["model"], row["batch"],
         min(arm["us"] for name, arm in row["arms"].items() if name != "silkern"),
         row["arms"]["silkern"]["us"])
        for row in rows
    ]


def layer_table() -> str:
    lines = ["| Model | Queries | Apple M5 Max | NVIDIA T4 |", "|---|---:|---:|---:|"]
    for (model, queries, *apple), (_, _, *nvidia) in zip(
            layers("apple-m5-max"), layers("nvidia-t4"), strict=True):
        cells = (f"{gathering:.0f} → {ours:.0f}" for gathering, ours in (apple, nvidia))
        lines.append("| " + " | ".join([model, str(queries), *cells]) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(layer_table())
