"""Print the two tables of ``docs/report.md`` from the records in ``evidence/``.

    python tools/render_tables.py

``tests/test_docs.py`` fails when the report holds anything else.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

EVIDENCE = Path(os.environ.get("SILKERN_EVIDENCE_DIR") or Path(__file__).parents[1] / "evidence")
DEVICES = (("M5 Max", "cost-apple-m5-max.json"), ("T4", "cost-nvidia-t4.json"))
#: Column titles for each arm of a benchmark, in the order of the table.
ARMS = {
    "layer": (("gather_sdpa", "gather first"), ("silkern", "SILKern")),
    "localization": (("silkern", "one segment"), ("silkern_32_strands", "32 strands")),
}


def table(section: str, shape: str) -> str:
    """One row per shape and one column per device and arm, in microseconds."""
    records = [(device, json.loads((EVIDENCE / name).read_text())[section]) for device, name in DEVICES]
    arms = ARMS[section]
    lines = [
        "| " + " | ".join([shape, *(f"{device}, {title}" for device, _ in records for _, title in arms)]) + " |",
        "|---|" + "---:|" * (len(records) * len(arms)),
    ]
    for rows in zip(*(rows for _, rows in records), strict=True):
        name = f"{rows[0]['batch']} × {rows[0]['width']}"
        if rows[0].get("dtype") == "float32":
            name += ", float32"
        times = [row["arms"][arm]["us"] for row in rows for arm, _ in arms]
        lines.append("| " + " | ".join([name, *(f"{t:.0f}" if t >= 100 else f"{t:.1f}" for t in times)]) + " |")
    return "\n".join(lines)


def tables() -> tuple[str, str]:
    return table("layer", "Queries × tokens"), table("localization", "Rows × width")


if __name__ == "__main__":
    print(*tables(), sep="\n\n")
