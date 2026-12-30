"""Print the table of ``docs/report.md``, and the speeds that its text quotes, from ``evidence/``.

    python tools/render_tables.py

``tests/test_docs.py`` fails when the report says anything else.
"""

from __future__ import annotations

import json
from pathlib import Path

EVIDENCE = Path(__file__).parents[1] / "evidence"
DEVICES = ("apple-m5-max", "nvidia-t4")


def record(device: str) -> dict:
    return json.loads((EVIDENCE / f"cost-{device}.json").read_text())


def layers(device: str) -> list[tuple[str, int, float, float]]:
    """Model, queries, and microseconds of a layer: gathering first, and SILKern."""
    return [
        (row["model"], row["batch"], row["arms"]["gather"]["us"], row["arms"]["silkern"]["us"])
        for row in record(device)["layer"]
    ]


def closest() -> str:
    """How many times as fast SILKern is as the faster way to call the framework's attention."""
    speeds = [
        min(arms["gather"]["us"], arms["gather_by_group"]["us"]) / arms["silkern"]["us"]
        for device in DEVICES for arms in (row["arms"] for row in record(device)["layer"])]
    return f"{min(speeds):.1f} to {max(speeds):.1f} times"


def narrowed() -> str:
    """SILKern's lead with eight queries on the T4, over MLX LM's call and over the faster one."""
    arms = [row["arms"] for row in record("nvidia-t4")["layer"] if row["batch"] == 8]
    spans = (
        [min(arm[name]["us"] for name in names) / arm["silkern"]["us"] for arm in arms]
        for names in (("gather",), ("gather", "gather_by_group")))
    return " to ".join(f"{min(x):.1f}–{max(x):.1f} times" for x in spans)


def latent() -> str:
    """What gathering takes of SILKern's time if 128 heads share one key, for eight queries."""
    (apple, nvidia) = (
        round(100 * row["arms"]["gather_by_group"]["us"] / row["arms"]["silkern"]["us"])
        for row in (record(device)["latent"][-1] for device in DEVICES))
    return f"{apple} % of the time on the M5 Max and {nvidia} % on the T4"


def layer_table() -> str:
    lines = ["| Model | Queries | Apple M5 Max | NVIDIA T4 |", "|---|---:|---:|---:|"]
    for (model, queries, *apple), (_, _, *nvidia) in zip(*map(layers, DEVICES), strict=True):
        cells = (f"{gathering:.0f} → {ours:.0f}" for gathering, ours in (apple, nvidia))
        lines.append("| " + " | ".join([model, str(queries), *cells]) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(layer_table(), closest(), narrowed(), latent(), sep="\n\n")
