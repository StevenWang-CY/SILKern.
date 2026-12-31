"""Write the numbers of ``evidence/`` into the documents that quote them: a table, and some sentences.

    python tools/render_tables.py

Only numbers change. A document must have the words of every passage below, and
``tests/test_docs.py`` fails when it has other numbers.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
#: Where the cost was measured, and the arm of SILKern that the table and the chart show for it.
DEVICES = {"apple-m5-max": "silkern", "nvidia-l4": "silkern_tensor_cores"}
#: A number in a document, or the sign for one whose record is still missing.
NUMBER = r"(?:\d+(?:\.\d+)?|…)"


def record(name: str) -> dict:
    return json.loads((EVIDENCE / f"{name}.json").read_text())


def layers(device: str, kind: str = "layer") -> list[tuple[str, int, dict[str, float]]]:
    """Model, queries, and the microseconds of every arm. ``shown`` is SILKern in table and chart."""
    rows = []
    for row in record(f"cost-{device}")[kind]:
        us = {name: arm["us"] for name, arm in row["arms"].items()}
        rows.append((row["model"], row["batch"], {**us, "shown": us[DEVICES[device]]}))
    return rows


def layer_table() -> str:
    lines = ["| Model | Queries | Apple M5 Max | NVIDIA L4 | L4, own arithmetic |",
             "|---|---:|---:|---:|---:|"]
    for (model, queries, apple), (_, _, nvidia) in zip(*map(layers, DEVICES), strict=True):
        cells = (f"{us['gather']:.0f} → {us['shown']:.0f}" for us in (apple, nvidia))
        lines.append("| " + " | ".join([model, str(queries), *cells, f"{nvidia['silkern']:.0f}"]) + " |")
    return "\n".join(lines)


def _span(ratios: Sequence[float]) -> str:
    assert min(ratios) > 1, "SILKern is slower somewhere, so the sentence is wrong"
    return f"{min(ratios):.1f} to {max(ratios):.1f} times"


def _more(ratios: Sequence[float]) -> int:
    """The largest of these ratios, as per cent above one, rounded up."""
    return math.ceil(100 * (max(ratios) - 1))


def setting() -> str:
    """What every layer of the cost records has in common."""
    ((width, cached),) = {(row["width"], row["cached"])
                          for device in DEVICES for row in record(f"cost-{device}")["layer"]}
    return f"Every query selects {width} of the {cached} tokens in its cache"


def spread() -> str:
    """How far from the median the quartiles are at most."""
    apple, nvidia = (
        _more([ratio for row in record(f"cost-{device}")["layer"] for arm in row["arms"].values()
               for ratio in (arm["high_us"] / arm["us"], 2 - arm["low_us"] / arm["us"])])
        for device in DEVICES)
    return f"half of the evaluations lie within {apple} % of it on the M5 Max and within {nvidia} % on the L4"


def own_arithmetic() -> str:
    """SILKern's own arithmetic on the L4, against tensor cores and against gathering first."""
    rows = [us for _, _, us in layers("nvidia-l4")]
    return (f"SILKern's own arithmetic takes up to {_more([us['silkern'] / us['shown'] for us in rows])} % "
            f"longer than tensor cores, and is {_span([us['gather'] / us['silkern'] for us in rows])} "
            "as fast as gathering first")


def narrowed() -> str:
    """The layer for which another call of the framework's attention gains most, and SILKern's lead there."""
    where, leads = set(), []
    for device in DEVICES:
        model, queries, us = max(
            layers(device), key=lambda row: row[2]["gather"] / row[2]["gather_by_group"])
        where.add((model, queries))
        leads.append(f"from {us['gather'] / us['shown']:.1f} to {us['gather_by_group'] / us['shown']:.1f}")
    ((model, queries),) = where
    return (f"This gains most for {model} with {queries} queries, where SILKern's lead shrinks {leads[0]} "
            f"times on the M5 Max and {leads[1]} times on the L4")


def closest() -> str:
    """How many times as fast SILKern is as the faster way to call the framework's attention."""
    speeds = [min(us["gather"], us["gather_by_group"]) / us["shown"]
              for device in DEVICES for _, _, us in layers(device)]
    return f"SILKern is still {_span(speeds)} as fast as the faster of the two calls"


def latent() -> str:
    """What gathering takes of SILKern's time if 128 heads share one key."""
    apple, nvidia = (layers(device, "latent")[-1] for device in DEVICES)
    shares = [round(100 * us["gather_by_group"] / us["shown"]) for _, _, us in (apple, nvidia)]
    return (f"With {apple[0]} and {apple[1]} queries, that takes {shares[0]} % of SILKern's time on the "
            f"M5 Max and {shares[1]} % on the L4")


def changed() -> str:
    """How many generations change if every rank has one sum: the fewest of all numbers of ranks."""
    decoded = record("decode-qwen3-1.7b")
    kept = max(arm["identical_after_step"][-1] for name, arm in decoded["arms"].items()
               if name.startswith("per-rank/") and name != "per-rank/1")
    return (f"With one sum per rank, at least {decoded['requests'] - kept} of the {decoded['requests']} "
            f"generations change within {decoded['steps']} tokens. With SILKern none does")


def step() -> str:
    """What the strands add to a decoding step."""
    arms = record("decode-qwen3-1.7b")["arms"]
    ratios = [arms[f"strands/{ranks}"]["fastest_step_s"] / arms[f"per-rank/{ranks}"]["fastest_step_s"]
              for ranks in (1, 2, 4, 8)]
    return f"the fastest decoding step takes at most {_more(ratios)} % longer"


def quotes() -> dict[str, list[str]]:
    """The passages that each document takes from the records."""
    decoded = record("decode-qwen3-1.7b")
    return {
        "README.md": [f"Qwen3-1.7B answers {decoded['requests']} math problems", changed()],
        "docs/report.md": [
            f"Qwen3-1.7B answers {decoded['requests']} problems from MATH-500",
            f"attends only to the {decoded['width']} tokens with the largest attention logits",
            changed(), step(), setting(), layer_table(), spread(), own_arithmetic(), narrowed(),
            closest(), latent()],
    }


def filled(text: str, passages: Sequence[str]) -> str:
    """``text`` with the numbers of these passages. Each has to be there once, broken into any lines."""
    for passage in passages:
        words = (r"\s+".join(map(re.escape, part.split(" "))) for part in
                 re.split(NUMBER, passage.replace("\n", " ")))
        numbers = iter(re.findall(NUMBER, passage))
        found = re.findall(NUMBER.join(f"(?:{part})" for part in words), text)
        if len(found) != 1:
            raise ValueError(f"a document must say once: {passage}")
        text = text.replace(found[0], re.sub(NUMBER, lambda _, numbers=numbers: next(numbers), found[0]))
    return text


if __name__ == "__main__":
    for name, passages in quotes().items():
        (ROOT / name).write_text(filled((ROOT / name).read_text(), passages))
        print(name, *passages, sep="\n\n", end="\n\n")
