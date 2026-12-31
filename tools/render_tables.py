"""Write the numbers of ``evidence/`` into the documents that quote them: a table, and some sentences.

    python tools/render_tables.py

Only numbers change, so every function below also asserts what its words claim. A document must
have these words, and ``tests/test_docs.py`` fails when it has other numbers.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
#: Where the cost was measured.
DEVICES = "apple-m5-max", "nvidia-l4"
#: A number in a document, or the sign for one whose record is still missing.
NUMBER = r"(?:\d+(?:\.\d+)?|…)"


def record(name: str) -> dict:
    return json.loads((EVIDENCE / f"{name}.json").read_text())


def layers(device: str, kind: str = "layer") -> list[tuple[str, int, dict[str, float]]]:
    """Model, queries, and the microseconds of every arm. ``shown`` is SILKern in the chart."""
    rows = []
    for row in record(f"cost-{device}")[kind]:
        us = {name: arm["us"] for name, arm in row["arms"].items()}
        rows.append((row["model"], row["batch"], {**us, "shown": us["silkern_one_kind"]}))
    return rows


def layer_table() -> str:
    lines = ["| Model | Queries | Apple M5 Max | portable | NVIDIA L4 | portable |",
             "|---|---:|---:|---:|---:|---:|"]
    for (model, queries, apple), (_, _, nvidia) in zip(*map(layers, DEVICES), strict=True):
        cells = (f"{us['gather']:.0f} → {us['shown']:.0f} | {us['silkern']:.0f}" for us in (apple, nvidia))
        lines.append("| " + " | ".join([model, str(queries), *cells]) + " |")
    return "\n".join(lines)


def _span(ratios: Sequence[float]) -> str:
    assert min(ratios) > 1, "SILKern is not faster everywhere"
    return f"{min(ratios):.1f} to {max(ratios):.1f} times"


def _more(ratios: Sequence[float]) -> int:
    """The largest of these ratios, as per cent above one, rounded up."""
    assert max(ratios) > 1, "nothing takes longer"
    return math.ceil(100 * (max(ratios) - 1))


def setting() -> list[str]:
    """What the layers of the cost records have in common, and the type of the cache on each device."""
    rows = {device: record(f"cost-{device}")["layer"] for device in DEVICES}
    ((width, cached),) = {(row["width"], row["cached"]) for device in DEVICES for row in rows[device]}
    (apple,), (nvidia,) = ({row["dtype"] for row in rows[device]} for device in DEVICES)
    return [f"Every query selects {width} of the {cached} tokens in its cache",
            f"They are in {apple} on the M5 Max and in {nvidia} on the L4"]


def spread() -> str:
    """How far from the median the quartiles are at most."""
    apple, nvidia = (
        _more([ratio for row in record(f"cost-{device}")["layer"] for arm in row["arms"].values()
               for ratio in (arm["high_us"] / arm["us"], 2 - arm["low_us"] / arm["us"])])
        for device in DEVICES)
    return f"half of the evaluations lie within {apple} % of it on the M5 Max and within {nvidia} % on the L4"


def by_default() -> str:
    """SILKern with the same bits on both GPUs, against ``portable=False`` and against gathering first."""
    apple, nvidia = ([us for _, _, us in layers(device)] for device in DEVICES)
    longer = [_more([us["silkern"] / us["shown"] for us in rows]) for rows in (apple, nvidia)]
    return (f"By default, SILKern takes up to {longer[0]} % longer on the M5 Max and up to {longer[1]} % on the L4. "
            f"It is still {_span([us['gather'] / us['silkern'] for us in apple + nvidia])} as fast as gathering first")


def narrowed() -> str:
    """The layer for which another call of the framework's attention gains most, and SILKern's lead there."""
    where, leads = set(), []
    for device in DEVICES:
        model, queries, us = max(
            layers(device), key=lambda row: row[2]["gather"] / row[2]["gather_by_group"])
        assert us["gather_by_group"] < us["gather"], "nothing is gained"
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
    assert min(shares) < 100, "gathering is faster nowhere"
    return (f"With {apple[0]} and {apple[1]} queries, that takes {shares[0]} % of SILKern's time on the "
            f"M5 Max and {shares[1]} % on the L4")


def quotes() -> dict[str, list[str]]:
    """The passages that each document takes from the records."""
    decoded = record("decode-qwen3-1.7b")
    requests, steps, arms = decoded["requests"], decoded["steps"], decoded["arms"]
    assert all(arms[f"strands/{ranks}"]["identical_after_step"] == [requests] * steps
               for ranks in (1, 2, 4, 8)), "SILKern's text depends on the number of ranks"
    same = max(arms[f"per-rank/{ranks}"]["identical_after_step"][-1] for ranks in (2, 4, 8))
    step = _more([arms[f"strands/{ranks}"]["fastest_step_s"] / arms[f"per-rank/{ranks}"]["fastest_step_s"]
                  for ranks in (1, 2, 4, 8)])
    text = [f"With one sum per rank, at least {requests - same} of the {requests} generations change "
            f"within {steps} tokens. With SILKern none does",
            f"SILKern stays at {requests} of {requests} on 2, 4 and 8 ranks"]
    return {
        "README.md": [f"Qwen3-1.7B answers {requests} math problems", *text],
        "docs/report.md": [
            f"Qwen3-1.7B answers {requests} problems from MATH-500",
            f"attends only to the {decoded['width']} tokens with the largest attention logits", *text,
            f"the fastest decoding step takes at most {step} % longer",
            *setting(), layer_table(), spread(), by_default(), narrowed(), closest(), latent()],
        "evidence/README.md": [
            f"--steps {steps} --output FILE", f"of which the first {requests} are used"],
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
