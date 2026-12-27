"""Does the text a model writes depend on how many ranks hold its KV cache?

Runs greedy sparse-attention decoding of a real Qwen3 checkpoint with the cache split
over 1, 2, 4 and 8 ranks. All ranks run on this GPU, one after another, each with its
own block table and physical blocks; everything outside attention is shared, so the
reduction across ranks is the only thing that changes. Two reductions are compared:

``strands``   32 strands folded in half, whatever the degree
``per-rank``  one partial result per rank, the usual practice

    python -m bench.decode MODEL_DIR PROMPTS.jsonl --output decode.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from silkern.mlx import attend_mlx, combine_mlx, localize_mlx

BLOCK_SIZE = 64


class Qwen3:
    """The parts of Qwen3 a decode step needs, from a local Hugging Face snapshot."""

    def __init__(self, path: Path) -> None:
        self.config = json.loads((path / "config.json").read_text())
        self.weights: dict[str, mx.array] = {}
        for shard in sorted(path.glob("*.safetensors")):
            self.weights.update(mx.load(str(shard)))
        self.heads = self.config["num_attention_heads"]
        self.groups = self.config["num_key_value_heads"]
        self.dim = self.config["head_dim"]
        self.layers = self.config["num_hidden_layers"]
        half = mx.arange(0, self.dim, 2, dtype=mx.float32) / self.dim
        self.frequencies = mx.power(self.config["rope_theta"], -half)

    def norm(self, x: mx.array, name: str) -> mx.array:
        return mx.fast.rms_norm(x, self.weights[f"{name}.weight"], self.config["rms_norm_eps"])

    def linear(self, x: mx.array, name: str) -> mx.array:
        return x @ self.weights[f"{name}.weight"].T

    def rotate(self, x: mx.array, positions: mx.array) -> mx.array:
        """Rotary embedding; ``x`` is ``(tokens, heads, dim)`` with one position per token."""
        angle = positions[:, None].astype(mx.float32) * self.frequencies[None]
        cos, sin = mx.cos(angle)[:, None], mx.sin(angle)[:, None]
        a, b = mx.split(x.astype(mx.float32), 2, axis=-1)
        return mx.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1).astype(x.dtype)

    def project(self, x: mx.array, layer: str, positions: mx.array) -> tuple:
        h, at = self.norm(x, f"{layer}.input_layernorm"), f"{layer}.self_attn"
        q, k, v = (
            self.linear(h, f"{at}.{name}_proj").reshape(len(x), -1, self.dim) for name in "qkv"
        )
        return (self.rotate(self.norm(q, f"{at}.q_norm"), positions),
                self.rotate(self.norm(k, f"{at}.k_norm"), positions), v)

    def finish(self, x: mx.array, y: mx.array, layer: str) -> mx.array:
        x = x + self.linear(y.reshape(len(x), -1).astype(x.dtype), f"{layer}.self_attn.o_proj")
        h, mlp = self.norm(x, f"{layer}.post_attention_layernorm"), f"{layer}.mlp"
        gate = self.linear(h, f"{mlp}.gate_proj")
        return x + self.linear(gate * mx.sigmoid(gate) * self.linear(h, f"{mlp}.up_proj"),
                               f"{mlp}.down_proj")

    def next_token(self, x: mx.array) -> mx.array:
        h = self.norm(x, "model.norm")
        return mx.argmax(h @ self.weights["model.embed_tokens.weight"].T, axis=-1)

    def prefill(self, tokens: list[int]) -> tuple[list[tuple[mx.array, mx.array]], int]:
        """Dense attention over the prompt: each layer's keys and values, and the next token."""
        x = self.weights["model.embed_tokens.weight"][mx.array(tokens)]
        positions, cache = mx.arange(len(tokens)), []
        for i in range(self.layers):
            q, k, v = self.project(x, f"model.layers.{i}", positions)
            y = mx.fast.scaled_dot_product_attention(
                *(a.transpose(1, 0, 2)[None] for a in (q, k, v)), scale=self.dim**-0.5, mask="causal"
            )
            x = self.finish(x, y[0].transpose(1, 0, 2), f"model.layers.{i}")
            cache.append((k, v))
        token = self.next_token(x[-1:])
        mx.eval(cache, token)
        return cache, token.item()


class SplitCache:
    """Where each token of each request lives once ``ranks`` share the cache."""

    def __init__(self, requests: int, length: int, ranks: int, seed: int = 0) -> None:
        self.ranks = ranks
        self.width = -(-length // (ranks * BLOCK_SIZE))
        blocks = np.random.default_rng(seed + ranks).permutation(requests * self.width)
        # Rank r owns the r-th share of the physical blocks, in an order of its own.
        self.tables = np.stack([
            np.roll(blocks, r).reshape(requests, self.width) + r * requests * self.width
            for r in range(ranks)
        ]).astype(np.int32)
        self.slots = ranks * requests * self.width * BLOCK_SIZE

    def slot(self, requests: np.ndarray, tokens: np.ndarray) -> mx.array:
        local = tokens // self.ranks
        block = self.tables[tokens % self.ranks, requests, local // BLOCK_SIZE]
        return mx.array(block * BLOCK_SIZE + local % BLOCK_SIZE)


def attention(q, keys, values, tables, tokens, *, strands: int | None) -> mx.array:
    """What the ranks compute together: one partial each, then the combined output."""
    requests, ranks = mx.arange(len(q), dtype=mx.int32), len(tables)
    return combine_mlx([
        attend_mlx(q, keys, values, *localize_mlx(
            requests, table, tokens, block_size=BLOCK_SIZE, dcp_size=ranks, dcp_rank=rank,
            strands=strands,
        ))
        for rank, table in enumerate(tables)
    ])


def gathered(q, keys, values, tables, tokens, *, strands: None) -> mx.array:
    """One rank with MLX's own attention, which needs the selected keys and values copied out."""
    slots, counts = localize_mlx(
        mx.arange(len(q), dtype=mx.int32), tables[0], tokens, block_size=BLOCK_SIZE,
        dcp_size=1, dcp_rank=0,
    )
    mask = mx.arange(tokens.shape[1])[None] < counts[:, None]
    k, v = (mx.take(x, mx.maximum(slots, 0), axis=0).transpose(0, 2, 1, 3) for x in (keys, values))
    return mx.fast.scaled_dot_product_attention(
        q[:, :, None], k, v, scale=q.shape[-1] ** -0.5, mask=mask[:, None, None]
    )[:, :, 0]


def decode(model: Qwen3, prefilled: list, *, ranks: int, strands: int | None, steps: int,
           width: int, attend=attention) -> tuple[np.ndarray, float]:
    """Greedy tokens ``(requests, steps)`` and seconds per step after the first few."""
    lengths = np.array([cache[0][0].shape[0] for cache, _ in prefilled])
    requests, capacity = len(prefilled), int(lengths.max()) + steps + 1
    split = SplitCache(requests, capacity, ranks)
    tables = [mx.array(table) for table in split.tables]
    row, token = (np.concatenate(x) for x in zip(
        *((np.full(n, i), np.arange(n)) for i, n in enumerate(lengths)), strict=True))
    where, dim, groups = split.slot(row, token), model.dim, model.groups
    physical, logical = [], []  # The selector scores one logical copy, the same at every degree.
    for i in range(model.layers):
        k, v = (mx.concatenate([cache[i][j] for cache, _ in prefilled]) for j in (0, 1))
        store = [mx.full((split.slots, groups, dim), mx.nan, dtype=k.dtype) for _ in "kv"]
        store[0][where], store[1][where] = k, v
        score = mx.zeros((requests, capacity, groups, dim), dtype=k.dtype)
        score[mx.array(row), mx.array(token)] = k
        physical.append(store)
        logical.append(score)
    mx.eval(physical, logical)

    index, heads = mx.arange(requests), model.heads // groups
    current, output, clock = mx.array([token for _, token in prefilled]), [], []
    for step in range(steps):
        started = time.perf_counter()
        position = lengths + step
        now, where = mx.array(position), split.slot(np.arange(requests), position)
        x = model.weights["model.embed_tokens.weight"][current]
        future = mx.arange(capacity)[None] > now[:, None]
        for i in range(model.layers):
            q, k, v = model.project(x, f"model.layers.{i}", now)
            physical[i][0][where], physical[i][1][where] = k, v
            logical[i][index, now] = k
            # The selector: rank tokens by their largest logit over all heads.
            logits = q.reshape(requests, groups, heads, dim) @ logical[i].transpose(0, 2, 3, 1)
            score = mx.where(future, -mx.inf, logits.max(axis=(1, 2)))
            tokens = mx.argsort(-score, axis=1)[:, :width].astype(mx.int32)
            tokens = mx.where(mx.take_along_axis(future, tokens, axis=1), -1, tokens)
            y = attend(q, *physical[i], tables, tokens, strands=strands)
            x = model.finish(x, y, f"model.layers.{i}")
        output.append(current)
        current = model.next_token(x)
        mx.eval(current, physical, logical)
        clock.append(time.perf_counter() - started)
    return np.array(mx.stack(output, axis=1)), float(np.median(clock[4:] or clock))


def main() -> None:
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("prompts", type=Path, help="JSON lines with a `problem` field")
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--width", type=int, default=128, help="tokens the selector keeps")
    parser.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()

    model = Qwen3(options.model)
    tokenizer = Tokenizer.from_file(str(options.model / "tokenizer.json")).compile()
    problems = [json.loads(line)["problem"] for line in options.prompts.read_text().splitlines()]
    prefilled = [
        model.prefill(tokenizer.encode(
            f"<|im_start|>user\n{problem}<|im_end|>\n<|im_start|>assistant\n"
        ).ids)
        for problem in problems[: options.requests]
    ]
    report = {"model": options.model.name, "requests": options.requests, "steps": options.steps,
              "width": options.width, "batch": options.batch, "arms": {}}
    texts: dict[tuple[str, int], np.ndarray] = {}
    for arm, strands in (("strands", 32), ("per-rank", None)):
        for ranks in options.ranks:
            runs = [
                decode(model, prefilled[i : i + options.batch], ranks=ranks, strands=strands,
                       steps=options.steps, width=options.width)
                for i in range(0, options.requests, options.batch)
            ]
            texts[arm, ranks] = np.concatenate([tokens for tokens, _ in runs])
            same = np.cumprod(texts[arm, ranks] == texts[arm, options.ranks[0]], axis=1)
            report["arms"][f"{arm}/{ranks}"] = {
                "identical_after_step": same.sum(axis=0).tolist(),
                "seconds_per_step": float(np.median([seconds for _, seconds in runs])),
            }
            print(f"{arm:9s} {ranks} ranks: {int(same[:, -1].sum())}/{options.requests} generations "
                  f"identical to {options.ranks[0]} rank after {options.steps} tokens", flush=True)
    if options.output:
        options.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
