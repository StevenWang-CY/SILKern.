"""What is specific to MLX: streams, threads, compilation, and input checks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

import silkern.mlx
from silkern import (
    MAX_ROW_WIDTH,
    Partial,
    SilkernError,
    attend_mlx,
    combine_mlx,
    fold_mlx,
    localize_mlx,
    localize_reference,
)
from silkern.mlx import _divide

pytestmark = pytest.mark.mlx
mx = pytest.importorskip("mlx.core")
metal = pytest.mark.skipif(not mx.metal.is_available(), reason="no Metal GPU")

EXAMPLE = ([0], [[11, 2, 7, 5]], [[8, 5, 130, 7, -1, 262]])
GEOMETRY = dict(block_size=64, dcp_size=2, dcp_rank=0)


def _arrays(*lists):
    return [mx.array(x, dtype=mx.int32) for x in lists]


@pytest.fixture(params=["cpu", pytest.param("gpu", marks=metal)])
def device(request):
    return getattr(mx, request.param)


def test_without_a_stream_the_default_device_is_used_and_kept(device) -> None:
    before = mx.default_device()
    mx.set_default_device(device)
    try:
        slots, counts = localize_mlx(*_arrays(*EXAMPLE), **GEOMETRY)
        assert (slots.tolist(), counts.tolist()) == localize_reference(*EXAMPLE, **GEOMETRY)
        assert mx.default_device() == device
    finally:
        mx.set_default_device(before)


def test_positions_may_be_uint32_as_argsort_returns_them(device) -> None:
    arrays = [x.astype(mx.uint32) for x in _arrays(*EXAMPLE)]
    slots, counts = localize_mlx(*arrays, **GEOMETRY, stream=device)
    assert slots.dtype == mx.int32
    assert (slots.tolist(), counts.tolist()) == localize_reference(*EXAMPLE, **GEOMETRY)


def test_every_operation_names_its_stream(device) -> None:
    """The default device is one without streams here, so an operation left to it fails."""
    stream = mx.default_stream(device)
    with mx.stream(stream):
        arrays = _arrays(*EXAMPLE)
        query, cache = mx.ones((1, 2, 32)), mx.random.normal((800, 1, 32))
        mx.eval(arrays, query, cache)
    before = mx.default_device()
    mx.set_default_device(mx.Device(mx.cpu, 99))
    try:
        for strands in (None, 8):
            slots, counts = localize_mlx(*arrays, **GEOMETRY, strands=strands, stream=stream)
            assert (slots.tolist(), counts.tolist()) == localize_reference(
                *EXAMPLE, **GEOMETRY, strands=strands)
            if device == mx.gpu:
                partial = fold_mlx(attend_mlx(query, cache, cache, slots, counts, stream=stream),
                                   stream=stream)
                mx.eval(combine_mlx([partial, partial], stream=stream))
    finally:
        mx.set_default_device(before)


def test_each_worker_can_use_a_stream_of_its_own(device) -> None:
    stream = mx.new_thread_local_stream(device)
    ready = Barrier(3)

    def work(index: int) -> bool:
        table = [[index + 1, 9, 9, 9]]
        with mx.stream(stream):
            arrays = _arrays([0], table, EXAMPLE[2])
            mx.eval(arrays)
        ready.wait(timeout=20)
        slots, counts = localize_mlx(*arrays, **GEOMETRY, strands=4, stream=stream)
        mx.eval(slots, counts)
        return (slots.tolist(), counts.tolist()) == localize_reference(
            [0], table, EXAMPLE[2], **GEOMETRY, strands=4)

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert all(pool.map(work, range(3)))


@metal
def test_a_compiled_call_follows_new_values_and_new_shapes() -> None:
    compiled = mx.compile(lambda *a: localize_mlx(*a, **GEOMETRY, stream=mx.gpu))
    for tokens in ([[8, 5, 130]], [[0, 2, 4]], [[1, 1, 1], [6, -1, 6]], [[258] * 300]):
        req_ids = [0] * len(tokens)
        slots, counts = compiled(*_arrays(req_ids, EXAMPLE[1], tokens))
        assert (slots.tolist(), counts.tolist()) == localize_reference(
            req_ids, EXAMPLE[1], tokens, **GEOMETRY)


@metal
def test_a_shapeless_compile_is_refused() -> None:
    """MLX would replay the first call's shapes; the kernel has no output shapes to infer."""
    compiled = mx.compile(lambda *a: localize_mlx(*a, **GEOMETRY, stream=mx.gpu), shapeless=True)
    with pytest.raises(ValueError, match="infer"):
        mx.eval(compiled(*_arrays(*EXAMPLE)))


@metal
def test_a_large_batch_fits_the_dispatch_grid() -> None:
    batch = 2**23
    slots, counts = localize_mlx(
        mx.broadcast_to(mx.array([0]), (batch,)), mx.array([[0]]),
        mx.broadcast_to(mx.array([[0]]), (batch, 1)), **GEOMETRY)
    assert slots.shape == (batch, 1) and counts.shape == (batch,)  # Built, never evaluated.


@metal
@pytest.mark.parametrize("change", [
    dict(parts=8), dict(parts=16), dict(parts=32), dict(shared=1), dict(shared=2), dict(shared=4),
    dict(_ADDRESSABLE=0),
], ids=str)
def test_how_the_work_is_divided_changes_nothing_else(monkeypatch, change) -> None:
    """Where strands meet, which heads read together, and how wide an address is."""
    key = mx.random.key(3)
    queries, keys, values = (
        mx.random.normal(shape, key=k) for shape, k in zip(
            ((2, 10, 64), (512, 2, 64), (512, 2, 96)), mx.random.split(key, 3), strict=True))
    tokens = mx.random.randint(-5, 512, (2, 333), key=key)
    slots, counts = localize_mlx(mx.array([0, 0]), mx.arange(8)[None], tokens, block_size=64,
                                 dcp_size=1, dcp_rank=0, strands=32)
    default = combine_mlx([attend_mlx(queries, keys, values, slots, counts)])
    if "_ADDRESSABLE" in change:
        monkeypatch.setattr(silkern.mlx, "_ADDRESSABLE", change.pop("_ADDRESSABLE"))
    other = combine_mlx([attend_mlx(queries, keys, values, slots, counts, **change)])
    assert mx.array_equal(default, other).item()


def _divided(monkeypatch, *launch, gpu=(17, "s"), channels=128, **decided) -> tuple[int, int, int]:
    """Parts, heads that share, and chains, on a Max unless another GPU is named."""
    monkeypatch.setattr(silkern.mlx, "_architecture", lambda: gpu)
    return _divide(*launch, wide=2 * channels > 512, message=4 * channels + 8, **decided)


def test_a_launch_is_divided_by_its_size(monkeypatch) -> None:
    """On a Max, a launch wants 512 SIMD groups. A small one takes the two chains of a strand apart
    and then shares less; a wide one never keeps two chains or four heads in one SIMD group."""
    assert [_divided(monkeypatch, 1, *launch) for launch in (
        (96, 32), (64, 32), (32, 32), (8, 32), (3, 32), (384, 8), (256, 8), (64, 8), (1, 4))] == [
        (8, 4, 2), (4, 4, 2), (4, 4, 1), (4, 2, 1), (4, 1, 1), (4, 4, 2), (1, 4, 2), (1, 2, 1),
        (1, 1, 1)]
    assert [_divided(monkeypatch, 1, *launch, channels=512) for launch in ((128, 32), (4, 4))] == [
        (8, 2, 1), (1, 1, 1)]


def test_six_heads_go_two_at_a_time_and_seven_go_four(monkeypatch) -> None:
    """Four at a time would compute the last of six heads three times over, but of seven only twice."""
    assert [_divided(monkeypatch, 8, members, 32)[1] for members in (4, 5, 6, 7, 8, 9, 12)] == [
        4, 2, 2, 4, 4, 4, 4]


@pytest.mark.parametrize("gpu", [(17, "s"), (13, "s"), (14, "g"), (0, "")], ids=str)
@pytest.mark.parametrize("channels", [32, 128, 512, 1024, 2048, 8160])
def test_parts_that_one_batch_accepts_suit_every_batch(monkeypatch, gpu, channels) -> None:
    """Few parts need SIMD groups that take both chains of a strand."""
    def accepted(blocks: int, parts: int) -> bool:
        try:
            divided, shared, chains = _divided(
                monkeypatch, blocks, 4, 32, gpu=gpu, channels=channels, parts=parts)
        except SilkernError:
            return False
        units = 64 // chains // divided
        assert units <= (16 if gpu[0] >= 15 else 8)
        assert max(1, units // 2) * shared * (4 * channels + 8) <= 32768
        return divided == parts

    for parts in (1, 2, 4, 8, 16, 32):
        assert len({accepted(blocks, parts) for blocks in (1, 2, 8, 64, 512)}) == 1
    assert accepted(1, 4) is (channels <= 1024) and accepted(1, 32)


@metal
@pytest.mark.parametrize("width", [2048, 3000, 5000, 6000, 16384])
@pytest.mark.parametrize("groups", [8, 16])
def test_a_row_is_shared_by_eight_or_sixteen_simd_groups(monkeypatch, groups, width) -> None:
    """Before the M3, registers can limit a kernel to fewer than the threads of sixteen.

    A lane takes the tokens of a short row in one step, and those of a long one in several.
    """
    if groups == 16 and not silkern.mlx._large_threadgroups():
        pytest.skip("this GPU gets eight")
    monkeypatch.setattr(silkern.mlx, "_large_threadgroups", lambda: groups == 16)
    table = mx.random.permutation(64, key=mx.random.key(5)).reshape(2, -1).astype(mx.int32)
    tokens = mx.random.randint(-5, 2048, (2, width), key=mx.random.key(6))
    geometry = dict(block_size=64, dcp_size=2, dcp_rank=1, strands=32)
    slots, counts = localize_mlx(mx.array([1, 0]), table, tokens, **geometry, stream=mx.gpu)
    assert (slots.tolist(), counts.tolist()) == localize_reference(
        [1, 0], table.tolist(), tokens.tolist(), **geometry)


@metal
def test_wide_values_get_the_parts_they_need() -> None:
    """The chains of one part meet in 32 KB of threadgroup memory."""
    cache, rows = mx.ones((8, 1, 2048)), mx.array([[0, 1, 2]])
    slots, counts = localize_mlx(mx.array([0]), mx.array([[0]]), rows, block_size=8,
                                 dcp_size=1, dcp_rank=0, strands=32)
    inputs = cache[:1], cache, cache, slots, counts
    assert mx.array_equal(combine_mlx([attend_mlx(*inputs, scale=0.0)]), cache[:1]).item()
    decided = {name: pytest.importorskip("numpy").int64(n)
               for name, n in dict(parts=16, shared=1, chains=1).items()}
    assert mx.array_equal(combine_mlx(attend_mlx(*inputs, scale=0.0, **decided)), cache[:1]).item()
    for parts, message in ((4, "from 8 to 32"), (24, "power of two"), (4.0, "integer")):
        with pytest.raises(SilkernError, match=message):
            attend_mlx(*inputs, parts=parts)
    wide = mx.ones((8, 1, 8192))
    with pytest.raises(SilkernError, match="at most 8160"):
        attend_mlx(inputs[0], cache, wide, slots, counts)


@metal
def test_many_heads_can_share_one_latent_cache() -> None:
    """The shape of multi-head latent attention: one key and one value for all heads."""
    key = mx.random.key(4)
    queries = mx.random.normal((1, 24, 576), key=key)
    keys, values = (mx.random.normal((256, 1, d), key=key).astype(mx.bfloat16) for d in (576, 512))
    slots, counts = localize_mlx(mx.array([0]), mx.arange(4)[None], mx.arange(256)[None],
                                 block_size=64, dcp_size=1, dcp_rank=0, strands=32)
    got = combine_mlx([attend_mlx(queries, keys, values, slots, counts)])
    with mx.stream(mx.cpu):  # On an M5 GPU, MLX multiplies float32 matrices in reduced precision.
        logits = queries[0] @ keys[:, 0].T.astype(mx.float32) / 24
        want = mx.softmax(logits, axis=-1) @ values[:, 0].astype(mx.float32)
        mx.eval(want)
    assert mx.allclose(got[0], want, rtol=1e-4, atol=1e-5).item()


@pytest.mark.parametrize("index, replacement", [
    (0, [0]), (0, mx.array([0.0])), (0, mx.array([[0]])), (0, mx.array([0, 0])),
    (1, mx.array([0])), (1, mx.zeros((1, 0), dtype=mx.int32)), (1, mx.array([[0]], dtype=mx.int64)),
    (2, mx.array([[True]])), (2, mx.zeros((1, MAX_ROW_WIDTH + 1), dtype=mx.int32)),
])
def test_malformed_selections_are_refused(index, replacement) -> None:
    arrays = _arrays([0], [[0]], [[0]])
    arrays[index] = replacement
    with pytest.raises(SilkernError):
        localize_mlx(*arrays, **GEOMETRY)


@metal
@pytest.mark.parametrize("change", [
    dict(queries=mx.zeros((1, 2, 32), dtype=mx.int32)), dict(queries=mx.zeros((2, 2, 32))),
    dict(keys=mx.zeros((8, 1, 64))), dict(values=mx.zeros((9, 1, 32))),
    dict(values=mx.zeros((8, 1, 32), dtype=mx.float16)), dict(slots=mx.zeros((1, 4))),
    dict(counts=mx.zeros((2,), dtype=mx.int32)), dict(parts=2), dict(parts=0), dict(shared=3),
    dict(portable=None), dict(chains=3),
])
def test_malformed_attention_inputs_are_refused(change) -> None:
    good = dict(
        queries=mx.zeros((1, 2, 32)), keys=mx.zeros((8, 1, 32)), values=mx.zeros((8, 1, 32)),
        slots=mx.zeros((1, 4), dtype=mx.int32), counts=mx.array([4]))
    assert attend_mlx(**good).peak.shape == (1, 1, 2)
    with pytest.raises(SilkernError):
        attend_mlx(**{**good, **change})


@metal
def test_malformed_partials_are_refused() -> None:
    values, weight = mx.zeros((2, 1, 2, 32)), mx.zeros((2, 1, 2))
    good = Partial(values, weight, weight)
    assert mx.array_equal(combine_mlx(good), combine_mlx([good])).item()
    for bad in (good._replace(values=values.astype(mx.bfloat16)), good._replace(peak=weight[:1]),
                good._replace(weight=values), Partial(values[:1], weight[:1], weight[:1])):
        with pytest.raises(SilkernError):
            combine_mlx([good, bad])
    with pytest.raises(SilkernError):
        fold_mlx(Partial([[1.0]], [1.0], [0.0]))


def test_attention_on_a_cpu_stream_points_to_the_reference() -> None:
    zeros = mx.zeros((1, 1, 32))
    with pytest.raises(SilkernError, match="attend_reference"):
        attend_mlx(zeros, zeros, zeros, mx.array([[0]]), mx.array([1]), stream=mx.cpu)
    with pytest.raises(SilkernError):
        combine_mlx([Partial(zeros[None], zeros[..., 0], zeros[..., 0])], stream=mx.cpu)


def test_a_stream_must_be_one() -> None:
    with pytest.raises(SilkernError, match="stream"):
        localize_mlx(*_arrays(*EXAMPLE), **GEOMETRY, stream="gpu")
