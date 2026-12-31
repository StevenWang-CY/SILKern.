"""What is specific to CUDA: views, output buffers, gradients, and input checks."""

from __future__ import annotations

import gc

import pytest

from silkern import (
    MAX_ROW_WIDTH,
    Partial,
    SilkernError,
    attend_cuda,
    combine_cuda,
    cuda,
    fold_cuda,
    localize_cuda,
    localize_reference,
)
from silkern.cuda import workspace_shape
from silkern.verify import cuda_unavailable

pytestmark = pytest.mark.gpu
torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def _device() -> None:
    if reason := cuda_unavailable():
        pytest.skip(reason)


def _zeros(*shape, dtype=torch.float32, device="cuda"):
    return torch.zeros(shape, dtype=dtype, device=device)


def _attention(keys, values, **options):
    tokens = torch.randperm(len(keys), generator=torch.Generator().manual_seed(1))[None, :100]
    slots, counts = localize_cuda(
        _zeros(1, dtype=torch.int32), torch.arange(len(keys) // 64).int().cuda()[None],
        tokens.int().cuda(), block_size=64, dcp_size=1, dcp_rank=0, strands=32)
    queries = torch.randn(1, 8, keys.shape[-1], generator=torch.Generator().manual_seed(2)).cuda()
    return combine_cuda(attend_cuda(queries, keys, values, slots, counts, **options))


def test_a_cache_may_be_a_view_whose_rows_lie_apart() -> None:
    cache = torch.randn(2, 4, 512, 96).half().cuda()  # keys and values, heads before tokens
    keys, values = cache.transpose(1, 2)
    assert not keys.is_contiguous()
    assert torch.equal(_attention(keys, values), _attention(keys.contiguous(), values.contiguous()))
    latent = keys.contiguous()  # One vector holds the keys and, in its first channels, the values.
    first = latent[..., :64]
    assert torch.equal(_attention(latent, first), _attention(latent, first.contiguous()))


@pytest.mark.parametrize("value_dim", [96, 256])
def test_how_the_work_is_divided_changes_no_bit(value_dim) -> None:
    keys, values = (torch.randn(512, 1, dim).cuda() for dim in (64, value_dim))
    default = _attention(keys, values)
    for options in (*({"shared": n} for n in (1, 2, 4, 8)), *({"parts": n} for n in (8, 16, 32, 64))):
        assert torch.equal(_attention(keys, values, **options), default), options
    for options, message in (
        ({"shared": 3}, "1, 2, 4 or 8"), ({"parts": 4}, "from 8 to 64"), ({"parts": 24}, "power of two"),
        ({"parts": 8.0}, "integer"), ({"portable": False}, "in float16"), ({"portable": None}, "True or False"),
    ):
        with pytest.raises(SilkernError, match=message):
            _attention(keys, values, **options)
    for out in ((), (None,), _zeros(8, 8), Partial(*(_zeros(4, 1, 8, *d) for d in ((value_dim,), (), ())))):
        with pytest.raises(SilkernError):
            _attention(keys, values, out=out)


@pytest.mark.parametrize("change", [
    dict(queries=_zeros(1, 2, 32, dtype=torch.int32, device="cpu")),
    dict(queries=_zeros(2, 2, 32, device="cpu")),
    dict(keys=_zeros(8, 1, 64, device="cpu")),
    dict(values=_zeros(9, 1, 32, device="cpu")),
    dict(values=_zeros(8, 1, 32, dtype=torch.float16, device="cpu")),
    dict(slots=_zeros(1, 4, dtype=torch.int64, device="cpu")),
    dict(counts=_zeros(2, dtype=torch.int32, device="cpu")),
], ids=lambda change: " ".join(f"{k} {str(v.dtype)[6:]} {tuple(v.shape)}" for k, v in change.items()))
def test_malformed_attention_inputs_are_refused(change) -> None:
    good = dict(
        queries=_zeros(1, 2, 32), keys=_zeros(8, 1, 32), values=_zeros(8, 1, 32),
        slots=_zeros(1, 4, dtype=torch.int32), counts=torch.tensor([4], dtype=torch.int32).cuda())
    assert combine_cuda(attend_cuda(**good)).shape == (1, 2, 32)
    with pytest.raises(SilkernError):
        attend_cuda(**{**good, **{name: value.cuda() for name, value in change.items()}})
    with pytest.raises(SilkernError):  # The good inputs, but one of them on the host.
        attend_cuda(**{**good, **{name: good[name].cpu() for name in change}})


def test_strided_channels_and_lists_are_refused() -> None:
    whole, ones = _zeros(8, 1, 64), torch.ones(1, 1, dtype=torch.int32).cuda()
    with pytest.raises(SilkernError, match="contiguous"):
        attend_cuda(whole[:1, :, :32], whole[..., ::2], whole[..., :32], ones, ones)
    with pytest.raises(SilkernError, match="contiguous"):
        attend_cuda(whole[:, 0, :32][None], whole[..., :32], whole[..., :32], ones, ones)
    with pytest.raises(SilkernError, match="counts must be a CUDA tensor"):
        attend_cuda(whole[:1], whole, whole, ones, [[1]])


def test_a_gradient_is_refused_and_not_dropped() -> None:
    queries, cache = _zeros(1, 1, 32).requires_grad_(), _zeros(1, 1, 32)
    ones = torch.ones(1, 1, dtype=torch.int32).cuda()
    with pytest.raises(SilkernError, match="gradient"):
        attend_cuda(queries, cache, cache, ones - 1, ones)
    with torch.no_grad():
        assert not combine_cuda(attend_cuda(queries, cache, cache, ones - 1, ones)).any()


def test_output_buffers_are_checked() -> None:
    keys = _zeros(8, 1, 32)
    ones = torch.ones(1, 1, dtype=torch.int32).cuda()
    values, weight = _zeros(1, 1, 1, 32), _zeros(1, 1, 1)
    for out in ((values, weight), Partial(values, weight, weight), Partial(values, weight, weight[0]),
                Partial(values.half(), weight, weight.clone()),
                Partial(keys[None, :1], weight, weight.clone())):
        with pytest.raises(SilkernError):
            attend_cuda(keys[:1], keys, keys, ones - 1, ones, out=out)
    out = Partial(values, weight, weight.clone())
    assert attend_cuda(keys[:1], keys, keys, ones - 1, ones, out=out).values is values


@pytest.mark.parametrize("change", [
    dict(tokens=[[0.0]]), dict(req_ids=[0, 0]), dict(block_table=[0]), dict(tokens=[[0] * (MAX_ROW_WIDTH + 1)]),
    dict(tile_size=100), dict(tile_size=64, workspace=(1, 5)),
], ids=lambda change: " ".join(change))
def test_malformed_selections_are_refused(change) -> None:
    arrays = dict(req_ids=[0], block_table=[[0]], tokens=[[0, 1, 2]])
    options = dict(block_size=8, dcp_size=1, dcp_rank=0, strands=8)
    for name, value in change.items():
        if name == "workspace":
            assert value != workspace_shape(1, 3, 8, 64)
            value = _zeros(*value, dtype=torch.int32)
        (arrays if name in arrays else options)[name] = value
    with pytest.raises(SilkernError):
        localize_cuda(*(
            torch.tensor(x, dtype=torch.float32 if x == [[0.0]] else torch.int32).cuda()
            for x in arrays.values()), **options)


def test_malformed_partials_are_refused() -> None:
    values, weight = _zeros(2, 1, 2, 32), _zeros(2, 1, 2)
    good = Partial(values, weight, weight.clone())
    assert torch.equal(combine_cuda(good), combine_cuda([good]))
    for bad in (good._replace(values=values.half()), good._replace(weight=weight.half()), good._replace(peak=weight[:1]),
                good._replace(weight=values), good._replace(peak=None), Partial(values[:1], weight[:1], weight[:1])):
        with pytest.raises(SilkernError):
            combine_cuda([good, bad])


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_messages_give_every_rank_its_heads(ranks) -> None:
    """Heads come first in a message, so equal parts of it go to the ranks in turn."""
    batch, heads, dim = 3, 8, 48
    random = torch.Generator().manual_seed(0)
    sent = [Partial(*(torch.randn(4, batch, heads, *more, generator=random).cuda().abs()
                      for more in ((dim,), (), ()))) for _ in range(ranks)]
    sent = [partial._replace(peak=partial.peak.round()) for partial in sent]
    folded = [fold_cuda(partial) for partial in sent]
    whole = combine_cuda([Partial(*(x.clone() for x in partial)) for partial in folded])
    messages = [fold_cuda(partial, out=_zeros(heads, batch, dim + 2)) for partial in sent]
    again = [fold_cuda(partial, out=_zeros(heads, batch, dim + 2)) for partial in folded]  # One part each.
    assert all(map(torch.equal, messages, again))
    for rank in range(ranks):
        received = torch.stack([message.chunk(ranks)[rank] for message in messages])
        share = combine_cuda(received, out=_zeros(batch, heads // ranks, dim))
        assert torch.equal(share, whole.chunk(ranks, dim=1)[rank])


@pytest.mark.parametrize("message", [
    _zeros(2, 1, 2, 34, dtype=torch.float16, device="cpu"), _zeros(3, 1, 2, 34, device="cpu"),
    _zeros(2, 1, 2, 2, device="cpu"), _zeros(1, 2, 34, device="cpu"),
], ids=lambda message: f"{str(message.dtype)[6:]} {tuple(message.shape)}")
def test_malformed_messages_are_refused(message) -> None:
    assert combine_cuda(_zeros(2, 1, 2, 34)).shape == (2, 1, 32)
    with pytest.raises(SilkernError):
        combine_cuda(message.cuda())
    with pytest.raises(SilkernError):
        fold_cuda(Partial(_zeros(2, 1, 2, 32), _zeros(2, 1, 2), _zeros(2, 1, 2)), out=message.cuda())


def test_what_is_no_message_is_refused() -> None:
    received, partial = _zeros(2, 4, 1, 34), Partial(_zeros(2, 1, 2, 32), _zeros(2, 1, 2), _zeros(2, 1, 2))
    for call in (
        lambda: combine_cuda(received[:, :2]),  # Its rows lie apart.
        lambda: combine_cuda(partial.values),
        lambda: fold_cuda(received[:1]),
        lambda: combine_cuda(received, out=received.flatten()[:128].view(1, 4, 32)),
        lambda: fold_cuda(partial, out=partial.values.flatten()[:68].view(2, 1, 34)),
    ):
        with pytest.raises(SilkernError):
            call()


def test_a_graph_holds_the_kernels_and_the_messages() -> None:
    batch, heads, dim, ranks = 2, 8, 64, 4
    random = torch.Generator("cuda").manual_seed(0)
    cache = torch.randn(ranks, 1024, 4, dim, generator=random, device="cuda")
    queries = _zeros(batch, heads, dim)
    tokens = torch.stack([torch.randperm(4096)[:1000] for _ in range(batch)]).int().cuda()
    requests, table = _zeros(batch, dtype=torch.int32), torch.arange(16, dtype=torch.int32).cuda()[None]
    chosen = [(_zeros(batch, 1000, dtype=torch.int32), _zeros(batch, 8, dtype=torch.int32)) for _ in range(ranks)]
    parts = [Partial(_zeros(8, batch, heads, dim), _zeros(8, batch, heads), _zeros(8, batch, heads))
             for _ in range(ranks)]
    received, output = _zeros(ranks, heads, batch, dim + 2), _zeros(batch, heads, dim)

    def layer():
        for rank in range(ranks):
            localize_cuda(requests, table, tokens, block_size=64, dcp_size=ranks, dcp_rank=rank, strands=32,
                          out=chosen[rank])
            attend_cuda(queries, cache[rank], cache[rank], *chosen[rank], out=parts[rank])
            fold_cuda(parts[rank], out=received[rank])
        return combine_cuda(received, out=output)

    layer()  # Compiles.
    graph, allocated = torch.cuda.CUDAGraph(), torch.cuda.memory_stats()["allocation.all.allocated"]
    gc.disable()
    try:
        with torch.cuda.graph(graph):
            layer()
    finally:
        gc.enable()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
    for _ in range(2):
        queries.normal_(generator=random)
        want = layer().clone()
        output.zero_()
        graph.replay()
        assert want.any() and torch.equal(output, want)


@pytest.mark.parametrize("batch, ranks, width, kernel", [
    (1, 1, 8192, "strand"), (4, 1, 8192, "rows"), (5, 1, 8192, "tiles"), (1, 2, 8192, "strand"), (1, 4, 8192, "tiles"),
    (1, 1, 8193, "tiles"), (1, 1, 4096, "strand"), (2, 1, 4096, "rows"), (8, 8, 4096, "strand"), (64, 1, 4096, "rows"),
])
def test_the_kernel_that_localizes_fastest(monkeypatch, batch, ranks, width, kernel) -> None:
    """Measured on an L4. Rows of up to 4096, or 8192 with enough strands, need no workspace."""
    names = dict(strand="_localize_strand", rows="_localize_rows", tiles="_count_tiles")
    launched = []
    for short, name in names.items():
        real = getattr(cuda, name)

        class Launch:
            def __getitem__(self, grid, short=short, real=real):
                launched.append(short)
                return real[grid]

        monkeypatch.setattr(cuda, name, Launch())
    localize_cuda(
        _zeros(batch, dtype=torch.int32), _zeros(1, 1, dtype=torch.int32), _zeros(batch, width, dtype=torch.int32),
        block_size=64, dcp_size=ranks, dcp_rank=0, strands=32)
    assert launched == [kernel]


def test_batches_of_every_size_share_their_kernels() -> None:
    """One kernel for up to 32 strands, one for up to 16 rows, one for more, and one for each side of the exchange."""
    def compiled():
        return [len(getattr(cuda, name).device_caches[0][0])
                for name in ("_localize_strand", "_localize_rows", "_combine")]

    before = compiled()
    for batch in (1, 2, 3, 15, 16, 17, 32, 40):  # No other test has these shapes.
        localize_cuda(
            _zeros(batch, dtype=torch.int32), _zeros(batch, 8 * batch, dtype=torch.int32),
            _zeros(batch, 500, dtype=torch.int32), block_size=128, dcp_size=1, dcp_rank=0, strands=32)
        parts = Partial(_zeros(8, batch, 8, 352), _zeros(8, batch, 8), _zeros(8, batch, 8))
        fold_cuda(parts, out=_zeros(8, batch, 354))
        combine_cuda(_zeros(4, 8, batch, 354))
    assert [b - a for a, b in zip(before, compiled(), strict=True)] == [1, 2, 2]


@pytest.mark.parametrize("width", [1, 100, 4096, 4097, 8192, 8193])
@pytest.mark.parametrize("batch", [1, 2, 16, 17])
def test_every_way_to_localize_returns_the_same_lists(batch, width) -> None:
    """How many programs share a row depends on the numbers of rows, strands and tokens."""
    random = torch.Generator().manual_seed(width)
    tokens = torch.randint(-3, 5000, (batch, width), generator=random).int()
    table = torch.stack([torch.randperm(80, generator=random).int() for _ in range(batch)])
    requests = torch.arange(batch, dtype=torch.int32)
    options = dict(block_size=64, dcp_size=1, dcp_rank=0, strands=32)
    lists = [localize_cuda(requests.cuda(), table.cuda(), tokens.cuda(), **options, **more)
             for more in ({}, dict(tile_size=1024))]
    for a, b in zip(*lists, strict=True):
        assert torch.equal(a, b)
    if width <= 100:
        slots, counts = localize_reference(requests.tolist(), table.tolist(), tokens.tolist(), **options)
        assert lists[0][0].tolist() == slots and lists[0][1].tolist() == counts
