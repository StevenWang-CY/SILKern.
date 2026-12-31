"""What is specific to CUDA: views, output buffers, gradients, and input checks."""

from __future__ import annotations

import pytest

from silkern import MAX_ROW_WIDTH, Partial, SilkernError, attend_cuda, combine_cuda, localize_cuda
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
