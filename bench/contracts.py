"""Local TileOPs layout smoke tests. Run on SM90 before the vLLM tests."""

import torch
from tileops.attention import GQAPagedFwdOp
from tileops.linear_attention import GDNFwdOp


def rand(*shape):
    return torch.randn(shape, dtype=torch.bfloat16, device="cuda")


def ints(values):
    return torch.tensor(values, device="cuda", dtype=torch.int32)


def decode():
    op = GDNFwdOp(
        state_v_first=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
    )
    assert op.supports_padded_decode_pool
    backing = torch.randn(7, 52, 128, 128, device="cuda")
    pool = backing[:, :48]
    before = backing.clone()
    slots = ints([6, 2, -1, 3])
    x = rand(4, 1, 10240)
    q, k, v = [t.view(4, 1, -1, 128) for t in x.split([2048, 2048, 6144], -1)]
    g, beta = rand(4, 1, 96).chunk(2, -1)
    kw = {
        "A_log": torch.zeros(48, device="cuda"),
        "dt_bias": torch.zeros(48, device="cuda"),
        "state_indices": slots,
    }
    ref = pool.contiguous()
    expected, _ = op(q, k, v, g, beta, ref, **kw)
    y, after = op(q, k, v, g, beta, pool, **kw)
    assert after.data_ptr() == pool.data_ptr()
    assert torch.equal(pool, ref)
    assert torch.equal(backing[:, 48:], before[:, 48:])
    assert torch.equal(backing[[0, 1, 4, 5]], before[[0, 1, 4, 5]])
    assert torch.equal(y[[0, 1, 3]], expected[[0, 1, 3]])
    assert not torch.equal(before[6, :48], pool[6])
    print("PASS padded pool, reserved slots, alias and live output")


def prefill():
    op = GDNFwdOp(state_v_first=True)
    q, k = rand(2, 1, 128, 16, 128)
    q, k = [torch.nn.functional.normalize(t.float(), dim=-1).bfloat16() for t in (q, k)]
    v = rand(1, 128, 48, 128)
    state = torch.randn(2, 48, 128, 128, device="cuda")
    g, beta = torch.rand(2, 1, 128, 48, device="cuda")
    saved = state.clone()
    for dt in (torch.bfloat16, torch.float32):
        if dt == torch.float32 and hasattr(op, "gate_dtype"):
            op = GDNFwdOp(state_v_first=True, gate_dtype=dt)
        y, last = op(q, k, v, -g.to(dt), beta.to(dt), state, cu_seqlens=ints([0, 63, 128]).long())
        assert torch.isfinite(y).all() and torch.isfinite(last).all()
        assert y.dtype == v.dtype and last.dtype == state.dtype
        assert torch.equal(state, saved) and last.data_ptr() != state.data_ptr()
        if dt == torch.float32 and hasattr(op, "offsets_dtype"):
            native_offsets = GDNFwdOp(state_v_first=True, gate_dtype=dt, offsets_dtype=torch.int32)
            out = torch.empty_like(v)
            direct, final = native_offsets(
                q, k, v, -g, beta, state, cu_seqlens=ints([0, 63, 128]), out=out
            )
            assert direct.data_ptr() == out.data_ptr() and torch.equal(state, saved)
            assert torch.equal(direct, y) and torch.equal(final, last)
            print("PASS int32 versus int64 packed offsets and supplied output")
        print("PASS packed prefill", dt)


def attention():
    op = GQAPagedFwdOp(is_causal=True, sm_scale=0.0625)
    pages = rand(6, 832, 4, 512)
    saved = pages.clone()
    k, v = pages.chunk(2, -1)
    for n in (1, 128):
        q = rand(2 * n, 24, 256)
        meta = (ints([[5, 2], [3, 1]]), ints([839, 171]), ints([0, n, 2 * n]))
        ref = op(q, k.contiguous(), v.contiguous(), *meta)
        y = op(q, k, v, *meta)
        torch.testing.assert_close(y, ref, rtol=0, atol=0)
        assert torch.equal(pages, saved)
        print("PASS physical pages and partial tail", n)
    one = (meta[0][:1], meta[1][:1], ints([0, 1]))
    assert torch.equal(op(q[:1], k, v, *one), op(q[:1], k.contiguous(), v.contiguous(), *one))
    print("PASS BS1")


if __name__ == "__main__":
    torch.manual_seed(123)
    with torch.inference_mode():
        for case in (prefill, decode, attention):
            case()
