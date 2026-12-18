"""Experiment only: pack referenced vLLM BF16 pages into contiguous TileOPs K and V."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack(
    src,
    table,
    lengths,
    keys,
    values,
    stride0: tl.constexpr,
    stride1: tl.constexpr,
    stride2: tl.constexpr,
    stride3: tl.constexpr,
    page: tl.constexpr,
    width: tl.constexpr,
):
    col = tl.program_id(0)
    pid = tl.program_id(1)
    head = col % 4
    off = tl.arange(0, 1024)
    tok = col // 4 * 4 + off // 256
    ch = off % 256
    length = tl.load(lengths + pid // width)
    physical = tl.load(table + pid).to(tl.int64)
    ok = (tok < page) & ((pid % width) * page + tok < length)
    base = src + physical * stride0 + head * stride1 + tok * stride2 + ch * stride3
    k = tl.load(base, mask=ok, other=0.0)
    v = tl.load(base + 256 * stride3, mask=ok, other=0.0)
    dst = ((pid.to(tl.int64) * page + tok) * 4 + head) * 256 + ch
    tl.store(keys + dst, k, mask=tok < page)
    tl.store(values + dst, v, mask=tok < page)


def pack(src, table, lengths, width):
    page = src.size(2)
    k = src.new_empty((table.numel(), page, 4, 256))
    v = torch.empty_like(k)
    _pack[(triton.cdiv(page, 4) * 4, table.numel())](
        src, table, lengths.contiguous(), k, v, *src.stride(), page, width
    )
    return k, v
