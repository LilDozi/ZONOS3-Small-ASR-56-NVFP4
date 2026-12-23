"""Batch-one sparse expert matvec. Direct reads of original packed tensors, no padded expert slots."""

import torch
import triton
import triton.language as tl
from functools import lru_cache


@lru_cache(maxsize=4)
def _scale_table(device):
    # Ampere cannot load native E4M3FN through Triton. Decode every possible
    # byte on the CPU once and keep only this 1 KiB lookup table on the GPU.
    return torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().to(device)


@triton.jit
def _mv(
    X,
    W,
    S,
    G,
    I,
    Y,
    M: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
    FAN: tl.constexpr,
    FP4: tl.constexpr,
    LUT,
    PORTABLE: tl.constexpr,
):
    j = tl.program_id(1)
    e = tl.load(I + j).to(tl.int32)
    r = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.arange(0, B)
    x = tl.load(X + (j // FAN) * K + c, c < K, 0.0).to(tl.float32)
    idx = (e * M + r)[:, None] * K + c[None, :]
    mask = c[None, :] < K
    if FP4:
        p = tl.load(W + idx // 2, mask, 0).to(tl.int32)
        code = (p >> (4 * (c[None, :] % 2))) & 15
        mag = code & 7
        val = tl.where(mag < 5, mag * 0.5, tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0)))
        if PORTABLE:
            byte = tl.load(S + idx // 16, mask, 0).to(tl.int32)
            scale = tl.load(LUT + byte) * tl.load(G + e)
        else:
            scale = tl.load(S + idx // 16, mask, 0.0).to(tl.float32) * tl.load(G + e)
        w = (tl.where(code >= 8, -val, val) * scale).to(tl.bfloat16).to(tl.float32)
    else:
        p = tl.load(W + idx, mask, 0).to(tl.float32)
        scale = tl.load(S + e * M + r).to(tl.float32)
        w = (p * scale[:, None]).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + j * M + r, tl.sum(w * x[None, :], axis=1))


def mv(w, name, x, ids):
    fp4 = name + ".packed" in w
    weight = w[name + (".packed" if fp4 else ".q")]
    scale = w[name + (".block_scale" if fp4 else ".s")]
    g = w[name + ".global_scale"] if fp4 else scale
    m = weight.shape[1]
    k = x.shape[-1]
    assert weight.shape[-1] * (2 if fp4 else 1) == k and m % 4 == 0 and x.is_contiguous()
    y = x.new_empty((ids.numel(), m))
    rows = 4 if k == 640 else 2
    portable = fp4 and torch.cuda.get_device_capability(x.device) < (8, 9)
    if portable:
        scale = scale.view(torch.uint8)
    _mv[(m // rows, ids.numel())](
        x, weight, scale, g, ids, y, m, k, triton.next_power_of_2(k), rows, ids.numel() // len(x), fp4,
        _scale_table(x.device) if portable else g, portable
    )
    return y


def expert_outputs(w, x, ids):
    h = mv(w, "w13", x.contiguous(), ids)
    return mv(w, "w2", h[:, ::2] * torch.nn.functional.silu(h[:, 1::2]), ids).view(*ids.shape, -1)
