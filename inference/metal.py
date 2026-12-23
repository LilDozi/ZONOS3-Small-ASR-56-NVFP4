"""Mac research backend only. Memory mapped host experts, explicit MPS copies.
These runs never qualify as all-resident or CUDA benchmarks.
"""

import torch
from safetensors import safe_open
from zonos3.wave_encoder import WaveLayer

SOURCE = """
#include <metal_stdlib>
using namespace metal;
kernel void routed(device bfloat *out, device const uchar *packed, device const uchar *scales,
                   device const float *glob, device const bfloat *x, device const int *index,
                   device const float *fp8, device const float *fp4,
                   constant int &m,constant int &k,constant int &fan,
                   uint tid [[thread_position_in_grid]]) {
    uint pair = tid / (m*32);
    uint row = (tid/32)%m;
    uint lane = tid%32;
    uint e = index[pair];
    uint base = (e*m+row)*k;
    float acc=0;
    for(uint c=lane*2;c<k;c+=64) {
        uchar code=packed[(base+c)/2];
        float s=fp8[scales[(base+c)/16]]*glob[e];
        uint a=(pair/fan)*k+c;
        acc+=float(bfloat(fp4[code&15]*s))*float(x[a]);
        acc+=float(bfloat(fp4[code>>4]*s))*float(x[a+1]);
    }
    float total=simd_sum(acc);
    if(lane==0) out[tid/32]=bfloat(total);
}
"""


class Metal:
    def __init__(self, path=None, resident=False):
        self.resident = resident
        self.lib = torch.mps.compile_shader(SOURCE)
        self.fp8 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().to("mps")
        self.fp4 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device="mps")
        if path:
            with safe_open(str(path), framework="pt") as f:
                self.arr = {}
                for k in f.keys():
                    t = f.get_tensor(k)
                    if resident:
                        if k.endswith(".block_scale"):
                            t = t.view(torch.uint8)
                        t = t.to("mps")
                    self.arr[k] = t

    def mv(self, packed, scale, g, x, local, fan):
        m = packed.shape[1]
        y = x.new_empty((local.numel(), m))
        self.lib.routed(
            y,
            packed,
            scale,
            g,
            x.contiguous(),
            local,
            self.fp8,
            self.fp4,
            m,
            x.shape[1],
            fan,
            threads=y.numel() * 32,
            group_size=128,
        )
        return y

    def __call__(self, i, w, x, ids):
        if self.resident:
            local = ids.flatten().int().contiguous()
        else:
            picked, local = ids.cpu().flatten().unique(return_inverse=True)
            local = local.int().to("mps")

        def mv(key, x, fan):
            def take(s):
                t = self.arr[f"l{i}.{key}.{s}"]
                if self.resident:
                    return t
                if s == "block_scale":
                    t = t.view(torch.uint8)
                return t.index_select(0, picked).to("mps")

            return self.mv(take("packed"), take("block_scale"), take("global_scale"), x, local, fan)

        h = mv("w13", x, 8)
        return mv("w2", h[:, ::2] * torch.nn.functional.silu(h[:, 1::2]), 1).view(*ids.shape, -1)


def prepare_rotation():
    rotation = WaveLayer.rotation

    def mps_rotation(self, n, device):
        return tuple(v.to(device) for v in rotation(self, n, torch.device("cpu")))

    WaveLayer.rotation = mps_rotation
