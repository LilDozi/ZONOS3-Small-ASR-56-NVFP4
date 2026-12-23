"""Physically select expert rows (including both scale formats) without padding."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from zonos3 import safetensors as st


def cut(k, x, ids):
    if k.startswith("l") and "." in k:
        prefix, name = k.split(".", 1)
        if prefix[1:].isdigit() and int(prefix[1:]) > 0:
            index = ids[int(prefix[1:]) - 1]
            if name == "ffn_in":
                return torch.cat([x[:640], x[640:].index_select(0, index)])
            if name == "router_bias" or name.split(".")[0] in ("w13", "w2"):
                if x.dtype == torch.float8_e4m3fn:
                    return x.view(torch.uint8).index_select(0, index).view(x.dtype)
                return x.index_select(0, index)
    return x


def export(src, dst, mask, precision="nvfp4"):
    if mask.shape != (47, 256) or mask.dtype != bool or (mask.sum(1) < 8).any():
        raise ValueError("invalid mask")
    ids = [torch.from_numpy(np.flatnonzero(row)) for row in mask]
    dst.mkdir(parents=True, exist_ok=False)
    for file in ("wave_encoder.safetensors", "tokenizer.json"):
        shutil.copyfile(src / file, dst / file)
    for file in ("lm_dense.safetensors", "refcomp.safetensors", f"lm_experts_{precision}.safetensors"):
        with safe_open(str(src / file), framework="pt") as f:
            keys = [k for k in f.keys() if not k.startswith(("head.audio", "deq."))]

            def selected():
                for k in keys:
                    yield k, cut(k, f.get_tensor(k), ids)

            declared = {k: st.Declared(t.dtype, tuple(t.shape)) for k, t in selected()}
            st.write(dst / file, selected(), declared=declared)
        with (
            safe_open(str(src / file), framework="pt") as f,
            safe_open(str(dst / file), framework="pt") as sub,
        ):
            assert sorted(sub.keys()) == sorted(keys)
            for k in keys:
                v = cut(k, f.get_tensor(k), ids)
                assert torch.equal(v.view(torch.uint8), sub.get_tensor(k).view(torch.uint8)), k
    spec = dict(
        format=1,
        precision=precision,
        source=json.load(open("configs/revisions.json")),
        expert_ids=[r.tolist() for r in ids],
        counts=mask.sum(1).tolist(),
        hashes={p.name: sha(p) for p in dst.iterdir()},
    )
    (dst / "selection.json").write_text(json.dumps(spec, indent=1))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("mask", type=Path)
    a = ap.parse_args()
    export(a.src, a.dst, np.load(a.mask))
