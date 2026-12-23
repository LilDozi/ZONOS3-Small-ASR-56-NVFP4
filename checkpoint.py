"""Offline integrity check for the ZONOS3-Small ASR 56 release."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT if (ROOT / "selection.json").is_file() else ROOT / "weights/wide-mass-56"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(folder, *, full=True):
    manifest = json.loads((ROOT / "checkpoint.json").read_text())
    for name, info in manifest["files"].items():
        f = folder / name
        require(f.is_file(), f"Missing {f}. See README.md for download instructions.")
        require(
            f.stat().st_size == info["bytes"],
            f"Wrong file size for {name}. Check for an LFS pointer or incomplete download.",
        )
        if full or name == "selection.json":
            require(digest(f) == info["sha256"], f"SHA-256 mismatch for {name}")
    spec = json.loads((folder / "selection.json").read_text())
    require(
        spec["counts"] == [56] * 47 and spec["precision"] == "nvfp4",
        "Unexpected expert layout",
    )
    require(
        spec["hashes"]
        == {
            n: d["sha256"]
            for n, d in manifest["files"].items()
            if n != "selection.json"
        },
        "Checkpoint mismatch",
    )
    if not full:
        return
    from safetensors import safe_open

    shapes = {
        "w13.packed": [56, 5120, 320],
        "w13.block_scale": [56, 5120, 40],
        "w13.global_scale": [56],
        "w2.packed": [56, 640, 1280],
        "w2.block_scale": [56, 640, 160],
        "w2.global_scale": [56],
    }
    with (
        safe_open(folder / "lm_experts_nvfp4.safetensors", framework="pt") as experts,
        safe_open(folder / "lm_dense.safetensors", framework="pt") as dense,
    ):
        require(len(experts.keys()) == 282, "Unexpected routed tensors")
        for index in range(1, 48):
            layer = f"l{index}."
            for key, shape in shapes.items():
                require(
                    experts.get_slice(layer + key).get_shape() == shape, layer + key
                )
            for key, shape in [("ffn_in", [696, 2560]), ("router_bias", [56])]:
                require(dense.get_slice(layer + key).get_shape() == shape, layer + key)
    print("Verified all six files, 47 routers and 2,632 retained experts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT)
    args = parser.parse_args()
    try:
        check(args.weights)
    except (OSError, ValueError) as e:
        parser.error(str(e))
