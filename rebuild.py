"""Recreate the compact files from the pinned original on a machine with ample disk."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from checkpoint import ROOT, check, digest, require

from pruning.export_checkpoint import export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a new output directory.")
    expected = ROOT / "configs/expected-selection.json"
    spec = json.loads(expected.read_text())
    manifest = json.loads((ROOT / "configs/base-files.json").read_text())
    for name, info in manifest.items():
        p = args.source / name
        require(
            p.stat().st_size == info["bytes"] and digest(p) == info["sha256"],
            f"Unexpected original file: {name}",
        )
    mask = np.load(ROOT / "configs/wide-mass-56.npy", allow_pickle=False)
    export(args.source, args.output, mask)
    marker = args.output / "selection.json"
    require(
        json.loads(marker.read_text()) == spec,
        "Rebuilt weights or expert IDs differ from the release",
    )
    # The original exporter visits directory entries in filesystem order.
    # Only normalize serialization after verifying every field and weight hash.
    shutil.copyfile(expected, marker)
    check(args.output)


if __name__ == "__main__":
    main()
