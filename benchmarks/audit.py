"""Recompute paired results from anonymized edit counts. No network or acceleration."""

import csv
import random
from collections import defaultdict
from pathlib import Path


def audit(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    primary = [r for r in rows if r["group"] != "jamaican_repeat"]
    by_cluster = defaultdict(lambda: [0, 0, 0])
    for row in primary:
        for j, key in enumerate(["ref_words", "full_errors", "compact_errors"]):
            by_cluster[row["cluster"]][j] += int(row[key])
    clusters = list(by_cluster.values())
    words, full, compact = map(sum, zip(*clusters))
    rng = random.Random(42)
    diffs = []
    for _ in range(2000):
        n, a, b = map(sum, zip(*rng.choices(clusters, k=len(clusters))))
        diffs.append(100 * (b - a) / n)
    diffs.sort()
    print(
        f"{path.stem} | {len(primary)} primary clips | {words} words | {full} → {compact} errors"
    )
    print(
        f"WER {full / words:.2%} → {compact / words:.2%} | relative change {(compact - full) / full:+.2%} | 95% CI on difference {diffs[49]:+.3f} to {diffs[1949]:+.3f} points"
    )
    return len(rows), len(primary), words, full, compact


if __name__ == "__main__":
    for label, expected in [
        ("mac", (720, 688, 10705, 1353, 1452)),
        ("a100-replication", (256, 245, 3838, 536, 591)),
    ]:
        if audit(Path(__file__).with_name(label + ".csv")) != expected:
            raise SystemExit(f"{label}: inconsistent published counts")
