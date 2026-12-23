import numpy as np

LEVELS = [256, 224, 192, 160, 128, 112, 96, 80, 72, 64, 56, 48, 40, 32, 24, 16, 8]


def aggregate(paths):
    total = None
    for path in paths:
        with np.load(path) as f:
            x = f["counts"][..., :5].astype(float).sum(0)
            total = x if total is None else total + x
    if total is None:
        raise ValueError("No calibration data")
    return total


def select(stats, k, method="mass", seed=42):
    if method == "adaptive":
        raise ValueError("use allocate")
    score = (
        stats[..., ["frequency", "mass", "norm", "weighted", "drop"].index(method)]
        if method != "random"
        else np.random.default_rng(seed).random(stats.shape[:2])
    )
    if k < 8 or k > score.shape[1]:
        raise ValueError(k)
    mask = np.zeros_like(score, dtype=bool)
    np.put_along_axis(mask, np.argsort(-score, kind="stable")[:, :k], True, axis=1)
    return mask


def allocate(score, budget, group=8):
    """Equal-byte groups, global optimum for an additive nonnegative utility.
    Accept a per-expert proxy or measured diminishing marginal utilities."""
    layers, experts = score.shape
    if (
        group < 8
        or experts % group
        or budget % group
        or not layers * group <= budget <= layers * experts
    ):
        raise ValueError("invalid budget")
    order = np.argsort(-score, kind="stable")
    groups = np.take_along_axis(score, order, 1).reshape(layers, -1, group).sum(2)
    chosen = np.zeros_like(groups, dtype=bool)
    chosen[:, 0] = True
    groups[:, 0] = -np.inf
    chosen.flat[
        np.argsort(-groups.ravel(), kind="stable")[: budget // group - layers]
    ] = True
    mask = np.zeros_like(score, dtype=bool)
    np.put_along_axis(mask, order, chosen.repeat(group, axis=1), axis=1)
    return mask
