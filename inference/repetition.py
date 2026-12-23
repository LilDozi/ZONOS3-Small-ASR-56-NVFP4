"""Optional greedy decoding constraint. Uses generated token IDs only."""


def repeats(ids, token):
    """Reject a fourth identical token or a third adjacent copy of a 2–8 token phrase."""
    for period in range(1, min(8, (len(ids) + 1) // 3) + 1):
        if token != ids[-period]:
            continue
        size = period * (4 if period == 1 else 3) - 1
        if len(ids) >= size and ids[-size:-period] == ids[period - size :]:
            return True
    return False


def pick(scores, ids, first):
    """Only inspect alternatives when the highest legal token would extend a cycle."""
    token = first
    for _ in range(9):  # At most one forbidden continuation for each period.
        if not repeats(ids, token):
            return token
        scores[..., token] = -float("inf")
        token = int(scores.argmax())
    raise RuntimeError("No legal continuation for the pilot decoder")
