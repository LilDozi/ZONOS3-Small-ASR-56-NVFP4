"""Bounded re-decoding for sustained adjacent repeat cycles."""

import time

import torch

MAX_PASSES = 5


def cycle(ids):
    """Return (first offset, period) of a sustained repeated suffix, or None.

    Allow stutters and emphatic repeats. Require eight identical tokens, five
    copies of a short fragment, or three copies of a longer phrase.
    """
    n = len(ids)
    for p in range(1, n // 3 + 1):
        copies = 8 if p == 1 else 5 if p <= 4 else 3
        size = p * copies
        if n < size or ids[-1] != ids[-1 - p]:
            continue
        if ids[-size:-p] == ids[p - size :]:
            return n - size, p
    return None


class Replay:
    """Apply a ban only if the exact prefix at the failed branch is reached."""

    def __init__(self):
        self.bans = {}

    def choose(self, scores, ids, first):
        if len(ids) not in self.bans:
            return first
        banned = self.bans[len(ids)].get(tuple(ids), ())
        if first not in banned:
            return first
        for token in banned:
            scores[..., token] = -torch.inf
        # The ASR mask always permits stop, which never occurs in a cycle.
        return int(scores.argmax())

    def avoid(self, ids, start, period, *, restart=False):
        # If suppressing the second copy just creates a different loop, change
        # the first token of the failed phrase before it enters the context.
        pos = start if restart else start + 2 * period - 1
        if pos >= len(ids):
            return
        self.bans.setdefault(pos, {}).setdefault(tuple(ids[:pos]), set()).add(ids[pos])


def transcribe_safe(model, wave, sr, speakers=False, *, probe=False):
    """Keep ordinary decoding intact. Search only after detecting a sustained loop."""
    if wave.numel() and not bool(wave.any()):
        return {
            "text": "",
            "ids": [],
            "stop": "digital_silence",
            "seconds": 0.0,
            "ttft": None,
        }
    start = time.monotonic()
    policy = Replay()
    attempts = []
    alternate = Replay()
    for attempt in range(MAX_PASSES):
        rec = model.transcribe(wave, sr, speakers=speakers, replay=policy)
        if rec["stop"] != "repeat":
            break
        if probe:
            # This candidate is discarded. It cannot be a clean split.
            return {"stop": "repeat", "text": ""}
        offset, period = rec.pop("cycle")
        attempts.append(
            {"start_token": offset, "period": period, "tokens": len(rec["ids"])}
        )
        if attempt == MAX_PASSES - 1:
            # A failed branch is never displayed as a completed transcript.
            from zonos3.tokenizer import StreamDecoder

            decoder = StreamDecoder(model.front.tokenizer)
            rec["ids"] = rec["ids"][: offset + period]
            rec["text"] = "".join(decoder.push(t) for t in rec["ids"]).strip()
            break
        if attempt == 0:
            policy.avoid(rec["ids"], offset, period)
            alternate.avoid(rec["ids"], offset, period)
        elif attempt == 1:
            # Try a different start, but remember the last continuation in
            # case we need to return to the original branch.
            origin = attempts[0]
            alternate.avoid(rec["ids"], origin["start_token"], origin["period"])
            policy.avoid(rec["ids"], offset, period, restart=True)
        elif attempt == 2:
            policy = alternate
        else:
            origin = attempts[0]
            policy.avoid(rec["ids"], origin["start_token"], origin["period"])
    if attempts:
        rec["recoveries"] = attempts
        rec["seconds"] = time.monotonic() - start
    return rec
