"""Local ASR. Text is generated independently for each segment."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
RELEASE = (ROOT / "checkpoint.json").is_file()
if RELEASE:
    from checkpoint import DEFAULT, check
else:
    DEFAULT = ROOT / "weights/wide-mass-56"
    sys.path.insert(0, str(ROOT / ".cache/upstream"))
from inference.asr_engine import ASR
from inference.recovery import transcribe_safe


def stamp(seconds):
    s, ms = divmod(round(seconds * 1000), 1000)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def chunks(p, seconds):
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(p),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "f32le",
        "-",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        try:
            while buf := proc.stdout.read(seconds * 16000 * 4):
                yield torch.from_numpy(np.frombuffer(buf, "<f4").copy())
        finally:
            proc.stdout.close()
        if proc.wait():
            raise RuntimeError("FFmpeg decoding failed")


def decode_segment(
    model, wave, start, speakers, retry_depth=0, failures=None, *, safe=False
):
    """Keep confirmed repetitions out of the output and retry unresolved windows."""
    end = start + len(wave) / 16000
    if safe:
        rec = transcribe_safe(model, wave, 16000, speakers=speakers)
    else:
        rec = model.transcribe(wave, 16000, speakers=speakers)
    segment = dict(start=start, end=end, text=rec["text"], stop=rec["stop"])
    if rec.get("recoveries"):
        segment["recoveries"] = rec["recoveries"]
        # Preserve the previous app's successful one-level split. If either
        # half also loops, prefer the recovered full context to more cuts.
        if retry_depth > 0 and len(wave) >= 4 * 16000 and rec["stop"] == "stop":
            mid = len(wave) // 2
            halves = []
            for offset, part in ((0, wave[:mid]), (mid, wave[mid:])):
                probe = transcribe_safe(
                    model, part, 16000, speakers=speakers, probe=True
                )
                if probe["stop"] not in ("stop", "digital_silence"):
                    segment["split_rejected"] = probe["stop"]
                    break
                halves.append(
                    dict(
                        start=start + offset / 16000,
                        end=start + (offset + len(part)) / 16000,
                        text=probe["text"],
                        stop=probe["stop"],
                    )
                )
            else:
                if failures is not None:
                    failures.append({**segment, "selection": "clean_split"})
                yield from halves
                return
    if rec["stop"] in ("length", "repeat"):
        print(
            f"Incomplete segment ({rec['stop']}) at {start:.3f}–{end:.3f}s",
            file=sys.stderr,
        )
        if retry_depth > 0 and len(wave) >= 4 * 16000:
            if failures is not None:
                failures.append(segment)
            mid = len(wave) // 2
            yield from decode_segment(
                model, wave[:mid], start, speakers, retry_depth - 1, failures, safe=safe
            )
            yield from decode_segment(
                model,
                wave[mid:],
                start + mid / 16000,
                speakers,
                retry_depth - 1,
                failures,
                safe=safe,
            )
            return
    yield segment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=DEFAULT)
    ap.add_argument(
        "--retry-depth",
        type=int,
        choices=[0, 1, 2],
        default=2,
        help="Bisect a chunk if generation reaches its limit",
    )
    ap.add_argument(
        "--device",
        choices=["cuda:0", "mps"],
        default="mps" if sys.platform == "darwin" else "cuda:0",
    )
    ap.add_argument("--precision", choices=["nvfp4"] if RELEASE else ["nvfp4", "q8"], default="nvfp4")
    ap.add_argument("--format", choices=["txt", "json", "srt"], default="txt")
    ap.add_argument("--timestamps", action="store_true")
    ap.add_argument("--speakers", action="store_true")
    policy = ap.add_mutually_exclusive_group()
    policy.add_argument(
        "--raw-decoding",
        action="store_true",
        help="Disable loop recovery and digital silence detection for comparison",
    )
    policy.add_argument("--block-loops", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--seconds", type=int, default=30)
    a = ap.parse_args()
    if not 1 <= a.seconds <= 300:
        ap.error("chunk must be 1 to 300 seconds")
    if RELEASE:
        import shutil

        if not a.input.is_file():
            ap.error(f"Input file not found: {a.input}")
        a.input = a.input.resolve()
        if not shutil.which("ffmpeg"):
            ap.error("Install FFmpeg and make sure ffmpeg is on PATH.")
        try:
            check(a.weights, full=False)
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
        if a.device == "mps" and not torch.backends.mps.is_available():
            ap.error("Metal acceleration is unavailable in this Python environment.")
        if a.device == "cuda:0" and not torch.cuda.is_available():
            ap.error("CUDA is unavailable. See the Linux setup in README.md.")
    if a.device == "mps":
        if a.precision != "nvfp4":
            ap.error("Mac host-staged implementation requires NVFP4")
        from inference.metal import prepare_rotation

        prepare_rotation()
        torch.set_num_threads(4)
        print(
            "Research mode with "
            + ("resident" if (a.weights / "selection.json").exists() else "host-staged")
            + " experts",
            file=sys.stderr,
        )
    model = ASR(a.weights, a.precision, device=a.device)
    model.block_loops = a.block_loops
    result, failures = [], []
    t = 0
    for wave in chunks(a.input, a.seconds):
        result.extend(
            decode_segment(
                model,
                wave,
                t,
                a.speakers,
                a.retry_depth,
                failures,
                safe=not (a.raw_decoding or a.block_loops),
            )
        )
        t += len(wave) / 16000
    if not result:
        raise ValueError("No audio samples")
    if a.format == "json":
        print(
            json.dumps(
                {"timing": "chunk boundaries", "segments": result, "retried": failures},
                ensure_ascii=False,
            )
        )
    else:
        n = 0
        for r in result:
            if not r["text"]:
                continue
            n += 1
            line = stamp(r["start"]) + " --> " + stamp(r["end"])
            if a.format == "srt":
                print(n, line, r["text"], "", sep="\n")
            elif a.timestamps:
                print("[" + line + "]", r["text"])
            else:
                print(r["text"])


if __name__ == "__main__":
    main()
