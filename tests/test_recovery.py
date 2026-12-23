import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from inference.recovery import MAX_PASSES, Replay, cycle, transcribe_safe
from transcribe import decode_segment


class Recovery(unittest.TestCase):
    @patch("transcribe.transcribe_safe")
    def test_clean_split_and_rejected_split(self, transcribe):
        recovered = {"stop": "stop", "text": "whole", "recoveries": [{"period": 2}]}
        first = {"stop": "stop", "text": "first"}
        second = {"stop": "stop", "text": "second"}
        transcribe.side_effect = [
            recovered,
            first,
            second,
            recovered,
            first,
            {"stop": "repeat"},
        ]
        attempts = []
        wave = torch.ones(80001)
        output = list(decode_segment(None, wave, 2, True, 2, attempts, safe=True))
        self.assertEqual([x["text"] for x in output], ["first", "second"])
        self.assertEqual(attempts[0]["selection"], "clean_split")
        self.assertEqual(output[0]["end"], output[1]["start"])
        self.assertAlmostEqual(output[-1]["end"], 2 + len(wave) / 16000)
        output = list(decode_segment(None, wave, 2, True, 2, [], safe=True))
        self.assertEqual(output[0]["text"], "whole")
        self.assertEqual(output[0]["split_rejected"], "repeat")

    def test_do_not_clip_short_repetitions(self):
        for block in ([1], [2, 3], [1, 8, 2], [4, 1, 2, 3, 5]):
            ids = [7] + block * 2 + [10]
            for i in range(len(ids) + 1):
                self.assertIsNone(cycle(ids[:i]))
        self.assertIsNone(cycle([1] * 7))
        self.assertIsNone(cycle([1, 3, 7] * 4))

    def test_periods(self):
        for p in (1, 2, 3, 5, 13, 33):
            n = 8 if p == 1 else 5 if p <= 4 else 3
            ids = [97, 96] + list(range(p)) * n
            self.assertEqual(cycle(ids), (2, p))
            self.assertIsNone(cycle(ids[:-1]))

    def test_ban_is_local_and_respects_mask(self):
        guard = Replay()
        guard.avoid([4, 3, 3, 3, 3], 1, 1)
        scores = torch.tensor([[-torch.inf, 2.0, 1.0, 3.0]])
        self.assertEqual(guard.choose(scores, [7, 3], 3), 3)
        self.assertEqual(guard.choose(scores, [4, 3], 3), 1)
        self.assertEqual(guard.choose(scores, [4, 3, 3], 3), 3)

    def test_bounded_replay_and_partial(self):
        class Stuck:
            calls = 0
            front = SimpleNamespace(
                tokenizer=SimpleNamespace(vocab_size=2, tokens=[b"a", b"b"])
            )

            def transcribe(self, wave, sr, speakers, replay):
                self.calls += 1
                return {
                    "ids": [4] + [5] * 8,
                    "text": "abbbbbbbb",
                    "stop": "repeat",
                    "cycle": (1, 1),
                }

        m = Stuck()
        out = list(decode_segment(m, torch.ones(32000), 0, False, 2, [], safe=True))
        self.assertEqual(m.calls, MAX_PASSES)
        self.assertEqual(out[0]["stop"], "repeat")
        self.assertEqual(out[0]["text"], "ab")
        self.assertEqual(len(out[0]["recoveries"]), MAX_PASSES)

    def test_restart_can_change_the_first_token(self):
        guard = Replay()
        ids = [0, 3, 2, 3, 2, 3, 2]
        guard.avoid(ids, 1, 2)
        scores = torch.tensor([[0.0, 3.0, 2.0, 4.0]])
        self.assertEqual(guard.choose(scores, [0], 3), 3)
        guard.avoid(ids, 1, 2, restart=True)
        self.assertEqual(guard.choose(scores, [0], 3), 1)

    def test_silence_and_quiet_speech(self):
        class Mock:
            calls = 0

            def transcribe(self, wave, sr, speakers, replay):
                self.calls += 1
                return {"text": "very very quiet", "stop": "stop", "ids": [9, 9, 6]}

        m = Mock()
        d = transcribe_safe(m, torch.zeros(400), 16000)
        self.assertEqual((m.calls, d["text"], d["stop"]), (0, "", "digital_silence"))
        out = transcribe_safe(m, torch.tensor([0.0, 1e-9]), 16000)
        self.assertEqual((m.calls, out["text"]), (1, "very very quiet"))
