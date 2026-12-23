import unittest
from transcribe import decode_segment


class Segments(unittest.TestCase):
    def test_retry_preserves_input(self):
        segments = []

        class Mock:
            def transcribe(self, wave, sr, speakers):
                self.assertion = sr == 16000 and speakers
                if len(wave) > 50000:
                    return dict(text="capped", stop="length")
                segments.append(wave)
                return dict(text="ok", stop="stop")

        retries = []
        model = Mock()
        rows = list(decode_segment(model, range(160003), 7.25, True, 2, retries))
        self.assertEqual(len(retries), 3)
        self.assertTrue(model.assertion)
        self.assertEqual([s["text"] for s in rows], ["ok"] * 4)
        self.assertEqual([s["text"] for s in retries], ["capped"] * 3)
        self.assertEqual([v for sub in segments for v in sub], list(range(160003)))
        self.assertAlmostEqual(rows[-1]["end"], 7.25 + 160003 / 16000)

    def test_unresolved_failure_visible(self):
        class Mock:
            def transcribe(self, *a, **kw):
                return dict(text="partial", stop="length")

        rec = list(decode_segment(Mock(), range(16000), 0, False, 2))
        self.assertEqual(rec, [dict(text="partial", start=0, end=1, stop="length")])
