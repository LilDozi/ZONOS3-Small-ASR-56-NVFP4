import itertools
import unittest

import torch

from inference.repetition import pick, repeats


class Repetition(unittest.TestCase):
    def test_cycles(self):
        for n in range(1, 9):
            ids = list(range(n)) * (4 if n == 1 else 3)
            self.assertTrue(repeats(ids[:-1], ids[-1]))
            self.assertFalse(repeats(ids[:-1], 99))
            self.assertFalse(repeats(ids[:-2], ids[-2]))

    def test_against_brute_force(self):
        for history in itertools.product(range(2), repeat=10):
            for token in (0, 1):
                sequence = history + (token,)
                expected = any(
                    sequence[-p * n :] == sequence[-p:] * n
                    for p, n in ((1, 4), (2, 3), (3, 3))
                )
                self.assertEqual(repeats(history, token), expected)

    def test_next_legal_choice(self):
        scores = torch.tensor([[-float("inf"), 2.0, 1.0, 3.0]])
        self.assertEqual(pick(scores, [3, 3, 3], 3), 1)
        self.assertEqual(pick(scores, [1, 2, 3], 3), 3)
