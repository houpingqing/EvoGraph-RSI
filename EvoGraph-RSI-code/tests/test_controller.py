"""Regression tests for inheritance, gate rejection and replay validation."""

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from evograph.demo import sample
from evograph.evolution.mosaic import evolve_fold, apply_plans, seed_program
from evograph.__main__ import load_banks


class ControllerTest(unittest.TestCase):
    def test_seed_and_persistence(self):
        x = sample()
        plans = [
            evolve_fold(
                x["p"],
                x["flags"],
                x["windows"],
                x["fold"],
                i,
                allow_text2k=False,
                allow_escalate=False,
            )
            for i in range(3)
        ]
        seed = apply_plans(x, plans, max_gen=0)[0]
        np.testing.assert_allclose(seed, x["p"][:, [0, 1, 2]].mean(1))
        accepted = rejected = 0
        for plan in plans:
            parent = seed_program()
            for h in plan["history"]:
                if h["accept"]:
                    accepted += 1
                else:
                    rejected += 1
                    self.assertEqual(parent, h["inherited"])
                parent = h["inherited"]
            self.assertEqual(parent, plan["program"])
        self.assertGreater(accepted, 0)
        self.assertGreater(rejected, 0)

    def test_checksum_guard(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "evo.json").write_text('{"sha256":"invalid"}')
            (folder / "evo.npz").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                load_banks(folder)
