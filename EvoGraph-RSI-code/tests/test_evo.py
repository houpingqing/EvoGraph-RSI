"""Offline unit and end-to-end tests for EvoGraph-RSI (18 views, co-evolution + escalation)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import evograph.collection.hd as hd
import evograph.evolution.mosaic as er
import evograph.evaluation.mosaic as se
import evograph.reader.views as views


class TestViewsAndLayouts(unittest.TestCase):
    def test_mosaic_layouts_exact_size(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "f.jpg"
            Image.new("RGB", (384, 216), (40, 120, 200)).save(p)
            import base64, io

            for k in (4, 9, 16):
                b64 = views.sheet([p] * k, k)
                raw = base64.b64decode(b64.split(",", 1)[1])
                with Image.open(io.BytesIO(raw)) as im:
                    self.assertEqual(im.size, (768, 432))
                b64_hd = hd.hd_sheet([p] * k, k)
                raw_hd = base64.b64decode(b64_hd.split(",", 1)[1])
                with Image.open(io.BytesIO(raw_hd)) as im:
                    self.assertEqual(im.size, (1152, 648))

    def test_view_order_pairs(self):
        self.assertEqual(len(er.VIEWS), 18)
        self.assertEqual(len(er.FWD_VIEWS), 8)
        self.assertEqual(len(er.REV_VIEWS), 9)
        self.assertEqual(len(er.ALL_PAIRS), 72)
        self.assertEqual(len(er.NO_TEXT_PAIRS), 56)
        self.assertEqual(er.COARSE_PAIRS, [[1, 2], [1, 3]])


class TestCertifiedStopping(unittest.TestCase):
    def test_linear_certificate_exact_guarantee(self):
        rng = np.random.default_rng(42)
        for gamma in (0.0, 0.25, 0.5):
            for w in ([1.0, 1.0, 1.0], [0.0, 1.15, 0.85], [0.25, 1.0, 1.0]):
                agg = dict(w=w, gamma=gamma, mode="linear")
                obs2 = rng.dirichlet([0.5, 0.5, 0.5, 0.5], size=(500, 2))
                safe = er.certified_stop(obs2, agg)
                p2 = er.aggregate(
                    np.concatenate([obs2, np.zeros((500, 1, 4))], axis=1),
                    dict(w=[w[0], w[1], 0.0], gamma=gamma, mode="linear"),
                )
                w2_winner = p2.argmax(axis=1)
                for adv in range(4):
                    p3 = np.zeros((500, 1, 4))
                    p3[:, 0, adv] = 1.0
                    p_full = er.aggregate(np.concatenate([obs2, p3], axis=1), agg)
                    self.assertTrue(
                        np.all(p_full[safe].argmax(axis=1) == w2_winner[safe])
                    )

    def test_multi_step_escalation_certificate(self):
        rng = np.random.default_rng(11)
        obs_core = rng.dirichlet([0.3, 0.3, 0.3, 0.3], size=(400, 3))
        agg = dict(w=[0.0, 1.0, 1.0], gamma=0.25, mode="linear")
        w_e = 0.70
        S_core = er._score_terms(obs_core, agg["w"], agg["gamma"], agg["mode"])
        skip_both = er.margin(S_core) > er.certified_bound(2.0 * w_e, agg["mode"])
        self.assertTrue(skip_both.any())
        w_core = S_core.argmax(axis=1)
        for adv in range(4):
            e_adv = np.zeros((400, 2, 4))
            e_adv[:, :, adv] = 1.0
            S_tot = S_core + er._score_terms(
                e_adv, [w_e, w_e], agg["gamma"], agg["mode"]
            )
            self.assertTrue(
                np.all(S_tot[skip_both].argmax(axis=1) == w_core[skip_both])
            )

    def test_boundary_equality_does_not_stop(self):
        agg = dict(w=[1.0, 1.0, 1.0], gamma=0.0, mode="linear")
        obs2 = np.array([[[0.75, 0.25, 0.0, 0.0], [0.75, 0.25, 0.0, 0.0]]])
        self.assertFalse(bool(er.certified_stop(obs2, agg)[0]))


class TestEndToEndSyntheticRSI(unittest.TestCase):
    def _synthetic_data(self):
        rng = np.random.default_rng(2026)
        n = 900
        fold = np.arange(n) // 300
        flags = rng.random((n, len(views.EVO_FLAGS))) < 0.35
        windows = rng.integers(10, 250, size=n)
        p = np.zeros((n, len(er.VIEWS), 4), dtype=float)
        base_signal = rng.normal(0.35, 1.2, size=(n, 4))
        base_signal[:, 0] += 0.25
        for v in range(len(er.VIEWS)):
            noise = rng.normal(0.0, 0.9, size=(n, 4))
            bonus = np.zeros(n)
            if v in (1, 2):
                bonus += 0.35
            elif v == 3:
                bonus += 0.40
            elif v in (11, 12, 13):
                bonus += 0.70
            elif v in (16, 17):
                bonus += 0.75
            else:
                bonus += 0.45
            logits = base_signal + noise
            logits[:, 0] += bonus
            logits -= logits.max(axis=1, keepdims=True)
            ex = np.exp(logits)
            p[:, v] = ex / ex.sum(axis=1, keepdims=True)
        tokens = np.full((n, len(er.VIEWS)), views.REVIEW_TOKENS, dtype=int)
        tokens[:, 0] = 1541
        tokens[:, 16:] = 1717
        tasks = np.array(
            [
                "Temporal Reasoning",
                "Object Reasoning",
                "Information Synopsis",
                "Counting Problem",
            ]
        )[rng.integers(4, size=n)]
        domains = np.array(["Knowledge", "Sports", "Life Record"])[
            rng.integers(3, size=n)
        ]
        first_rank = np.array(
            [
                int(np.argsort(-p[i, 0], kind="stable").tolist().index(0)) + 1
                for i in range(n)
            ]
        )
        return dict(
            fold=fold,
            p=p,
            tokens=tokens,
            windows=windows,
            flags=flags,
            domain=domains,
            task=tasks,
            first_rank=first_rank,
        )

    def test_fold_isolation_and_full_scoring(self):
        x = self._synthetic_data()
        p_ref = er.evolve_fold(x["p"], x["flags"], x["windows"], x["fold"], 0)
        x_mut = {k: v.copy() for k, v in x.items()}
        x_mut["p"][x_mut["fold"] == 0] = 0.25
        x_mut["flags"][x_mut["fold"] == 0] = False
        p_mut = er.evolve_fold(
            x_mut["p"], x_mut["flags"], x_mut["windows"], x_mut["fold"], 0
        )
        self.assertEqual(p_ref, p_mut)

        plans = er.train_all_variants(x)
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "res"
            stats, _ = se.score_all(x, plans, dest)
            self.assertGreater(stats["evograph_rsi"]["acc"], stats["fixed"]["acc"])
            self.assertEqual(
                stats["evograph_rsi"]["correct"], stats["evograph_rsi_safe"]["correct"]
            )
            for fn in (
                "metrics.csv",
                "paired.csv",
                "groups.csv",
                "rounds.csv",
                "items.csv",
                "views.csv",
                "audit.json",
            ):
                self.assertTrue((dest / fn).exists())


class TestVisual(unittest.TestCase):
    def test_isolation(self):
        import evograph.evolution.visual as ev2
        from evograph.demo import sample

        x = sample()
        plans, _ = ev2.evolve_v2_folds(x, ev2.ALL_VISUAL_IDX, False)
        x["p"][x["fold"] == 0] = 0.25
        changed, _ = ev2.evolve_v2_folds(x, ev2.ALL_VISUAL_IDX, False)
        self.assertEqual(changed[0], plans[0])
