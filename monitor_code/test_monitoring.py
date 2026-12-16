"""python -m unittest monitor_code.test_monitoring"""
import json
import unittest

import numpy as np
import pandas as pd

from .drift import CATEGORICAL, FEATURES, NUMERIC, fit_reference, psi
from .run import performance
from .triggers import Rules, apply_rules


def signals(n, seed, shift=0.0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({name: rng.normal(shift, 1, n) for name in NUMERIC})
    frame["province_mismatch"] = rng.integers(0, 2, n).astype(float)
    frame.loc[rng.random(n) < .05, "log_account_age"] = np.nan
    for name in CATEGORICAL:
        frame[name] = rng.choice(["a", "b"], n, p=[.8, .2])
    return frame[FEATURES]


def windows(**columns):
    base = dict(score_psi=0., shifted_inputs=0, frauds=500, recall=.3, review_rate=.005, block_fpr=.001)
    return pd.DataFrame({**{k: [v] * 4 for k, v in base.items()}, **columns})


class DriftTests(unittest.TestCase):
    def setUp(self):
        # Through JSON, as the API reads it.
        self.reference = json.loads(json.dumps(fit_reference(signals(50_000, 0))))

    def test_same_distribution_is_quiet(self):
        self.assertLess(psi(self.reference, signals(5_000, 1)).max(), 0.02)

    def test_shift_missing_and_new_category_are_seen(self):
        self.assertGreater(psi(self.reference, signals(5_000, 1, shift=1))["log_amount"], 0.25)
        current = signals(5_000, 1)
        current["log_account_age"] = np.nan
        current["os"] = "new system"
        values = psi(self.reference, current)
        self.assertGreater(values["log_account_age"], 0.25)
        self.assertGreater(values["os"], 0.25)
        self.assertTrue(np.isfinite(values).all())

    def test_hand_calculation(self):
        reference = fit_reference(signals(1_000, 0))
        reference["features"] = {"type": {"kind": "categorical", "levels": ["a", "b"], "shares": [.5, .5, 0.]}}
        value = psi(reference, pd.DataFrame({"type": ["a"] * 8 + ["b"] * 2}))["type"]
        self.assertAlmostEqual(value, .3 * np.log(.8 / .5) + (-.3) * np.log(.2 / .5))


class TriggerTests(unittest.TestCase):
    def actions(self, **columns):
        return apply_rules(windows(**columns), baseline_recall=.3).action.tolist()

    def test_quiet(self):
        self.assertEqual(self.actions(), ["ok"] * 4)

    def test_one_breach_only_watches(self):
        self.assertEqual(self.actions(score_psi=[0, .3, 0, .3]), ["ok", "watch", "ok", "watch"])

    def test_repeated_breaches_act(self):
        self.assertEqual(self.actions(recall=[.3, .2, .2, .3]), ["ok", "watch", "retrain", "ok"])
        self.assertEqual(self.actions(shifted_inputs=[3, 3, 0, 0]), ["watch", "retrain", "ok", "ok"])
        self.assertEqual(self.actions(review_rate=[.02, .02, .02, 0]), ["watch", "review_policy", "review_policy", "ok"])

    def test_retraining_wins_over_policy(self):
        self.assertEqual(self.actions(review_rate=[.02] * 4, recall=[.1] * 4)[-1], "retrain")

    def test_recall_needs_enough_frauds(self):
        self.assertEqual(self.actions(recall=[.1] * 4, frauds=[Rules().min_frauds - 1] * 4), ["ok"] * 4)

    def test_skipped_day_is_not_a_breach(self):
        self.assertEqual(self.actions(score_psi=[.3, np.nan, .3, np.nan]), ["watch", "ok", "watch", "ok"])


class PerformanceTests(unittest.TestCase):
    def test_counts(self):
        rows = pd.DataFrame({"score": [.9, .5, .9, .1, .1], "isFraud": [1, 1, 0, 1, 0],
                             "amount": [10., 20., 5., 70., 5.]})
        got = performance(rows, {"review": .4, "block": .8})
        self.assertAlmostEqual(got["recall"], 2 / 3)
        self.assertAlmostEqual(got["precision"], 2 / 3)
        self.assertAlmostEqual(got["amount_recall"], .3)
        self.assertAlmostEqual(got["review_rate"], .2)
        self.assertAlmostEqual(got["block_fpr"], .5)


if __name__ == "__main__":
    unittest.main()
