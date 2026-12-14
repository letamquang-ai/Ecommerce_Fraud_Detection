import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from model_code.inference import FraudModelScorer
from model_code.select import FEATURE_CACHE_PATH

from .experiment import sample_indices, synthesize
from .policy import Costs, capacity_table, choose, curve, evaluate


class PolicyTests(unittest.TestCase):
    @unittest.skipUnless(Path("models/evaluation/policy.json").exists() and FEATURE_CACHE_PATH.exists(),
                         "Run the full experiment for the deployment check")
    def test_handoff(self):
        policy = json.loads(Path("models/evaluation/policy.json").read_text())
        cuts = policy["thresholds"]
        scorer = FraudModelScorer.from_path("models/evaluation/pipeline.joblib")
        data = pd.read_parquet(FEATURE_CACHE_PATH, filters=[("split", "=", "val")])
        scores = np.load(f"data/evaluation/{policy['candidate']}.npy")
        for band, mask in (
            ("auto_approve", scores < cuts["review"]),
            ("manual_review", (scores >= cuts["review"]) & (scores < cuts["block"])),
            ("auto_block", scores >= cuts["block"]),
        ):
            for i in np.flatnonzero(mask)[:3]:
                answer = scorer.score_transaction(data.iloc[i].to_dict(), thresholds=cuts)
                self.assertAlmostEqual(answer["fraud_probability"], scores[i], delta=1e-6)
                self.assertEqual(answer["decision_band"], band)

    def test_exact_optimizer(self):
        rng = np.random.default_rng(123)
        for _ in range(12):
            y = np.array([0, 1]*8)
            score = rng.random(16).round(1)
            amount = rng.integers(0, 100, 16)
            t = curve(y, score, amount)
            costs = Costs(12, 2, capacity=.25, max_block_fpr=.25)
            cut = choose(t, costs)
            actual = evaluate(y, score, amount, cut, costs)
            feasible = []
            for review in t.threshold:
                for block in t.threshold[t.threshold >= review]:
                    b = score >= block
                    r = (score >= review) & ~b
                    if r.sum() <= 4 and (b & (y == 0)).sum() <= 2:
                        missed = amount*y*(~b)*(1-r*.9)
                        feasible.append(.5*missed.sum()+2*r.sum()+12*(b & (y == 0)).sum())
            self.assertAlmostEqual(actual["cost"], min(feasible))
            self.assertEqual(sum(actual[k] for k in ("tp", "fp", "fn", "tn")), 16)

    def test_ties_and_no_alert(self):
        t = curve([0, 1], [1, 1], [1, 10])
        self.assertTrue((capacity_table(t).depth == 0).all())
        cut = choose(t, Costs(100, 10))
        self.assertGreater(cut["review"], 1)

    def test_sampling(self):
        y = np.r_[np.zeros(100), np.ones(10)]
        for method, expected in [("under", 60), ("over", 120)]:
            idx = sample_indices(y, method, 5)
            self.assertEqual(len(idx), expected)
            self.assertEqual((y[idx] == 0).sum(), 5*y[idx].sum())
            np.testing.assert_array_equal(idx, sample_indices(y, method, 5))

    def test_smotenc(self):
        x = pd.DataFrame(dict(split="train", type="TRANSFER", isFraud=[1]*10+[0]*100,
                              amount=np.arange(110), account_age_days=np.arange(110)+4,
                              device_known_days=2, dest_prior_tx_90d=1, channel="app",
                              os="Android", browser=None, device_is_shared=False))
        new = synthesize(x, 22)
        self.assertEqual(len(new), 12)
        self.assertTrue((new.device_known_days <= new.account_age_days).all())
        x.loc[0, "split"] = "val"
        with self.assertRaises(ValueError):
            synthesize(x, 22)


if __name__ == "__main__":
    unittest.main()
