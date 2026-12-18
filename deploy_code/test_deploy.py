"""Checks of the deployed bundle, the API contract and the demo client.

    python -m unittest deploy_code.test_deploy
"""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from model_code.select import FEATURE_CACHE_PATH
from model_code import config as C

from . import config as D
from .api import app
from .client import ApiUnavailable, HttpScorer, demo_transactions
from .schemas import Transaction
from .service import FraudService

SAMPLE = Transaction.model_config["json_schema_extra"]["example"]


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = TestClient(app)
        cls.client = cls.context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)

    def score(self, **changes):
        return self.client.post("/score", json={**SAMPLE, **changes})

    def test_score_and_bands(self):
        cuts = self.client.get("/policy").json()["thresholds"]
        seen = set()
        for row in demo_transactions():
            answer = self.client.post("/score", json=row["transaction"])
            self.assertEqual(answer.status_code, 200, answer.text)
            answer = answer.json()
            score = answer["risk_score"]
            expected = ("auto_block" if score >= cuts["block"] else
                        "manual_review" if score >= cuts["review"] else "auto_approve")
            # The API decides on the unrounded score, so skip a value that rounds onto a cutoff.
            if min(abs(score - c) for c in cuts.values()) > 1e-6:
                self.assertEqual(answer["decision_band"], expected)
            seen.add(answer["decision_band"])
        self.assertEqual(seen, {"auto_approve", "manual_review", "auto_block"})

    def test_out_of_scope_type_is_not_scored(self):
        answer = self.score(type="payment").json()
        self.assertEqual((answer["risk_score"], answer["in_fraud_scope"]), (0.0, False))

    def test_invalid_input_is_rejected(self):
        for changes in (dict(amount=-1), dict(type="REFUND"), dict(isFraud=1), dict(oldbalanceOrg=10),
                        dict(event_time="yesterday"), dict(event_time="2026-09-25T02:15:00+09:00")):
            self.assertEqual(self.score(**changes).status_code, 422, changes)
        self.assertEqual(self.client.post("/score", json={"type": "TRANSFER"}).status_code, 422)
        too_many = {"transactions": [SAMPLE] * (D.MAX_BATCH + 1)}
        self.assertEqual(self.client.post("/score/batch", json=too_many).status_code, 422)

    def test_sparse_input_is_scored(self):
        answer = self.client.post("/score", json={"type": "CASH_OUT", "amount": 1000})
        self.assertEqual(answer.status_code, 200)
        self.assertEqual(answer.json()["device_history"], "none")

    def test_raw_spellings_and_utc_match_clean_input(self):
        clean = self.score(device_customers_so_far=1).json()
        raw = self.score(device_customers_so_far=1, event_time="2026-09-24T19:15:00Z", channel="Website",
                         os="win", browser="google chrome", billing_province="hanoi", dest_province="HCM").json()
        self.assertEqual(raw["risk_score"], clean["risk_score"])
        self.assertEqual(raw["triggered_signals"], clean["triggered_signals"])

    def test_device_sharing_is_remembered(self):
        first = self.score(device_id="shared-test", customer_id="A").json()
        again = self.score(device_id="shared-test", customer_id="A").json()
        second = self.score(device_id="shared-test", customer_id="B").json()
        self.assertNotIn("shared_device", first["triggered_signals"] + again["triggered_signals"])
        self.assertIn("shared_device", second["triggered_signals"])
        self.assertEqual(first["risk_score"], again["risk_score"])

    def test_live_monitoring(self):
        service = self.client.app.state.service
        service.recent.clear()
        self.assertEqual(self.client.get("/monitoring/live").json()["status"], "collecting")
        for _ in range(D.MIN_LIVE // 100):
            self.client.post("/score/batch", json={"transactions": [SAMPLE] * 100})
        answer = self.client.get("/monitoring/live").json()
        # One payment repeated 200 times looks nothing like the training data.
        self.assertEqual((answer["status"], answer["transactions"]), ("drift", D.MIN_LIVE))
        self.assertEqual(sum(answer["band_share"].values()), 1)

    def test_identifiers_are_not_kept(self):
        self.score()
        kept = self.client.app.state.service.recent[-1]
        self.assertFalse({"transaction_id", "customer_id", "device_id"} & set(kept))


class BundleTests(unittest.TestCase):
    def test_bundle_is_small_and_has_no_label_in_requests(self):
        self.assertLess(sum(p.stat().st_size for p in D.BUNDLE.iterdir()), 2_000_000)
        self.assertNotIn("isFraud", json.dumps([r["transaction"] for r in demo_transactions()]))

    def test_mismatched_policy_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "bundle"
            shutil.copytree(D.BUNDLE, copy)
            policy = json.loads((copy / "policy.json").read_text())
            policy["thresholds"]["block"] = 0.9
            (copy / "policy.json").write_text(json.dumps(policy))
            with self.assertRaises(RuntimeError):
                FraudService(copy)

    @unittest.skipUnless(FEATURE_CACHE_PATH.exists(), "Needs the history cache")
    def test_api_matches_batch_scores_on_held_out_rows(self):
        """The same payments, sent as sparse JSON without cleaning flags, get the batch score."""
        test = pd.read_parquet(FEATURE_CACHE_PATH, filters=[("split", "=", "test")])
        rows = pd.concat([test[test.isFraud == 1].sample(300, random_state=C.SEED),
                          test.sample(700, random_state=C.SEED)]).reset_index(drop=True)
        service = FraudService()
        expected = service.scorer.pipeline.predict_proba(rows)[:, 1]
        actual = []
        for record in rows.to_dict("records"):
            sent = {f: record[f] for f in Transaction.model_fields if f in record and pd.notna(record[f])}
            if "event_time" in sent:
                sent["event_time"] = str(sent["event_time"])
            sent = json.loads(Transaction(**sent).model_dump_json())
            actual.append(service.score(sent)["risk_score"])
        np.testing.assert_allclose(actual, expected, atol=1e-6)


    def test_batch_matches_the_single_transaction_scorer(self):
        """Mixed types, gaps, spellings and time formats in one batch, against the modelling code's scorer."""
        rows = [r["transaction"] for r in demo_transactions()[:40]]
        rows += [SAMPLE, {"type": "PAYMENT", "amount": 5.0}, {"type": "CASH_OUT", "amount": 9e5},
                 {**SAMPLE, "event_time": "2026-09-24T19:15:00Z", "channel": "Website", "billing_province": "hanoi"},
                 {**SAMPLE, "event_time": "2026-09-25T02:15"}]
        one_by_one, batch = FraudService(), FraudService()
        answers = batch.score_many(rows)
        for row, answer in zip(rows, answers):
            record = dict(row)
            history, _ = one_by_one._history(record)
            expected = one_by_one.scorer.score_transaction(
                record, precomputed_history=history, thresholds=one_by_one.policy["thresholds"])
            self.assertAlmostEqual(answer["risk_score"], expected["fraud_probability"], places=6)
            self.assertEqual(answer["decision_band"], expected["decision_band"])
            self.assertEqual(answer["triggered_signals"], expected["triggered_signals"])


class ClientTests(unittest.TestCase):
    def test_waits_for_a_sleeping_service(self):
        calls = []

        def handler(request):
            calls.append(request.url.path)
            return httpx.Response(200 if len(calls) > 1 else 503)

        HttpScorer("http://api", httpx.MockTransport(handler), cold_start=1).wake()
        self.assertEqual(len(calls), 2)

    def test_gives_up_clearly(self):
        scorer = HttpScorer("http://api", httpx.MockTransport(lambda r: httpx.Response(503)), cold_start=0)
        with self.assertRaises(ApiUnavailable):
            scorer.wake()
        with self.assertRaises(ApiUnavailable):
            scorer.score([SAMPLE])


class DemoTests(unittest.TestCase):
    def run_app(self, url=""):
        with mock.patch.dict("os.environ", {"FRAUD_API_URL": url}), \
                mock.patch("deploy_code.client.COLD_START_S", 0):
            app = AppTest.from_file(str(D.ROOT / "deploy_code" / "streamlit_app.py"), default_timeout=60).run()
        self.assertFalse(app.exception)
        return app

    def test_decisions_move_payments_out_of_the_queue(self):
        app = self.run_app()
        waiting = int(app.metric[1].value)
        next(b for b in app.button if b.label == "Block").click().run()
        next(b for b in app.button if b.label == "Approve").click().run()
        self.assertFalse(app.exception)
        self.assertEqual([m.value for m in app.metric[1:5]], [str(waiting - 2), app.metric[2].value, "1", "1"])
        self.assertTrue(any("of 2" in m.value for m in app.markdown))

    def test_single_payment(self):
        app = self.run_app()
        next(b for b in app.button if b.label == "Score payment").click().run()
        self.assertFalse(app.exception)
        self.assertIn("Decision", [m.label for m in app.metric])

    def test_falls_back_when_the_api_is_down(self):
        app = self.run_app("http://127.0.0.1:9")
        self.assertIn("API unavailable", app.caption[0].value)
        self.assertGreater(int(app.metric[1].value), 0)


if __name__ == "__main__":
    unittest.main()
