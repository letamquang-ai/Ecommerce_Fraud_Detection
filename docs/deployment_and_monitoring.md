# Deployment and monitoring

| Part | Address |
|---|---|
| Review queue, scoring form and monitoring dashboard (Streamlit) | <https://ecommerce-fraud-review.onrender.com> |
| Scoring API (FastAPI) | <https://ecommerce-fraud-api.onrender.com/docs> |

Both run on Render's free plan and sleep when unused, so the first visit can take a minute or two.

Both services load `deploy_code/bundle/` and nothing else from the pipeline. The demo calls the API. If the API does not answer, the demo scores with its own copy of the model and says so at the top of the page.

## 1. The deployed model

The model is `xgboost_under`, the choice made in [model evaluation](model_evaluation.md), with thresholds from the same training run: review from 0.31487, block from 0.69217.

These thresholds differ slightly from [policy.json in the evaluation report](../reports/evaluation/policy.json) (0.31059 and 0.67288). The trained model behind that report was not committed, so all 20 configurations were trained again from the same data, features and settings. The same candidate won, but XGBoost gives slightly different trees on another machine. Thresholds only fit the model they were chosen on, so the bundle keeps the new pair together.

| Held-out test, both types | Evaluation report | Deployed model |
|---|---:|---:|
| Average precision | 0.2707 | 0.2702 |
| Recall | 31.5% | 31.2% |
| Precision | 18.7% | 18.8% |
| Fraud value covered by alerts | 75.1% | 75.1% |
| Payments sent to review | 0.73% | 0.74% |
| Legitimate payments blocked | 0.095% | 0.082% |

## 2. API

Interactive documentation is at `/docs`.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Readiness, model name and checksum |
| `GET /policy` | Thresholds and the cost assumptions behind them |
| `POST /score` | Score one payment |
| `POST /score/batch` | Score up to 200 payments, in order |
| `GET /monitoring/live` | Drift of the payments scored since the last restart |
| `GET /demo/transactions` | The held-out payments shown in the demo |

```bash
curl -X POST https://ecommerce-fraud-api.onrender.com/score -H "Content-Type: application/json" \
  -d '{"type": "TRANSFER", "amount": 250000, "account_age_days": 14, "device_known_days": 0, "dest_prior_tx_90d": 0}'
```

The answer holds `risk_score`, `decision_band` (`auto_approve`, `manual_review` or `auto_block`) and `triggered_signals`.

- **Input:** only `type` and `amount` are required. A field left out is scored as missing, as in training. Unknown fields are refused with status 422, so balances or labels cannot reach the model. Spelling variants and UTC times ending in `Z` are cleaned the same way as the training data.
- **Scope:** fraud only occurs in `TRANSFER` and `CASH_OUT`, so other types always score 0.
- **Score:** it ranks risk and overstates the real fraud probability, because the model was trained on undersampled data.
- **Device history:** the model reads how many customers have used a device. Send `device_customers_so_far` when you know it. Otherwise the API counts from the traffic it has seen since it started, and `device_history` in the answer says which was used.
- **Parity:** a test sends 1,000 held-out payments through the API path and gets the batch scores back to within 0.000001.

## 3. Hosting

[render.yaml](../render.yaml) describes both services: build and start commands, Python version, health checks and the API address the demo uses. Each needs about 250 to 270 MB of the 512 MB available.

- **First time:** in Render choose New > Blueprint, select this repository and the branch `task-5/deployment-monitoring`.
- **After a push:** open each service and choose Manual Deploy > Deploy latest commit. Render reads the repository as a public one, so it does not deploy by itself. After a change to `render.yaml`, use Manual sync on the Blueprint.
- **After the branch is merged:** change `branch` in `render.yaml` to `main` before deleting the branch.

Streamlit Community Cloud is not used because it only deploys repositories the signed-in user administers.

**Cold starts.** The demo waits up to 90 seconds for a sleeping API and shows a message. If the API still does not answer, the demo scores with its own copy of the model. The API scores one payment at start-up, so the first real request is not slowed by library loading.

**Speed.** The free CPU is slow. One payment takes about 0.3 seconds over the internet, and the 120 demo payments take 2 to 5 seconds in one batch. Send many payments to `/score/batch`, not one by one.

**Before a checkpoint:** open both links from a phone on mobile data, approve one payment, and score one payment.

The API is public and has no login. It stores no identifiers and keeps only the latest 5,000 scored payments in memory. Add authentication before using it with real data.

## 4. Monitoring results

`python -m monitor_code.run` replays the held-out period, 14 September to 1 October, as if the model were live. Drift is measured per day with PSI against the training data. Recall and precision use a rolling 3-day window, about 750 frauds.

![Rolling performance](../reports/monitoring/rolling_performance.png)

- **The model held up.** Recall stayed between 28.5% and 36.6%, against 31.9% on validation. No day asked for retraining.
- **Transfers are the weak spot.** Their recall was 20% to 30%, against 30% to 44% for cash-outs, and 2% to 6% of them went to review. The limits below apply to both types together, as they did when the thresholds were chosen, so this does not raise an action. Watch it separately.
- **Precision cannot be compared between days.** It climbs from 3% to over 70% because PaySim sends far fewer legitimate payments after 17 September, while the number of frauds per day stays the same. Recall does not depend on that mix.

![Daily drift](../reports/monitoring/daily_drift.png)

- **`event_hour`** is above the limit on 14 September only because the held-out period starts at 09:10 that day.
- **`failed_attempts_24h`** sits near 0.13 every day. The cause is in the training data: on 9 September the field was lost for 30% of payments. Newer data is the healthy side.

The [Evidently report](../reports/monitoring/evidently_drift_report.html) compares the last 7 days with training using the same measure and limit. Download it to open it.

## 5. Retraining triggers

The rules are in [triggers.py](../monitor_code/triggers.py). The limits were set before the replay was run.

| Rule | Limit | After 2 windows in a row |
|---|---|---|
| Score drift | PSI of the score ≥ 0.25 | Retrain |
| Input drift | at least 3 signals with PSI ≥ 0.25 | Retrain |
| Recall | below 80% of validation recall (25.5%), with at least 100 confirmed frauds | Retrain |
| Analyst workload | more than 1% of payments sent to review | Review the policy |
| Customer friction | more than 0.5% of legitimate payments blocked | Review the policy |

A single breach only means *watch*. In the replay this happened on 14, 21 and 28 September, each time with a review rate just above 1%.

**Do the rules react?** `python -m monitor_code.stress` breaks the payments on purpose from 22 September on:

| Simulated problem | Days until the first action | What caught it |
|---|---|---|
| None | no action | – |
| Amounts 5 times larger | 1, review policy | Review rate on the first day, as the day before was already on watch. Score drift follows |
| Device data lost | 2, retrain | Score drift (PSI up to 2.69) |
| Fraudsters move to amounts 20 times smaller | 3, retrain | Recall only, down to 12%. No input or score drift at all |

The last case is why drift checks cannot replace confirmed fraud labels: the model can fail while its inputs look normal.

**When a trigger fires**

1. Check the data first. A lost field or a changed unit is fixed at the source, not by retraining.
2. For *review policy*, choose new thresholds on recent labelled data with `eval_code.policy.choose` and keep the model.
3. For *retrain*, add the recent labelled period and rerun `model_code` and `eval_code`, with a newer period held out.
4. Deploy only if the new model beats the current one on that held-out period. Then rebuild the bundle, which also resets the drift reference.

## 6. Limitations

- Labels are assumed to be known the same day. Real fraud is often confirmed weeks later, so the recall rule would react later by the same delay.
- The replay covers 18 days of simulated payments. It says nothing about seasons or real fraudsters.
- `/monitoring/live` and the review queue live in memory. A restart clears them, and the demo payments are picked to fill the queue, so live drift on demo traffic is expected.
- Analysts' decisions can be downloaded but do not flow back into the recall calculation.
