"""Analyst review queue, single-payment scoring and monitoring dashboard.

    streamlit run deploy_code/streamlit_app.py

Set FRAUD_API_URL (environment variable or Streamlit secret) to score through the deployed API.
Without it the app loads the same model itself.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:   # Streamlit puts this folder on the path, not the repository root
    sys.path.insert(0, str(ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from clean_code import reference as R
from deploy_code.client import ApiUnavailable, HttpScorer, LocalScorer, demo_transactions
from monitor_code.triggers import Rules

REPORTS = ROOT / "reports" / "monitoring"
STATUS = {"auto_approve": "Auto-approved", "manual_review": "Waiting for review", "auto_block": "Auto-blocked"}
SIGNALS = {"new_device": "New device", "first_time_payee": "First-time payee",
           "night_hour_00_05": "Between 00:00 and 05:59", "failed_attempts_24h": "Failed attempts in the last 24 h",
           "young_account_lt_30d": "Account younger than 30 days", "foreign_ip": "IP outside the billing country",
           "shared_device": "Device used by several customers", "province_mismatch": "Billing and destination provinces differ",
           "ip_distance_gt_500km": "IP more than 500 km away", "web_session": "Web session"}
SCOPES = {"all": "Both types", "TRANSFER": "Transfer", "CASH_OUT": "Cash out"}
COLORS = ["#257de0", "#f47230", "#00b894"]
ACTIONS = {"ok": "✅ OK", "watch": "👀 Watch", "review_policy": "⚖️ Review policy", "retrain": "🔁 Retrain"}


def api_url() -> str | None:
    if url := os.environ.get("FRAUD_API_URL"):
        return url
    try:
        return st.secrets.get("FRAUD_API_URL")
    except FileNotFoundError:   # no secrets file at all
        return None


@st.cache_resource(show_spinner=False)
def local_scorer() -> LocalScorer:
    return LocalScorer()


@st.cache_resource(show_spinner=False)
def http_scorer(url: str) -> HttpScorer:
    return HttpScorer(url)


def connect():
    """Return (scorer, description). Falls back to the local model, and says so."""
    url = api_url()
    if not url:
        return local_scorer(), "Scoring inside this app"
    if st.session_state.get("api_down"):
        return local_scorer(), "API unavailable. Scoring inside this app with the same model"
    scorer = http_scorer(url)
    if not st.session_state.get("api_awake"):
        with st.spinner("Waking the scoring API. After a quiet period this takes up to a minute."):
            try:
                scorer.wake()
                st.session_state.api_awake = True
            except ApiUnavailable:
                st.session_state.api_down = True
                return connect()
    return scorer, f"Scoring through {url}"


def load_queue(scorer) -> pd.DataFrame:
    demo = demo_transactions()
    scores = scorer.score([row["transaction"] for row in demo])
    queue = pd.DataFrame([row["transaction"] for row in demo])
    queue["risk_score"] = [s["risk_score"] for s in scores]
    queue["signals"] = [s["triggered_signals"] for s in scores]
    queue["status"] = [STATUS[s["decision_band"]] for s in scores]
    queue["confirmed_fraud"] = [row["confirmed_fraud"] for row in demo]
    return queue.set_index("transaction_id")


def queue_tab(scorer) -> None:
    if "queue" not in st.session_state:
        with st.spinner("Scoring payments"):
            st.session_state.queue = load_queue(scorer)
    queue = st.session_state.queue
    counts = queue.status.value_counts()
    order = [*STATUS.values(), "Approved by analyst", "Blocked by analyst"]
    for column, name in zip(st.columns(len(order)), order):
        column.metric(name, int(counts.get(name, 0)))
    st.caption("Held-out payments. Flagged ones are over-represented on purpose: in real traffic "
               "fewer than 1 in 100 payments needs a review.")

    picked = st.segmented_control("Show", order, default="Waiting for review", key="show") or "Waiting for review"
    view = queue[queue.status == picked].sort_values("risk_score", ascending=False)
    left, right = st.columns([3, 2], gap="large")
    with left:
        if view.empty:
            st.info("Nothing here.")
            return
        event = st.dataframe(
            view.reset_index()[["transaction_id", "event_time", "type", "amount", "risk_score"]],
            hide_index=True, on_select="rerun", selection_mode="single-row", key=f"table_{picked}_{len(view)}",
            column_config={
                "transaction_id": "Payment", "event_time": "Time", "type": "Type",
                "amount": st.column_config.NumberColumn("Amount", format="localized"),
                "risk_score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=1, format="%.3f")})
    rows = event.selection.rows
    payment = view.iloc[rows[0] if rows else 0]
    with right:
        st.subheader(payment.name)
        st.write(f"**{payment.type}** of **{payment.amount:,.2f}**, risk score **{payment.risk_score:.3f}**")
        if picked == "Waiting for review":
            approve, block = st.columns(2)
            for button, label, status in ((approve, "Approve", "Approved by analyst"),
                                          (block, "Block", "Blocked by analyst")):
                if button.button(label, width="stretch", key=f"{label}_{payment.name}"):
                    queue.loc[payment.name, "status"] = status
                    st.rerun()
        st.markdown("\n".join(f"- {SIGNALS[s]}" for s in payment.signals) or "No risk signal is active.")
        with st.expander("All fields"):
            hidden = ["risk_score", "signals", "status", "confirmed_fraud"]
            st.dataframe(payment.drop(hidden).dropna().astype(str).rename("Value"))


def decisions(queue: pd.DataFrame) -> None:
    decided = queue[queue.status.str.endswith("by analyst")]
    if len(decided):
        right_calls = ((decided.status == "Blocked by analyst") == decided.confirmed_fraud).sum()
        st.divider()
        st.write(f"**{right_calls} of {len(decided)}** of your decisions match the confirmed outcome.")
        export = decided.drop(columns="signals").reset_index().to_csv(index=False).encode("utf-8")
        st.download_button("Download decisions", export, "analyst_decisions.csv", "text/csv")


def score_tab(scorer) -> None:
    with st.form("payment"):
        a, b, c = st.columns(3)
        payment = {
            "type": a.selectbox("Type", ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"]),
            "amount": a.number_input("Amount", min_value=0.0, value=250_000.0, step=10_000.0),
            "event_time": f"2026-09-25 {a.slider('Hour of day', 0, 23, 2):02d}:15:00",
            "failed_attempts_24h": a.number_input("Failed attempts in 24 h", 0, 50, 2),
            "account_age_days": b.number_input("Account age (days)", 0, 10_000, 14),
            "device_known_days": b.number_input("Device known for (days)", 0, 10_000, 0),
            "dest_prior_tx_90d": b.number_input("Earlier payments to this payee", 0, 1_000, 0),
            "device_customers_so_far": b.number_input("Customers on this device", 1, 100, 1),
            "billing_province": c.selectbox("Billing province", R.PROVINCES),
            "dest_province": c.selectbox("Destination province", R.PROVINCES, index=1),
            "ip_country": c.selectbox("IP country", ["VN", "SG", "US", "CN", "KH"]),
            "ip_distance_km": c.number_input("IP distance (km)", 0.0, 20_000.0, 30.0),
            "billing_country": "VN",
        }
        session = st.segmented_control("Session", ["Web", "Android app", "iOS app"], default="Web")
        sent = st.form_submit_button("Score payment", type="primary")
    if sent:
        payment |= ({"channel": "web", "os": "Windows", "browser": "Chrome"} if session in ("Web", None)
                    else {"channel": "app", "os": session.split()[0]})
        result = scorer.score([payment])[0]
        a, b = st.columns(2)
        a.metric("Risk score", f"{result['risk_score']:.3f}")
        b.metric("Decision", {"auto_approve": "Approve", "manual_review": "Send to review",
                              "auto_block": "Block"}[result["decision_band"]])
        st.markdown("\n".join(f"- {SIGNALS[s]}" for s in result["triggered_signals"]))
        if result["note"]:
            st.info("Only transfers and cash-outs carry fraud in the training data, so other types always score 0.")
    cuts = scorer.policy()["thresholds"]
    st.caption(f"Review from {cuts['review']:.4f}, block from {cuts['block']:.4f}. "
               "The score ranks risk. It is not the probability of fraud.")


def line(data: pd.DataFrame, column: str, title: str, limit: float | None = None, name: str = "") -> alt.Chart:
    data = data.assign(Scope=data.scope.map(SCOPES), day=pd.to_datetime(data.day))
    chart = alt.Chart(data, title=title).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=45)).encode(
        x=alt.X("day:T", title=None, axis=alt.Axis(format="%d %b", grid=False)),
        y=alt.Y(f"{column}:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domainMin=0)),
        color=alt.Color("Scope:N", sort=list(SCOPES.values()), legend=alt.Legend(orient="bottom", title=None),
                        scale=alt.Scale(domain=list(SCOPES.values()), range=COLORS)),
        tooltip=[alt.Tooltip("day:T", title="Window ends", format="%d %b"), "Scope:N",
                 alt.Tooltip(f"{column}:Q", title=title, format=".2%"),
                 alt.Tooltip("frauds:Q", title="Frauds", format=",")])
    if limit is not None:
        base = alt.Chart(pd.DataFrame({"y": [limit], "label": [f"{name} {limit:.1%}"]}))
        chart += (base.mark_rule(strokeDash=[6, 4], strokeWidth=1.5, color="#888888").encode(y="y:Q")
                  + base.mark_text(align="right", dx=-2, dy=-7, color="#888888").encode(x=alt.value("width"), y="y:Q", text="label:N"))
    return chart.properties(height=280)


def live_traffic(scorer) -> None:
    st.subheader("Live traffic")
    live = scorer.live_drift()
    if live["status"] == "collecting":
        st.info(f"{live['transactions']} of {live['needed']} transfers and cash-outs scored since the last restart. "
                "Drift is measured once there are enough.")
        return
    names = ", ".join(live["shifted_inputs"]) or "none"
    (st.warning if live["status"] == "drift" else st.success)(
        f"Last {live['transactions']:,} payments: score PSI {live['score_psi']:.3f}, shifted signals: {names}.")
    st.caption("Demo payments are picked to fill the queue, so they differ from the training data by design.")


def monitoring_tab() -> None:
    summary = json.loads((REPORTS / "summary.json").read_text(encoding="utf-8"))
    status = pd.read_csv(REPORTS / "daily_status.csv")
    rolling = pd.read_csv(REPORTS / "rolling_performance.csv")
    drift = pd.read_csv(REPORTS / "daily_drift.csv")
    rules = Rules(**summary["rules"])
    last, before = status.iloc[-1], summary["validation"]

    st.caption(f"Replay of the held-out period, {status.day.iloc[0]} to {status.day.iloc[-1]}, as if the model were live. "
               f"Rates use a {summary['performance_window_days']}-day window.")
    a, b, c, d = st.columns(4)
    a.metric("Action on the last day", ACTIONS[last.action])
    b.metric("Recall", f"{last.recall:.1%}", f"{100 * (last.recall - before['recall']):+.1f} pts vs validation")
    c.metric("Precision", f"{last.precision:.1%}", f"{100 * (last.precision - before['precision']):+.1f} pts vs validation", delta_color="off")
    d.metric("Review rate", f"{last.review_rate:.2%}", f"{100 * (last.review_rate - before['review_rate']):+.2f} pts vs validation",
             delta_color="inverse")

    st.caption("Precision rises because the simulator sends far fewer legitimate payments after 17 September, "
               "not because the model improved. Compare days by recall. The limits apply to both types together.")

    left, right = st.columns(2)
    left.altair_chart(line(rolling, "recall", "Recall", rules.recall_floor * before["recall"], "Retrain floor"))
    right.altair_chart(line(rolling, "precision", "Precision"))
    left.altair_chart(line(rolling, "review_rate", "Review rate", rules.max_review_rate, "Limit"))
    right.altair_chart(line(rolling, "block_fpr", "False-block rate", rules.max_block_fpr, "Limit"))

    signals = drift.groupby("signal").psi.max().sort_values(ascending=False).index.tolist()
    heat = alt.Chart(drift, title=f"Daily drift from the training data (PSI, limit {rules.psi_limit})").mark_rect(
        stroke="white", strokeWidth=2).encode(
        x=alt.X("day:O", title=None, axis=alt.Axis(labelAngle=-45)),
        y=alt.Y("signal:N", sort=signals, title=None, axis=alt.Axis(labelLimit=220, labelOverlap=False)),
        color=alt.Color("psi:Q", title="PSI", scale=alt.Scale(domain=[0, 2 * rules.psi_limit], clamp=True,
                                                              range=["#eef5fe", "#0e3d7e"])),
        tooltip=["day:O", "signal:N", alt.Tooltip("psi:Q", title="PSI", format=".3f")])
    st.altair_chart(heat.properties(height=440))

    st.subheader("Daily decisions")
    st.dataframe(status.assign(action=status.action.map(ACTIONS))[
        ["day", "action", "recall", "precision", "review_rate", "block_fpr", "score_psi", "shifted_names", "frauds"]],
        hide_index=True, column_config={
            "day": "Day", "action": "Action", "shifted_names": "Shifted signals", "frauds": "Frauds",
            "score_psi": st.column_config.NumberColumn("Score PSI", format="%.3f"),
            **{k: st.column_config.NumberColumn(v, format="percent") for k, v in (
                ("recall", "Recall"), ("precision", "Precision"), ("review_rate", "Review rate"),
                ("block_fpr", "False-block rate"))}})


def main() -> None:
    st.set_page_config(page_title="Payment fraud review", page_icon="🛡️", layout="wide")
    st.title("Payment fraud review")
    scorer, source = connect()
    st.caption(source)
    queue, single, monitoring = st.tabs(["Review queue", "Score a payment", "Monitoring"])
    try:
        with queue:
            queue_tab(scorer)
            decisions(st.session_state.queue)
        with single:
            score_tab(scorer)
        with monitoring:
            monitoring_tab()
            live_traffic(scorer)
    except ApiUnavailable:
        st.session_state.api_down = True
        st.rerun()


main()
