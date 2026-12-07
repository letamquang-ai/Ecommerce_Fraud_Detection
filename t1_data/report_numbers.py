"""Write the numbers and generated tables used by the Task 1 LaTeX report.

Reads the result files in reports/t1/ (written by validate, summary_stats and
ruler_on_ieee), the planted-problem balance kept back in data/private/, the
build manifest and the generator settings, and writes
reports/t1/generated/{numbers,signals,params,lift_chart,auc_chart}_{en,vi}.tex.
Every number in the report comes from here, formatted for each language.

    python -m t1_data.report_numbers
"""
from __future__ import annotations

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from t1_data import config as C

REPORT_DIR = Path("reports/t1")
OUT_DIR = REPORT_DIR / "generated"
LANGS = ("en", "vi")

SIGNAL_NAMES = {
    "new_payee": ("First-time payee", "Người nhận lần đầu"),
    "new_device": ("New device", "Thiết bị mới"),
    "young_account": ("Account under 30 days", "Tài khoản dưới 30 ngày"),
    "failed_ge1": ("Failed attempt in 24 h", "Có lần lỗi trong 24 giờ"),
    "shared_device": ("Shared device", "Thiết bị dùng chung"),
    "ip_foreign": ("Foreign IP", "IP nước ngoài"),
    "web": ("Web session", "Phiên web"),
    "ip_dist_gt500": ("IP over 500 km away", "IP cách trên 500 km"),
    "prov_mismatch": ("Province mismatch", "Chênh tỉnh"),
    "android_app": ("Android (app)", "Android (ứng dụng)"),
    "night": ("Night", "Ban đêm"),
}
# Generator signal names map to the measured (recomputed) signal names.
PARAM_ROWS = [
    ("young_account", "young_account"), ("new_device", "new_device"), ("web", "web"),
    ("android", "android_app"), ("prov_mismatch", "prov_mismatch"), ("failed", "failed_ge1"),
    ("ip_foreign", "ip_foreign"), ("shared_device", "shared_device"), ("new_payee", "new_payee"),
]
# Source codes behind cells of the parameter table (Appendix B); other cells are inferences.
PARAM_SOURCES = {
    ("young_account", "F4"): "MULE",
    ("new_device", "F1"): "OUTSEER", ("new_device", "F2"): "GOOGLE",
    ("new_device", "F4"): "BIOC", ("new_device", "F5"): "BIOC",
    ("android", "F1"): "SC", ("android", "L0"): "SC",
    ("prov_mismatch", "F1"): "IEEE", ("prov_mismatch", "L0"): "GSO",
    ("failed", "F4"): "BIOC", ("failed", "F5"): "BIOC",
    ("failed", "L2"): "GOOGLE", ("failed", "L6"): "GOOGLE",
    ("ip_foreign", "F2"): "BAF", ("ip_foreign", "F4"): "BAF",
    ("ip_foreign", "F5"): "BAF", ("ip_foreign", "L0"): "BAF",
    ("shared_device", "F4"): "BAF", ("shared_device", "F5"): "BAF", ("shared_device", "L0"): "BAF",
    ("new_payee", "F1"): "PSR", ("new_payee", "L4"): "GSO",
}
CALIBRATED = ("new_payee", "F4")


def fmt(x: float, nd: int, lang: str) -> str:
    q = Decimal(str(x)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    s = f"{q:,.{nd}f}"
    if lang == "vi":
        s = s.replace(",", "\x00").replace(".", ",").replace("\x00", ".")
    return s


def load(name: str) -> dict:
    return json.loads((REPORT_DIR / name).read_text(encoding="utf-8"))


def build_numbers() -> dict:
    """Return {key: (value, kind, decimals)}; kind is int, num, pct or x (times)."""
    v = load("validation_results.json")
    s = load("summary_stats.json")
    sens = load("validation_sensitivity_new_payee_30.json")
    ieee = load("ruler_on_ieee_cis.json")
    man = json.loads(Path("data/raw/manifest.json").read_text(encoding="utf-8"))
    RAW_COLUMNS = C.RAW_COLUMNS

    n: dict = {}

    def put(key, value, kind="num", nd=2):
        n[key] = (value, kind, nd)

    art = s["paysim_artefacts"]
    cust = s["customers"]
    put("rowsSource", s["rows_source"], "int")
    put("rowsRaw", s["rows_raw"], "int")
    put("rowsDup", s["rows_raw"] - s["rows_source"], "int")
    put("rowsSample", man["rows_sample"], "int")
    put("nCols", len(RAW_COLUMNS), "int")
    put("nColsPaysim", 11, "int")
    put("nColsGenerated", len(RAW_COLUMNS) - 11, "int")
    put("steps", s["steps"][1], "int")
    put("fraudRows", s["fraud_rows_source"], "int")
    put("fraudRate", s["fraud_rows_source"] / s["rows_source"], "pct", 3)
    put("fraudTransfer", s["fraud_by_type"]["TRANSFER"], "int")
    put("fraudCashout", s["fraud_by_type"]["CASH_OUT"], "int")
    put("drainFraud", art["drain_fraud"], "int")
    put("nightRows", art["night_rows"], "int")
    put("nightFraud", art["night_fraud"], "int")
    put("nightRate", art["night_fraud_rate"], "pct", 1)
    put("nightLift", art["night_lift"], "num", 0)
    put("afterFourHundred", art["fraud_share_after_step_400"], "pct", 1)
    put("capCashout", art["cap_10m_fraud_by_type"]["CASH_OUT"], "int")
    put("customers", cust["customers"], "int")
    put("newCustomers", cust["new_accounts_in_window"], "int")
    put("openedInWindow", cust["accounts_opened_in_window"], "int")
    put("rowsPerCustMedian", cust["rows_per_customer"]["50%"], "int")
    put("rowsPerCustNinety", cust["rows_per_customer"]["90%"], "int")
    put("rowsPerCustMax", cust["rows_per_customer"]["max"], "int")
    put("devices", cust["devices"], "int")
    put("devicesShared", cust["devices_shared_by_2plus_customers"], "int")
    st = s["cash_out_amount_plus_context_settings"]
    put("lgbDefaultAucC", st["lightgbm_defaults"]["auc"], "num", 2)
    put("lgbConservAucC", st["lightgbm_reference"]["auc"], "num", 2)
    ev = s["event_hour"]
    put("evNightLift", ev["night_lift"], "num", 1)
    put("evNightShareLegit", ev["night_share_legit"], "pct", 1)
    put("evNightShareFraud", ev["night_share_fraud"], "pct", 1)
    dh = s["device_prior_fraud"]
    for t, k in (("TRANSFER", "T"), ("CASH_OUT", "C")):
        put(f"devHistPrec{k}", dh[f"{t}|any"]["precision"], "pct", 1)
        put(f"devHistRecall{k}", dh[f"{t}|any"]["recall"], "pct", 1)
        put(f"devHistLift{k}", dh[f"{t}|any"]["lift"], "num", 1)

    nf = s["new_payee_forced"]
    put("forcedNewPayeeT", nf["TRANSFER"]["share"], "pct", 1)
    put("forcedNewPayeeC", nf["CASH_OUT"]["share"], "pct", 1)

    sc = s["scenario_rows"]
    legit_total = sum(c for g, c in sc.items() if g.startswith("L"))
    for g, c in sc.items():
        put(f"rows{g}", c, "int")
        if g.startswith("L"):
            put(f"share{g}", c / legit_total, "pct", 1)

    # Generator settings quoted in the text.
    put("mixFOne", C.FRAUD_TRANSFER_MIX["F1"], "pct", 0)
    put("mixFTwo", C.FRAUD_TRANSFER_MIX["F2"], "pct", 0)
    put("mixFThree", C.FRAUD_TRANSFER_MIX["F3"], "pct", 0)
    put("androidShare", C.ANDROID_SHARE, "pct", 0)
    put("ipSameProvince", C.IP_SAME_PROVINCE_SHARE, "pct", 0)
    put("ipVpnShare", C.IP_VPN_SHARE, "pct", 0)
    put("activityCap", C.ACTIVITY_WEIGHT_CAP, "num", 0)
    put("ageMedian", C.ESTABLISHED_AGE_MEDIAN_DAYS, "int")
    put("failedPoisson", C.FAILED_EXTRA_POISSON_MEAN, "num", 1)
    put("sensNewPayee", C.NEW_PAYEE_SENSITIVITY, "pct", 0)
    gi = {g: i for i, g in enumerate(C.GROUPS)}
    put("newPayeeLZero", C.SIGNAL_P["new_payee"][gi["L0"]], "pct", 0)
    put("newPayeeFFour", C.SIGNAL_P["new_payee"][gi["F4"]], "num", 2)
    put("provLZero", C.SIGNAL_P["prov_mismatch"][gi["L0"]], "pct", 0)
    fraud_prov = [C.SIGNAL_P["prov_mismatch"][gi[g]] for g in ("F1", "F2", "F3", "F4", "F5")]
    put("provFraudLow", min(fraud_prov), "pct", 0)
    put("provFraudHigh", max(fraud_prov), "pct", 0)

    # Limits.
    lim = v["limits"]
    put("limLift", lim["lift"], "num", 0)
    put("limPrecision", lim["precision"], "pct", 0)
    put("limAuc", lim["auc_single"], "num", 2)
    put("limAucprRatio", lim["floor_aucpr_ratio"], "num", 1)
    put("limAucFloor", 0.5 + lim["floor_auc_gain"], "num", 2)
    put("limBandAucLow", lim["band_auc"][0], "num", 2)
    put("limBandAucHigh", lim["band_auc"][1], "num", 2)
    put("limBandTprLow", lim["band_tpr5"][0], "pct", 0)
    put("limBandTprHigh", lim["band_tpr5"][1], "pct", 0)
    put("limGap", lim["gap_to_ceiling"], "num", 2)

    # Ceiling: single fields.
    types = {"TRANSFER": "T", "CASH_OUT": "C"}
    max_lift = max_prec = max_auc = 0.0
    max_first = 0.0
    for t, k in types.items():
        c = v["ceiling"][t]
        put(f"base{k}", c["base_rate"], "pct", 2)
        for sig, m in c["signals"].items():
            max_lift = max(max_lift, m["lift"])
            max_prec = max(max_prec, m["precision"])
            max_auc = max(max_auc, m["auc"])
        max_first = max(max_first, max(c["first_fraud_per_customer_lift"].values()))
        for size in ("2", "3"):
            b = c["combinations"][f"best_{size}"]
            put(f"best{size}Lift{k}", b["lift"], "num", 1)
            put(f"best{size}Prec{k}", b["precision"], "pct", 1)
            put(f"best{size}Recall{k}", b["recall"], "pct", 1)
            names = [SIGNAL_NAMES[x] for x in b["signals"]]
            put(f"best{size}Name{k}", tuple(" + ".join(nm[i] for nm in names) for i in range(2)), "text")
    put("maxLift", max_lift, "num", 1)
    put("maxPrecision", max_prec, "pct", 1)
    put("maxSignalAuc", max_auc, "num", 2)
    put("maxFirstLift", max_first, "num", 2)
    num_auc = max(max(v["ceiling"][t]["numeric_auc"].values()) for t in types)
    cat_auc = max(max(v["ceiling"][t]["category_auc"].values()) for t in types)
    cat_lift = max(max(v["ceiling"][t]["category_max_lift"].values()) for t in types)
    put("maxNumericAuc", num_auc, "num", 3)
    put("maxCategoryAuc", cat_auc, "num", 2)
    put("maxCategoryLift", cat_lift, "num", 1)
    put("maxAuc", max(max_auc, num_auc, cat_auc), "num", 2)
    put("newPayeeLiftCash", v["ceiling"]["CASH_OUT"]["signals"]["new_payee"]["lift"], "num", 2)

    # Floor.
    rm = v["reference_models"]
    for t, k in types.items():
        lg = rm["lightgbm"]["context_only"][t]
        lr = rm["logistic_regression"]["context_only"][t]
        th = v["theoretical_ceiling"][t]
        fl = v["floor"][t]
        put(f"testBase{k}", rm["test_base_rate"][t], "pct", 2)
        put(f"lgbAuc{k}", lg["auc"], "num", 2)
        put(f"lgbTpr{k}", lg["tpr_at_5pct_fpr"], "pct", 0)
        put(f"lgbPrRatio{k}", fl["a_aucpr_over_base_rate"], "num", 1)
        put(f"lrAuc{k}", lr["auc"], "num", 2)
        put(f"ceilAuc{k}", th["auc"], "num", 3)
        put(f"ceilTpr{k}", th["tpr_at_5pct_fpr"], "pct", 1)
        put(f"gap{k}", fl["c_gap"], "num", 3)
        put(f"histAuc{k}", fl["d_history_auc"], "num", 2)
        put(f"histPr{k}", fl["d_history_auc_pr"], "num", 3)
        put(f"ceilPr{k}", th["auc_pr"], "num", 3)
        for model, tag in (("amount_only", "Amt"), ("amount_plus_context", "AmtCtx")):
            m = rm["lightgbm"][model][t]
            put(f"{tag}Auc{k}", m["auc"], "num", 2)
            put(f"{tag}Tpr{k}", m["tpr_at_5pct_fpr"], "pct", 0)
        m = rm["paysim_columns_lightgbm"][t]
        put(f"paysimAuc{k}", m["auc"], "num", 3)
        put(f"paysimTpr{k}", m["tpr_at_5pct_fpr"], "pct", 1)
        for variant, tag in (("amount_context_event_hour", "AmtCtxHour"),
                             ("paysim_no_balances", "NoBal"), ("paysim_pre_tx_balances", "PreBal")):
            m = rm["column_variants_lightgbm"][variant][t]
            put(f"{tag}Auc{k}", m["auc"], "num", 2)
            put(f"{tag}Tpr{k}", m["tpr_at_5pct_fpr"], "pct", 0)
        # Sensitivity.
        put(f"sensLiftNewPayee{k}", sens["ceiling"][t]["signals"]["new_payee"]["lift"], "num", 2)
        put(f"sensCeilAuc{k}", sens["theoretical_ceiling"][t]["auc"], "num", 3)
        put(f"sensCeilTpr{k}", sens["theoretical_ceiling"][t]["tpr_at_5pct_fpr"], "pct", 1)
        put(f"sensCeilTprFine{k}", sens["theoretical_ceiling"][t]["tpr_at_5pct_fpr"], "pct", 2)
        put(f"sensLgbAuc{k}", sens["reference_models"]["lightgbm"]["context_only"][t]["auc"], "num", 2)
        put(f"liftNewPayee{k}", v["ceiling"][t]["signals"]["new_payee"]["lift"], "num", 2)
    put("lrAucMin", min(n["lrAucT"][0], n["lrAucC"][0]), "num", 2)
    put("lrAucMax", max(n["lrAucT"][0], n["lrAucC"][0]), "num", 2)
    lo, hi = (tuple(render(n[k][0], "num", 2, lang) for lang in LANGS) for k in ("lrAucMin", "lrAucMax"))
    put("lrAucRange", tuple(a if a == b else f"{a}--{b}" for a, b in zip(lo, hi)), "text")
    put("maxGap", max(n["gapT"][0], n["gapC"][0]), "num", 3)
    put("sensCeilingPass", all(all(x.values()) for x in sens["ceiling_pass"].values()), "bool")
    put("sensFloorBPass", all(sens["floor"][t]["b_pass"] for t in types), "bool")
    put("floorPass", all(v["floor"][t][f"{c}_pass"] for t in types for c in "abcd"), "bool")
    put("ceilingPass", all(all(x.values()) for x in v["ceiling_pass"].values()), "bool")

    # IEEE-CIS calibration.
    put("ieeeRows", ieee["rows"], "int")
    put("ieeeRate", ieee["fraud_rate"], "pct", 1)
    for part, tag in (("context_only", "Ctx"), ("amount_plus_context", "AmtCtx"),
                      ("all_columns", "All")):
        m = ieee[part]["lightgbm"]
        put(f"ieee{tag}Auc", m["auc"], "num", 3)
        put(f"ieee{tag}Tpr", m["tpr_at_5pct_fpr"], "pct", 1)
        put(f"ieee{tag}PrRatio", m["auc_pr"] / ieee[part]["test_base_rate"], "num", 1)

    # Quality issues: share hit among fraud and legitimate rows.
    q = json.loads(Path("data/private/quality_issue_balance.json").read_text(encoding="utf-8"))
    for key, tag, nd in (("duplicate_row|*", "Dup", 3), ("missing_value|ip_country", "Ip", 2),
                         ("missing_outage|failed_attempts_24h", "Outage", 2)):
        put(f"q{tag}Fraud", q[key]["rate_fraud"], "pct", nd)
        put(f"q{tag}Legit", q[key]["rate_legit"], "pct", nd if tag != "Outage" else 1)
    return n


def render(value, kind, nd, lang):
    if kind == "int":
        return fmt(value, 0, lang)
    if kind == "pct":
        return fmt(Decimal(str(value)) * 100, nd, lang) + r"\%"
    if kind == "text":  # (English, Vietnamese)
        return value[LANGS.index(lang)]
    if kind == "bool":
        if lang == "en":
            return "pass" if value else "fail"
        return "đạt" if value else "không đạt"
    return fmt(value, nd, lang)


def write_numbers(n: dict) -> None:
    for i, lang in enumerate(LANGS):
        lines = ["% Generated by t1_data.report_numbers. Do not edit by hand."]
        for key, (value, kind, nd) in sorted(n.items()):
            lines.append(rf"\defnum{{{key}}}{{{render(value, kind, nd, lang)}}}")
        (OUT_DIR / f"numbers_{lang}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_signal_table() -> None:
    v = load("validation_results.json")
    order = sorted(SIGNAL_NAMES, key=lambda s: -max(v["ceiling"][t]["signals"][s]["lift"]
                                                     for t in ("TRANSFER", "CASH_OUT")))
    for i, lang in enumerate(LANGS):
        rows = []
        for sig in order:
            t, c = (v["ceiling"][x]["signals"][sig] for x in ("TRANSFER", "CASH_OUT"))
            cells = [SIGNAL_NAMES[sig][i],
                     fmt(t["lift"], 2, lang), fmt(c["lift"], 2, lang),
                     fmt(Decimal(str(t["precision"])) * 100, 2, lang) + r"\%", fmt(Decimal(str(c["precision"])) * 100, 2, lang) + r"\%",
                     fmt(t["auc"], 3, lang), fmt(c["auc"], 3, lang)]
            rows.append(" & ".join(cells) + r" \\")
        (OUT_DIR / f"signals_{lang}.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

        # Lift chart: horizontal bars, smallest at the bottom.
        names = [SIGNAL_NAMES[s][i] for s in reversed(order)]  # pgfplots draws the first at the bottom
        coords = {x: " ".join(f"({v['ceiling'][x]['signals'][s]['lift']:.3f},{{{SIGNAL_NAMES[s][i]}}})"
                              for s in order) for x in ("TRANSFER", "CASH_OUT")}
        chart = [rf"\def\liftlabels{{{','.join('{' + nm + '}' for nm in names)}}}",
                 rf"\def\liftT{{{coords['TRANSFER']}}}",
                 rf"\def\liftC{{{coords['CASH_OUT']}}}"]
        (OUT_DIR / f"lift_chart_{lang}.tex").write_text("\n".join(chart) + "\n", encoding="utf-8")


AUC_BARS = [  # (label en, label vi, getter)
    ("Theoretical ceiling", "Trần lý thuyết", lambda v, t: v["theoretical_ceiling"][t]["auc"]),
    ("LightGBM, context only", "LightGBM, chỉ cột ngữ cảnh",
     lambda v, t: v["reference_models"]["lightgbm"]["context_only"][t]["auc"]),
    ("Logistic regression, context only", "Hồi quy logistic, chỉ cột ngữ cảnh",
     lambda v, t: v["reference_models"]["logistic_regression"]["context_only"][t]["auc"]),
]


def write_auc_chart() -> None:
    v = load("validation_results.json")
    ieee = load("ruler_on_ieee_cis.json")
    for i, lang in enumerate(LANGS):
        labels = [b[i] for b in reversed(AUC_BARS)]
        lines = [rf"\def\auclabels{{{','.join('{' + x + '}' for x in labels)}}}",
                 rf"\def\aucIeee{{{ieee['context_only']['lightgbm']['auc']}}}"]
        for t, k in (("TRANSFER", "T"), ("CASH_OUT", "C")):
            pts = " ".join(f"({b[2](v, t)},{{{b[i]}}})" for b in reversed(AUC_BARS))
            lines.append(rf"\def\auc{k}{{{pts}}}")
        (OUT_DIR / f"auc_chart_{lang}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_param_table() -> None:
    gi = {g: j for j, g in enumerate(C.GROUPS)}
    for i, lang in enumerate(LANGS):
        rows = []
        for gen, measured in PARAM_ROWS:
            cells = [SIGNAL_NAMES[measured][i]]
            by_source: dict = {}
            for g in C.GROUPS:
                p = C.SIGNAL_P[gen][gi[g]]
                txt = "1" if p == 1 else fmt(p, 2, lang)
                src = PARAM_SOURCES.get((gen, g))
                if src:
                    by_source.setdefault(src, []).append(g)
                if (gen, g) == CALIBRATED:
                    txt += r"\calib"
                cells.append(txt)
            cells.append("; ".join(f"{src}: {', '.join(gs)}" for src, gs in by_source.items()))
            rows.append(" & ".join(cells) + r" \\")
        (OUT_DIR / f"params_{lang}.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n = build_numbers()
    write_numbers(n)
    write_signal_table()
    write_param_table()
    write_auc_chart()
    print(f"wrote {len(n)} numbers and tables to {OUT_DIR}")


if __name__ == "__main__":
    main()
