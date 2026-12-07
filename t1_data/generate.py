"""Build the clean ("truth") version of the merged dataset.

The PaySim columns are kept exactly as downloaded. For every row we
1. pick a hidden scenario: one of five fraud scenarios for fraud rows, one of
   eight legitimate groups for the rest (the label is used here and nowhere else);
2. draw nine yes/no signals from that scenario's probabilities;
3. turn the signals into the fields a payment platform would log: customer,
   account age, device, channel, OS, browser, provinces, IP country and
   distance, failed attempts, payee history.

Customers are attached to rows using the signals only (account young or not,
which phone OS, whether the home device is shared), never the label directly,
so a customer's history carries no extra information about fraud beyond the
signals themselves. One detail reads the hidden scenario directly: the hour of
day (fraud follows a night-leaning profile).
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

DAY = 86_400
HOUR = 3_600


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def open_paysim(folder: str = C.PAYSIM_DIR):
    """Open the PaySim CSV found in the folder: the CSV itself or a zip holding it."""
    root = Path(folder)
    csv = root / C.PAYSIM_CSV
    if csv.exists():
        return open(csv, "rb")
    for z in sorted(root.glob("*.zip")):
        zf = zipfile.ZipFile(z)
        if C.PAYSIM_CSV in zf.namelist():
            return zf.open(C.PAYSIM_CSV)
        zf.close()
    raise SystemExit(f"PaySim not found: put the Kaggle zip (any name) or {C.PAYSIM_CSV} "
                     f"in {folder}/ (see README).")


def load_paysim(folder: str = C.PAYSIM_DIR) -> pd.DataFrame:
    dtypes = {
        "step": "int16", "type": "category", "amount": "float64",
        "nameOrig": "string", "oldbalanceOrg": "float64", "newbalanceOrig": "float64",
        "nameDest": "string", "oldbalanceDest": "float64", "newbalanceDest": "float64",
        "isFraud": "int8", "isFlaggedFraud": "int8",
    }
    with open_paysim(folder) as fh:
        df = pd.read_csv(fh, dtype=dtypes)
    return df


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _draw(rng: np.random.Generator, mapping: dict, size: int) -> np.ndarray:
    keys = np.array(list(mapping), dtype=object)
    p = np.array(list(mapping.values()), dtype=float)
    return keys[rng.choice(len(keys), size=size, p=p / p.sum())]


def _browser_for(rng: np.random.Generator, os_: np.ndarray) -> np.ndarray:
    """A web browser drawn from the share for each operating system."""
    out = np.empty(len(os_), dtype=object)
    for name, mix in C.WEB_BROWSER_BY_OS.items():
        m = os_ == name
        out[m] = _draw(rng, mix, int(m.sum()))
    return out


def _haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def _device_ids(rng: np.random.Generator, n: int) -> np.ndarray:
    """n distinct 16-hex-digit device fingerprints."""
    vals = np.unique(rng.integers(1, 2**63 - 1, size=int(n * 1.01) + 16, dtype=np.int64))
    rng.shuffle(vals)
    if len(vals) < n:
        raise RuntimeError("not enough unique device ids")
    return np.array([f"{v:016x}" for v in vals[:n]], dtype=object)


def _chunks(rng: np.random.Generator, n: int, sizes, weights) -> np.ndarray:
    """Label 0..k-1 for n items split into consecutive chunks of random size."""
    draws = rng.choice(sizes, size=n, p=np.array(weights) / np.sum(weights))
    return np.searchsorted(np.cumsum(draws), np.arange(n), side="right")


def _geometric_chunks(rng: np.random.Generator, n: int, mean: float) -> np.ndarray:
    sizes = rng.geometric(1.0 / mean, size=n)
    bounds = np.cumsum(sizes)
    labels = np.searchsorted(bounds, np.arange(n), side="right")
    return labels


# ---------------------------------------------------------------------------
# Step 1-2: hidden scenario and signals
# ---------------------------------------------------------------------------
def assign_groups(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    n = len(df)
    typ = df["type"].astype(str).to_numpy()
    fraud = df["isFraud"].to_numpy() == 1
    if not set(np.unique(typ[fraud])) <= {"TRANSFER", "CASH_OUT"}:
        raise ValueError("fraud outside TRANSFER/CASH_OUT: scenario mix does not apply")

    gidx = {g: i for i, g in enumerate(C.GROUPS)}
    group = np.empty(n, dtype=np.int8)
    for mask, mix in (
        (fraud & (typ == "TRANSFER"), C.FRAUD_TRANSFER_MIX),
        (fraud & (typ == "CASH_OUT"), C.FRAUD_CASHOUT_MIX),
        (~fraud, C.LEGIT_MIX),
    ):
        names = _draw(rng, mix, int(mask.sum()))
        group[mask] = np.array([gidx[g] for g in names], dtype=np.int8)
    return group


def signal_table(new_payee_l0: float | None = None) -> dict[str, np.ndarray]:
    """P(signal | group) as arrays over C.GROUPS; optionally the sensitivity
    variant where ordinary legitimate groups use another first-time-payee rate."""
    table = {s: np.array(C.SIGNAL_P[s], dtype=float) for s in C.SIGNALS}
    if new_payee_l0 is not None:
        p = table["new_payee"]
        base = p[C.GROUPS.index("L0")]
        for g in ("L0", "L2", "L5", "L7"):
            if p[C.GROUPS.index(g)] == base:
                p[C.GROUPS.index(g)] = new_payee_l0
    return table


def draw_signals(group: np.ndarray, rng: np.random.Generator,
                 new_payee_l0: float | None = None) -> dict[str, np.ndarray]:
    table = signal_table(new_payee_l0)
    return {s: rng.random(len(group)) < table[s][group] for s in C.SIGNALS}


# ---------------------------------------------------------------------------
# Step 3: customers and devices
# ---------------------------------------------------------------------------
def _device_route(sig: dict[str, np.ndarray]) -> np.ndarray:
    """How the session's device is chosen.
    1 home phone (not shared)   2 home phone shared with family
    3 customer's own computer   4 shared web device
    5 shared phone not linked to this account (attacker phone, borrowed phone)
    6 brand-new device used only here
    """
    web, new, shared = sig["web"], sig["new_device"], sig["shared_device"]
    route = np.full(len(web), 6, dtype=np.int8)
    route[~web & ~new & ~shared] = 1
    route[~web & ~new & shared] = 2
    route[web & ~new & ~shared] = 3
    route[web & shared] = 4
    route[~web & new & shared] = 5
    return route


def build_customers(ts: np.ndarray, sig: dict[str, np.ndarray], route: np.ndarray,
                    rng: np.random.Generator) -> tuple[np.ndarray, pd.DataFrame]:
    """Attach every row to a customer; return row->customer index and customer table."""
    n = len(ts)
    young = sig["young_account"]
    # stratum needed by rows that use the customer's home phone
    # 0 any, 1 Android not shared, 2 iOS not shared, 3 Android shared, 4 iOS shared
    stratum = np.zeros(n, dtype=np.int8)
    a = sig["android"]
    stratum[(route == 1) & a] = 1
    stratum[(route == 1) & ~a] = 2
    stratum[(route == 2) & a] = 3
    stratum[(route == 2) & ~a] = 4

    cust_of_row = np.empty(n, dtype=np.int64)
    cust_tables = []
    next_id = 0

    # --- established customers (account at least 30 days old) ---------------
    est = ~young
    n_est_rows = int(est.sum())
    n_est_cust = int(round(n_est_rows / C.MEAN_ROWS_PER_ESTABLISHED_CUSTOMER))
    demand = np.array([(est & (stratum == s)).sum() for s in (1, 2, 3, 4)], dtype=float)
    per_stratum = np.maximum(1, np.round(n_est_cust * demand / demand.sum())).astype(int)
    strat_of_cust = np.repeat(np.arange(1, 5), per_stratum)
    n_est_cust = len(strat_of_cust)
    weight = np.minimum(rng.lognormal(0.0, C.ACTIVITY_LOGNORMAL_SIGMA, size=n_est_cust),
                        C.ACTIVITY_WEIGHT_CAP)
    for s in (1, 2, 3, 4):
        pool = np.flatnonzero(strat_of_cust == s)
        rows = np.flatnonzero(est & (stratum == s))
        w = weight[pool] / weight[pool].sum()
        cust_of_row[rows] = pool[rng.choice(len(pool), size=len(rows), p=w)]
    rows = np.flatnonzero(est & (stratum == 0))
    cust_of_row[rows] = rng.choice(n_est_cust, size=len(rows), p=weight / weight.sum())

    age_days = C.ESTABLISHED_AGE_MEDIAN_DAYS * np.exp(
        rng.normal(0.0, C.ESTABLISHED_AGE_LOG_SIGMA, size=n_est_cust))
    age_days = np.minimum(30 + age_days, C.ESTABLISHED_AGE_MAX_DAYS)
    created = -(age_days * DAY).astype(np.int64)  # seconds relative to window start
    cust_tables.append(pd.DataFrame({
        "stratum": strat_of_cust.astype(np.int8),
        "created": created,
        "new_account": False,
    }))
    next_id = n_est_cust

    # --- new customers (account under 30 days) --------------------------------
    # rows of one new customer fall in the same calendar week, so every row is
    # less than 30 days after the account was opened. As for established
    # customers, customers are formed from the home-phone rows (strata 1-4) and
    # the web / other-device rows of the same week are then spread over them.
    young_all = np.flatnonzero(young)
    home_share = float((stratum[young_all] > 0).mean())
    mean_home_rows = max(1.01, C.MEAN_ROWS_PER_NEW_CUSTOMER * home_share)
    yrows = young_all[stratum[young_all] > 0]
    week = ts[yrows] // (7 * DAY)
    key = week * 8 + stratum[yrows]
    order = np.lexsort((rng.random(len(yrows)), key))
    yrows, key = yrows[order], key[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    ends = np.r_[starts[1:], len(key)]
    new_cust_of_row = np.empty(len(yrows), dtype=np.int64)
    new_strata, new_week = [], []
    for s0, s1 in zip(starts, ends):
        labels = _geometric_chunks(rng, s1 - s0, mean_home_rows)
        uniq, inv = np.unique(labels, return_inverse=True)
        new_cust_of_row[s0:s1] = next_id + inv
        new_strata.append(np.full(len(uniq), key[s0] % 8, dtype=np.int8))
        new_week.append(np.full(len(uniq), key[s0] // 8, dtype=np.int64))
        next_id += len(uniq)
    cust_of_row[yrows] = new_cust_of_row
    new_strata = np.concatenate(new_strata) if new_strata else np.zeros(0, dtype=np.int8)
    new_week = np.concatenate(new_week) if new_week else np.zeros(0, dtype=np.int64)
    n_new = len(new_strata)
    # web / other-device rows of new accounts: a new customer of the same week
    zrows = young_all[stratum[young_all] == 0]
    zweek = ts[zrows] // (7 * DAY)
    for wk in np.unique(zweek):
        pool = np.flatnonzero(new_week == wk)
        rows = zrows[zweek == wk]
        if len(pool) == 0:  # no home-phone row that week: the rows form their own customers
            labels = _geometric_chunks(rng, len(rows), C.MEAN_ROWS_PER_NEW_CUSTOMER)
            uniq, inv = np.unique(labels, return_inverse=True)
            cust_of_row[rows] = next_id + inv
            new_strata = np.r_[new_strata, np.zeros(len(uniq), dtype=np.int8)]
            new_week = np.r_[new_week, np.full(len(uniq), wk)]
            next_id += len(uniq)
            continue
        cust_of_row[rows] = n_est_cust + pool[rng.integers(0, len(pool), size=len(rows))]
    n_new = len(new_strata)

    first_ts = np.full(n_new, np.iinfo(np.int64).max)
    np.minimum.at(first_ts, cust_of_row[young_all] - n_est_cust, ts[young_all])
    gap = np.minimum(rng.exponential(C.NEW_ACCOUNT_GAP_MEAN_DAYS, size=n_new), 22.0)
    cust_tables.append(pd.DataFrame({
        "stratum": new_strata,
        "created": first_ts - (gap * DAY).astype(np.int64),
        "new_account": True,
    }))

    cust = pd.concat(cust_tables, ignore_index=True)
    return cust_of_row, cust


def customer_traits(cust: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    m = len(cust)
    s = cust["stratum"].to_numpy()
    android = np.where(s == 0, rng.random(m) < C.ANDROID_SHARE, np.isin(s, (1, 3)))
    shared_home = np.isin(s, (3, 4))
    cust["home_os"] = np.where(android, "Android", "iOS")
    cust["shared_home"] = shared_home

    foreign = rng.random(m) < C.BILLING_FOREIGN_SHARE
    cust["billing_country"] = np.where(foreign, _draw(rng, C.BILLING_FOREIGN_COUNTRY, m), "VN")
    names = list(C.PROVINCES)
    w = np.array([C.PROVINCES[p][0] * C.URBAN_WEIGHT.get(p, 1.0) for p in names])
    prov = np.array(names, dtype=object)[rng.choice(len(names), size=m, p=w / w.sum())]
    cust["billing_province"] = np.where(foreign, None, prov)

    # when the home phone and the computer were first linked to the account
    created = cust["created"].to_numpy()
    # opened before the window: linked between opening and one day before the
    # window, so a known device is at least a day old unless the account is not
    span = np.maximum(-created - DAY, 0)
    cust["home_link"] = created + (rng.random(m) * span).astype(np.int64)
    cust["pc_link"] = created + (rng.random(m) * span).astype(np.int64)
    cust["pc_os"] = _draw(rng, C.WEB_OS, m)
    cust["pc_browser"] = _browser_for(rng, cust["pc_os"].to_numpy())

    ids = _device_ids(rng, 2 * m)
    cust["home_device"] = ids[:m]
    cust["pc_device"] = ids[m:]
    # families: customers whose home phone is shared get one device per family,
    # grouped within the same OS and the same pool (new or established)
    for new_flag in (False, True):
        for os_name in ("Android", "iOS"):
            idx = np.flatnonzero(shared_home & (cust["home_os"].to_numpy() == os_name)
                                 & (cust["new_account"].to_numpy() == new_flag))
            if len(idx) == 0:
                continue
            idx = rng.permutation(idx)
            fam = _chunks(rng, len(idx), C.SHARED_GROUP_SIZES, C.SHARED_GROUP_WEIGHTS)
            first_of_fam = idx[np.unique(fam, return_index=True)[1]]
            cust.loc[idx, "home_device"] = cust.loc[first_of_fam, "home_device"].to_numpy()[fam]
    return cust


# ---------------------------------------------------------------------------
# Step 3: row fields
# ---------------------------------------------------------------------------
def build_truth(df: pd.DataFrame, seed: int = C.SEED,
                new_payee_l0: float | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(df)
    out = df.copy()
    typ = out["type"].astype(str).to_numpy()

    group = assign_groups(out, rng)

    # time: PaySim's day; the hour of day is redrawn (see config: PaySim's own
    # hour is a simulator artefact), fraud scenarios from the fraud hour profile
    day = (out["step"].to_numpy().astype(np.int64) - 1) // 24
    p_legit = np.array(C.EVENT_HOUR_LEGIT) / np.sum(C.EVENT_HOUR_LEGIT)
    p_fraud = p_legit * np.array(C.EVENT_HOUR_FRAUD_RATIO)
    p_fraud /= p_fraud.sum()
    fraud_scn = group <= C.GROUPS.index("F5")
    hour = np.where(fraud_scn, rng.choice(24, size=n, p=p_fraud), rng.choice(24, size=n, p=p_legit))
    ts = day * DAY + hour * HOUR + rng.integers(0, HOUR, size=n)
    sig = draw_signals(group, rng, new_payee_l0)
    route = _device_route(sig)
    cust_of_row, cust = build_customers(ts, sig, route, rng)
    cust = customer_traits(cust, rng)

    # identifiers
    out.insert(0, "transaction_id",
               pd.Series(rng.permutation(n).astype(np.int64) * 100
                         + rng.integers(0, 100, size=n)).map("TX{:010d}".format).to_numpy())
    event = pd.Timestamp(C.WINDOW_START) + pd.to_timedelta(ts, unit="s")
    out.insert(1, "event_time", event.strftime("%Y-%m-%d %H:%M:%S"))
    cust_code = rng.permutation(len(cust)) + 1_000_000
    out["customer_id"] = pd.Series(cust_code[cust_of_row]).map("CUS{:07d}".format).to_numpy()

    c = cust.iloc[cust_of_row].reset_index(drop=True)
    out["account_age_days"] = ((ts - c["created"].to_numpy()) // DAY).astype(np.int32)

    # provinces
    out["billing_country"] = c["billing_country"].to_numpy()
    out["billing_province"] = c["billing_province"].to_numpy()
    has_dest = np.isin(typ, ["TRANSFER", "CASH_OUT", "PAYMENT"])
    names = list(C.PROVINCES)
    w = np.array([C.PROVINCES[p][0] * C.URBAN_WEIGHT.get(p, 1.0) for p in names])
    w = w / w.sum()
    bill_idx = pd.Series(out["billing_province"]).map({p: i for i, p in enumerate(names)})
    bill_idx = bill_idx.fillna(-1).astype(int).to_numpy()
    # another province: draw by weight, redraw while equal to the billing one
    other = rng.choice(len(names), size=n, p=w)
    clash = other == bill_idx
    while clash.any():
        other[clash] = rng.choice(len(names), size=int(clash.sum()), p=w)
        clash = other == bill_idx
    any_prov = rng.choice(len(names), size=n, p=w)
    dest_idx = np.where(bill_idx < 0, any_prov, np.where(sig["prov_mismatch"], other, bill_idx))
    out["dest_province"] = np.where(has_dest, np.array(names, dtype=object)[dest_idx], None)

    # payee history (platform keeps 90 days of history, also before the window)
    prior = rng.geometric(C.PAYEE_PRIOR_GEOMETRIC_P, size=n).astype(float)
    prior[sig["new_payee"]] = 0.0
    prior[~has_dest] = np.nan
    # an account opened inside the window has no history before it, so it cannot
    # have paid a payee more often than it has paid anyone so far
    o = np.lexsort((ts, cust_of_row))
    cs = cust_of_row[o]
    pos = np.arange(n)
    grp_start = np.maximum.accumulate(np.where(np.r_[True, cs[1:] != cs[:-1]], pos, 0))
    hd = has_dest[o].astype(np.int64)
    cum = np.cumsum(hd)
    earlier = np.empty(n, dtype=np.int64)
    earlier[o] = cum - hd - (cum[grp_start] - hd[grp_start])
    inside = c["created"].to_numpy() >= 0
    prior = np.where(inside, np.minimum(prior, earlier), prior)
    out["dest_prior_tx_90d"] = prior

    # channel, device, OS, browser
    web = sig["web"]
    out["channel"] = np.where(web, "web", "app")
    device = np.empty(n, dtype=object)
    os_ = np.empty(n, dtype=object)
    browser = np.full(n, None, dtype=object)
    known_days = np.zeros(n, dtype=np.int32)

    r = route
    m = (r == 1) | (r == 2)
    device[m] = c["home_device"].to_numpy()[m]
    os_[m] = c["home_os"].to_numpy()[m]
    known_days[m] = (ts[m] - c["home_link"].to_numpy()[m]) // DAY
    m = r == 3
    device[m] = c["pc_device"].to_numpy()[m]
    os_[m] = c["pc_os"].to_numpy()[m]
    browser[m] = c["pc_browser"].to_numpy()[m]
    known_days[m] = (ts[m] - c["pc_link"].to_numpy()[m]) // DAY

    # shared devices not tied to the account (borrowed phones, shop or office
    # computers, phones passed between people): rows are grouped into devices of
    # 2-4 rows without looking at the scenario, so which rows share a device
    # carries nothing beyond each row's own signals.
    selections = [((r == 4), None)]
    for andr in (False, True):
        selections.append(((r == 5) & (sig["android"] == andr), andr))
    for sel, andr in selections:
        idx = rng.permutation(np.flatnonzero(sel))
        if len(idx) == 0:
            continue
        grp = _chunks(rng, len(idx), C.SHARED_GROUP_SIZES, C.SHARED_GROUP_WEIGHTS)
        k = int(grp.max()) + 1
        device[idx] = _device_ids(rng, k)[grp]
        if andr is None:  # web device
            dev_os = _draw(rng, C.WEB_OS, k)
            os_[idx] = dev_os[grp]
            browser[idx] = _browser_for(rng, dev_os)[grp]
        else:
            os_[idx] = "Android" if andr else "iOS"
        # each account knows the device for its own length of time, never longer
        # than the account exists
        kd = rng.integers(30, 700, size=len(idx))
        kd = np.minimum(kd, out["account_age_days"].to_numpy()[idx])
        known_days[idx] = np.where(sig["new_device"][idx], 0, kd)

    m = r == 6
    k = int(m.sum())
    device[m] = _device_ids(rng, k)
    os_[m] = np.where(web[m], _draw(rng, C.WEB_OS, k),
                      np.where(sig["android"][m], "Android", "iOS"))
    browser[m & web] = _browser_for(rng, os_[m & web])
    known_days[m] = 0

    out["os"] = os_
    out["browser"] = browser
    out["device_id"] = device
    out["device_known_days"] = known_days

    # IP country and distance to the billing address
    bc = out["billing_country"].to_numpy()
    ipc = np.where(bc == "VN", "VN", bc).astype(object)
    # which list a foreign IP comes from does not depend on the scenario
    use_vpn = rng.random(n) < C.IP_VPN_SHARE
    foreign_draw = np.where(use_vpn, _draw(rng, C.IP_COUNTRY_VPN, n),
                            _draw(rng, C.IP_COUNTRY_REGIONAL, n))
    ipf = sig["ip_foreign"]
    ipc[ipf & (bc == "VN")] = foreign_draw[ipf & (bc == "VN")]
    # customers billed abroad: a foreign IP is a VPN exit, or Vietnam when they
    # are back home; a VPN exit in their own billing country counts as home
    vpn_abroad = ipf & (bc != "VN") & use_vpn & (foreign_draw != bc)
    ipc[ipf & (bc != "VN")] = "VN"
    ipc[vpn_abroad] = foreign_draw[vpn_abroad]
    out["ip_country"] = ipc

    plat = {p: v[1] for p, v in C.PROVINCES.items()}
    plon = {p: v[2] for p, v in C.PROVINCES.items()}
    bp = pd.Series(out["billing_province"])
    b_lat = np.where(bc == "VN", bp.map(plat).to_numpy(dtype=float),
                     pd.Series(bc).map(lambda x: C.COUNTRY_POINT[x][0]).to_numpy(dtype=float))
    b_lon = np.where(bc == "VN", bp.map(plon).to_numpy(dtype=float),
                     pd.Series(bc).map(lambda x: C.COUNTRY_POINT[x][1]).to_numpy(dtype=float))
    gw = _draw(rng, C.IP_GATEWAYS, n)
    gw_lat = pd.Series(gw).map(plat).to_numpy(dtype=float)
    gw_lon = pd.Series(gw).map(plon).to_numpy(dtype=float)
    same_prov = (ipc == "VN") & (bc == "VN") & (rng.random(n) < C.IP_SAME_PROVINCE_SHARE)
    ip_lat = pd.Series(ipc).map(lambda x: C.COUNTRY_POINT[x][0]).to_numpy(dtype=float)
    ip_lon = pd.Series(ipc).map(lambda x: C.COUNTRY_POINT[x][1]).to_numpy(dtype=float)
    vn_ip = ipc == "VN"
    ip_lat = np.where(vn_ip, gw_lat, ip_lat)
    ip_lon = np.where(vn_ip, gw_lon, ip_lon)
    ip_lat = np.where(same_prov, b_lat, ip_lat)
    ip_lon = np.where(same_prov, b_lon, ip_lon)
    dist = _haversine_km(b_lat, b_lon, ip_lat, ip_lon)
    dist = dist + np.where(same_prov, rng.uniform(0, 40, n), rng.uniform(0, 25, n))
    out["ip_distance_km"] = np.round(dist, 1)

    # failed attempts in the previous 24 h
    fails = np.zeros(n, dtype=np.int16)
    f = sig["failed"]
    fails[f] = 1 + rng.poisson(C.FAILED_EXTRA_POISSON_MEAN, size=int(f.sum()))
    out["failed_attempts_24h"] = fails

    # put the label columns last, as in PaySim
    for col in ("isFraud", "isFlaggedFraud"):
        out[col] = out.pop(col)

    # hidden truth, never shipped in the raw file
    out["_group"] = np.array(C.GROUPS, dtype=object)[group]
    for s in C.SIGNALS:
        out[f"_sig_{s}"] = sig[s]
    out["_ts"] = ts
    out["_account_created"] = c["created"].to_numpy()  # seconds from window start
    return out
