"""Parameters for the synthetic context layer.

Every number used by the generator lives here, so the data dictionary and the
technical report can point to one place. Sources for each probability are
listed in the technical report (section "Parameter tables").
"""

from datetime import datetime

SEED = 20261204

# PaySim step 1 is read as the hour starting 2026-09-01 00:00 local time (UTC+7).
WINDOW_START = datetime(2026, 9, 1, 0, 0, 0)
LOCAL_UTC_OFFSET_HOURS = 7

# PaySim spreads fraud evenly over the 24 hours while legitimate volume follows
# the day, so its hour of day is a simulator artefact (night fraud rate ~64x the
# average). The event time keeps PaySim's day but redraws the hour: legitimate
# rows follow the hourly volume of IEEE-CIS card-not-present payments, fraud rows
# the same volume times IEEE-CIS's fraud rate by hour relative to its average.
# IEEE-CIS time has no time zone; its quietest hour is placed at 04:00.
EVENT_HOUR_LEGIT = [0.0158, 0.0097, 0.0058, 0.0041, 0.0040, 0.0060, 0.0115, 0.0212,
                    0.0348, 0.0485, 0.0579, 0.0659, 0.0692, 0.0705, 0.0713, 0.0708,
                    0.0706, 0.0698, 0.0675, 0.0642, 0.0557, 0.0452, 0.0351, 0.0247]
EVENT_HOUR_FRAUD_RATIO = [2.01, 2.22, 3.03, 2.66, 2.57, 1.52, 1.11, 0.87, 0.65, 0.69,
                          0.73, 0.84, 0.90, 1.01, 0.99, 0.98, 0.97, 0.93, 1.06, 0.90,
                          0.89, 1.07, 1.09, 1.48]

# PaySim from Kaggle, put in data/external/ either by the kaggle command or by a
# manual download: the zip under any name, or the CSV itself.
PAYSIM_DIR = "data/external"
PAYSIM_CSV = "PS_20174392719_1491204439457_log.csv"

# ---------------------------------------------------------------------------
# Scenario mix. Fraud TRANSFER rows are split into F1/F2/F3, fraud CASH_OUT rows
# into F4/F5. Every legitimate row (all five transaction types) gets one of the
# legitimate groups with the same weights, so no group is a proxy for the type.
# ---------------------------------------------------------------------------
FRAUD_TRANSFER_MIX = {"F1": 0.60, "F2": 0.25, "F3": 0.15}
FRAUD_CASHOUT_MIX = {"F4": 2 / 3, "F5": 1 / 3}
LEGIT_MIX = {
    "L0": 0.623,  # ordinary customer
    "L1": 0.060,  # new customer (account under 30 days)
    "L2": 0.030,  # changed phone / reinstalled app
    "L3": 0.007,  # travelling abroad
    "L4": 0.120,  # sends money home / to family in another province
    "L5": 0.080,  # uses a VPN
    "L6": 0.040,  # odd but legitimate session (borrowed device, forgot password, new SIM)
    "L7": 0.040,  # family device shared with relatives
}

GROUPS = ["F1", "F2", "F3", "F4", "F5", "L0", "L1", "L2", "L3", "L4", "L5", "L6", "L7"]

# P(signal is present | group). Columns follow GROUPS.
# Signal definitions:
#   young_account  account opened less than 30 days before the transaction
#   new_device     device first linked to this account today
#   web            session through the web site instead of the mobile app
#   android        Android, for mobile-app sessions
#   prov_mismatch  counterparty province differs from billing province
#   failed         at least one failed login / OTP / payment in the previous 24 h
#   ip_foreign     IP country differs from billing country
#   shared_device  device also used by other customers
#   new_payee      first transfer to this payee (first use of this cash-out point,
#                  first order from this merchant)
SIGNAL_P = {
    #                 F1    F2    F3    F4    F5    L0    L1    L2    L3    L4    L5    L6    L7
    "young_account": [0.03, 0.03, 0.03, 0.10, 0.70, 0.03, 1.00, 0.02, 0.02, 0.03, 0.03, 0.04, 0.05],
    "new_device":    [0.05, 0.85, 0.05, 0.50, 0.45, 0.04, 0.30, 1.00, 0.25, 0.04, 0.06, 1.00, 0.05],
    "web":           [0.08, 0.30, 0.02, 0.15, 0.20, 0.08, 0.10, 0.08, 0.15, 0.08, 0.25, 0.30, 0.08],
    "android":       [0.61, 0.70, 0.90, 0.70, 0.75, 0.61, 0.65, 0.61, 0.50, 0.61, 0.55, 0.61, 0.70],
    "prov_mismatch": [0.45, 0.45, 0.45, 0.40, 0.40, 0.30, 0.35, 0.30, 0.30, 1.00, 0.30, 0.35, 0.30],
    "failed":        [0.10, 0.35, 0.15, 0.20, 0.25, 0.04, 0.15, 0.40, 0.30, 0.04, 0.08, 0.60, 0.06],
    "ip_foreign":    [0.02, 0.25, 0.03, 0.15, 0.15, 0.01, 0.08, 0.02, 0.95, 0.01, 0.60, 0.10, 0.01],
    "shared_device": [0.03, 0.20, 0.03, 0.15, 0.25, 0.02, 0.12, 0.05, 0.05, 0.02, 0.02, 0.40, 1.00],
    "new_payee":     [0.65, 0.80, 0.75, 0.50, 0.45, 0.22, 0.60, 0.22, 0.30, 0.03, 0.22, 0.25, 0.22],
}
SIGNALS = list(SIGNAL_P)

# Sensitivity run: base rate of first-time payees among ordinary legitimate rows.
NEW_PAYEE_SENSITIVITY = 0.30

# ---------------------------------------------------------------------------
# Customers
# ---------------------------------------------------------------------------
MEAN_ROWS_PER_ESTABLISHED_CUSTOMER = 9.0
ACTIVITY_LOGNORMAL_SIGMA = 0.8
ACTIVITY_WEIGHT_CAP = 20.0               # heaviest customer at most 20x the median
MEAN_ROWS_PER_NEW_CUSTOMER = 4.0
ESTABLISHED_AGE_MEDIAN_DAYS = 500     # beyond the 30-day minimum
ESTABLISHED_AGE_LOG_SIGMA = 0.9
ESTABLISHED_AGE_MAX_DAYS = 12 * 365
NEW_ACCOUNT_GAP_MEAN_DAYS = 3.0       # account opening to first transaction
ANDROID_SHARE = 0.61                  # StatCounter, Vietnam mobile OS share
BILLING_FOREIGN_SHARE = 0.01          # customers whose billing address is abroad

# ---------------------------------------------------------------------------
# Counts attached to signals. The same distribution is used for fraud and
# legitimate rows, so the count adds nothing beyond the signal itself.
# ---------------------------------------------------------------------------
FAILED_EXTRA_POISSON_MEAN = 0.7       # failed attempts = 1 + Poisson(0.7) when failed
PAYEE_PRIOR_GEOMETRIC_P = 0.25        # prior transfers = Geometric(0.25) when known payee

# Shared devices are grouped into devices used by 2-4 customers.
SHARED_GROUP_SIZES = [2, 3, 4]
SHARED_GROUP_WEIGHTS = [0.6, 0.3, 0.1]

# Web sessions
WEB_OS = {"Windows": 0.72, "macOS": 0.14, "Android": 0.09, "iOS": 0.05}
# Browser by operating system: no Safari outside Apple systems, Edge only on
# computers, Cốc Cốc (a Vietnamese browser) on Windows and Android.
WEB_BROWSER_BY_OS = {
    "Windows": {"Chrome": 0.62, "Cốc Cốc": 0.22, "Edge": 0.12, "Firefox": 0.04},
    "macOS": {"Chrome": 0.58, "Safari": 0.35, "Firefox": 0.04, "Edge": 0.03},
    "Android": {"Chrome": 0.78, "Cốc Cốc": 0.18, "Firefox": 0.04},
    "iOS": {"Safari": 0.70, "Chrome": 0.27, "Firefox": 0.03},
}

# Domestic IP geolocation: share located in the billing province; the rest
# resolve to a carrier gateway.
IP_SAME_PROVINCE_SHARE = 0.70
IP_GATEWAYS = {"Hà Nội": 0.45, "TP. Hồ Chí Minh": 0.45, "Đà Nẵng": 0.10}

# Foreign IP countries. A foreign IP comes either from being physically in the
# region (travel, work across the border; Cambodia included because many
# Vietnamese work there) or from a VPN exit. Which list a foreign IP comes from
# is drawn with one share for every row, without the scenario: tying it to the
# scenario (VPN users to the VPN list) would make "VPN country + new device" a
# fraud marker, because VPN users rarely have a new device while attackers often
# do. So the country of a foreign IP says nothing beyond "foreign" (foreign
# requests lift ~2 in BAF; no public dataset shows one country marking fraud).
# The share is the VPN users' part of legitimate foreign IPs.
IP_COUNTRY_REGIONAL = {"KR": 0.15, "JP": 0.15, "TH": 0.15, "SG": 0.10, "CN": 0.10,
                       "KH": 0.10, "US": 0.08, "TW": 0.07, "AU": 0.05, "MY": 0.05}
IP_COUNTRY_VPN = {"SG": 0.35, "US": 0.25, "JP": 0.10, "HK": 0.10, "NL": 0.10, "DE": 0.10}
_LEGIT_FOREIGN = {g: LEGIT_MIX[g] * SIGNAL_P["ip_foreign"][GROUPS.index(g)] for g in LEGIT_MIX}
IP_VPN_SHARE = _LEGIT_FOREIGN["L5"] / sum(_LEGIT_FOREIGN.values())
BILLING_FOREIGN_COUNTRY = {"US": 0.35, "AU": 0.15, "KR": 0.10, "JP": 0.10,
                           "DE": 0.10, "FR": 0.10, "TW": 0.10}

# Approximate IP-geolocation points per country (capital or the geolocation
# database's country centroid, as IP lookups commonly return).
COUNTRY_POINT = {
    "VN": (21.03, 105.85), "KR": (37.57, 126.98), "JP": (35.68, 139.69),
    "TH": (13.75, 100.50), "SG": (1.35, 103.82), "CN": (39.90, 116.40),
    "US": (37.75, -97.82), "TW": (25.03, 121.56), "AU": (-33.87, 151.21),
    "KH": (11.56, 104.92), "MY": (3.14, 101.69), "HK": (22.32, 114.17),
    "NL": (52.37, 4.90), "DE": (50.11, 8.68),
    "FR": (48.86, 2.35),
}

# ---------------------------------------------------------------------------
# Vietnam's 34 provinces after the July 2025 merger (Resolution 202/2025/QH15).
# name: (approx. population in millions, lat, lon of administrative centre,
#        former provinces merged into it)
# E-commerce users concentrate in the big cities, so the six centrally run
# cities get an urban weight of 1.5.
# ---------------------------------------------------------------------------
PROVINCES = {
    "Hà Nội":          (8.7, 21.03, 105.85, []),
    "TP. Hồ Chí Minh": (14.0, 10.78, 106.70, ["Bình Dương", "Bà Rịa - Vũng Tàu"]),
    "Hải Phòng":       (4.7, 20.86, 106.68, ["Hải Dương"]),
    "Đà Nẵng":         (3.1, 16.05, 108.20, ["Quảng Nam"]),
    "Cần Thơ":         (4.2, 10.03, 105.78, ["Sóc Trăng", "Hậu Giang"]),
    "Huế":             (1.4, 16.46, 107.59, []),
    "Thanh Hóa":       (4.3, 19.81, 105.78, []),
    "Nghệ An":         (3.8, 18.67, 105.69, []),
    "Hà Tĩnh":         (1.6, 18.34, 105.91, []),
    "Quảng Ninh":      (1.4, 20.95, 107.08, []),
    "Lạng Sơn":        (0.8, 21.85, 106.76, []),
    "Cao Bằng":        (0.55, 22.67, 106.26, []),
    "Lai Châu":        (0.5, 22.40, 103.46, []),
    "Điện Biên":       (0.65, 21.39, 103.02, []),
    "Sơn La":          (1.3, 21.33, 103.91, []),
    "Tuyên Quang":     (1.9, 21.82, 105.21, ["Hà Giang"]),
    "Lào Cai":         (1.8, 21.72, 104.90, ["Yên Bái"]),
    "Thái Nguyên":     (1.7, 21.59, 105.85, ["Bắc Kạn"]),
    "Phú Thọ":         (4.0, 21.32, 105.40, ["Vĩnh Phúc", "Hòa Bình"]),
    "Bắc Ninh":        (3.6, 21.27, 106.19, ["Bắc Giang"]),
    "Hưng Yên":        (3.6, 20.65, 106.05, ["Thái Bình"]),
    "Ninh Bình":       (4.4, 20.25, 105.97, ["Hà Nam", "Nam Định"]),
    "Quảng Trị":       (1.9, 17.47, 106.62, ["Quảng Bình"]),
    "Quảng Ngãi":      (2.2, 15.12, 108.80, ["Kon Tum"]),
    "Gia Lai":         (3.6, 13.78, 109.22, ["Bình Định"]),
    "Khánh Hòa":       (2.2, 12.24, 109.19, ["Ninh Thuận"]),
    "Lâm Đồng":        (3.9, 11.94, 108.44, ["Đắk Nông", "Bình Thuận"]),
    "Đắk Lắk":         (3.4, 12.67, 108.04, ["Phú Yên"]),
    "Đồng Nai":        (4.5, 10.95, 106.82, ["Bình Phước"]),
    "Tây Ninh":        (3.3, 10.54, 106.41, ["Long An"]),
    "Vĩnh Long":       (4.3, 10.25, 105.97, ["Bến Tre", "Trà Vinh"]),
    "Đồng Tháp":       (4.4, 10.36, 106.36, ["Tiền Giang"]),
    "Cà Mau":          (2.6, 9.18, 105.15, ["Bạc Liêu"]),
    "An Giang":        (5.0, 10.01, 105.08, ["Kiên Giang"]),
}
URBAN_WEIGHT = {"Hà Nội": 1.5, "TP. Hồ Chí Minh": 1.5, "Hải Phòng": 1.5,
                "Đà Nẵng": 1.5, "Cần Thơ": 1.5, "Huế": 1.5}

# Column order of the raw file handed to exploratory analysis.
RAW_COLUMNS = [
    "transaction_id", "event_time", "step", "type", "amount", "nameOrig",
    "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest", "newbalanceDest",
    "customer_id", "account_age_days", "billing_country", "billing_province",
    "dest_province", "dest_prior_tx_90d", "channel", "os", "browser", "device_id",
    "device_known_days", "ip_country", "ip_distance_km", "failed_attempts_24h",
    "isFraud", "isFlaggedFraud",
]
