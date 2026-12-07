# Data dictionary: merged raw dataset

**Dataset:** `transactions_raw.parquet`: 6,372,096 rows × 27 columns, one row per logged payment event.

**Sources:**
- **Base:** PaySim, a month of mobile-money transactions from a simulator calibrated on real logs (Kaggle; Lopez-Rojas, Elmir and Axelsson, 2016). It has 6,362,620 rows over 743 hourly steps. PaySim's authors state that the four balance columns must not be used for fraud detection.
- **Context layer:** 16 synthetic columns added by the generator.

**Business reading.** The data is read as one month (2026-09-01 to 2026-10-01, Vietnam time) of an e-commerce platform's built-in wallet:

| PaySim type | Reading on the platform |
|---|---|
| `PAYMENT` | Paying for an order |
| `TRANSFER` | Wallet-to-wallet transfer |
| `CASH_OUT` | Withdrawal to a bank account or agent |
| `CASH_IN` | Top-up |
| `DEBIT` | Direct debit to a bank |

**What "valid range" means.** The valid range is what a correct value looks like. The raw file is the file *before* cleaning: some values fall outside these ranges, and finding them is part of EDA and cleaning.

**Label scope.** Fraud occurs only in `TRANSFER` (4,097 rows) and `CASH_OUT` (4,116 rows), 8,213 of 6,362,620 source rows (0.129%).

## 1. PaySim columns (unchanged from the source)

| Column | Type | Unit | Valid range / values | Meaning and known caveats |
|---|---|---|---|---|
| `step` | int | hour | 1–743 | Hour since the start of the month, as in PaySim. **Not a feature:** it keeps the simulator's hour pattern (below). Its day matches the date of `event_time`; its hour does not. |
| `type` | category | – | `PAYMENT`, `TRANSFER`, `CASH_OUT`, `CASH_IN`, `DEBIT` | Transaction type. |
| `amount` | float | currency unit of the source (not stated by PaySim; not converted to VND) | ≥ 0; 16 rows are exactly 0 | Transaction amount. **Artefact:** the simulator caps fraud at exactly 10,000,000. All 142 `CASH_OUT` rows at that value are fraud, and 145 of 3,065 such `TRANSFER` rows are. The amount may be used as a feature, but not the fact that it equals exactly 10,000,000; report results with these rows left out as well. |
| `nameOrig` | string | – | `C` + digits | PaySim's sender account. Read here as the funding instrument used for this transaction; customers are identified by `customer_id`. |
| `oldbalanceOrg`, `newbalanceOrig` | float | as `amount` | ≥ 0 | Sender balance before and after. **Not a feature** (PaySim's authors' rule). **Artefact:** in 8,034 of 8,213 fraud rows the amount equals the old balance, and no legitimate `TRANSFER`/`CASH_OUT` row does this. |
| `nameDest` | string | – | `C`/`M` + digits | Receiver account (`M` = merchant). Not linked to `dest_prior_tx_90d` (see limitations). |
| `oldbalanceDest`, `newbalanceDest` | float | as `amount` | ≥ 0 | Receiver balance before and after; zero for merchants. Known to be internally inconsistent in PaySim. **Not a feature** (PaySim's authors' rule). |
| `isFraud` | int | – | 0/1 | Label. |
| `isFlaggedFraud` | int | – | 0/1 | PaySim's rule flag (16 rows). Not a usable feature. |

**Time artefacts of `step`:**
- Fraud is spread evenly over the 743 hours while legitimate volume is not. By the hour of `step`, between 00:00 and 05:59, 2,054 of 10,755 `TRANSFER`/`CASH_OUT` rows are fraud (19.1%, 64× the average), far stronger than any real dataset shows. `event_time` does not carry this: its hour is redrawn (section 2).
- 45.5% of fraud falls after step 400, where legitimate volume is low. This day-level pattern stays in both `step` and `event_time`, so the calendar day (day of month, date) is not a usable feature; the hour of `event_time` and the time between transactions are.

## 2. Synthetic columns

Every synthetic value is produced in three stages:
1. A hidden scenario is picked for the row: one of five fraud scenarios for fraud rows, one of eight legitimate groups (L0–L7) for the others.
2. Nine yes/no signals are drawn from that scenario's probabilities.
3. The signals are turned into the columns below.

The scenario, the signal probabilities and the sources behind each number are in the technical report. Customers, and devices shared between unrelated accounts, are attached to rows using the signals only, never the label directly. One detail reads the scenario directly: the hour of `event_time`.

| Column | Type | Unit | Valid range / values | Generation logic and business assumption |
|---|---|---|---|---|
| `transaction_id` | string | – | `TX` + 10 digits, unique per event | Random, unique event id. |
| `event_time` | string `YYYY-MM-DD HH:MM:SS` | local time, UTC+7 | 2026-09-01 00:00:00 – 2026-10-01 23:59:59; its date is the day of `step` | PaySim's day; the hour of day is redrawn, plus a uniformly random minute and second. Legitimate rows follow the hourly volume of IEEE-CIS card-not-present payments; fraud rows the same volume times IEEE-CIS's fraud rate by hour. Between 00:00 and 05:59 fall 4.6% of legitimate and 10.2% of fraud `TRANSFER`/`CASH_OUT` rows (night fraud rate 2.2× the average, as in IEEE-CIS). |
| `customer_id` | string | – | `CUS` + 7 digits | Platform customer. 766,321 customers, median 6 rows each (90th percentile 18, max 166). **Established accounts:** activity drawn from a log-normal weight, capped at 20× the median. **Accounts under 30 days old** (141,850, of which 107,650 opened during the month): all their rows fall in one calendar week; their sessions on the main phone and on other devices are mixed, as for established accounts. |
| `account_age_days` | int | days | 0–4,410 (median 488) | Days since the account was opened. Established accounts at the start of the month: 30 days + a log-normal number of days with median 500, at most 12 years (so up to 4,410 days by the end of the month). Accounts flagged as young are under 30 days old at every one of their rows. Consistent within a customer: it rises with `event_time`. |
| `billing_country` | string | ISO-3166 alpha-2 | `VN` (99.0%), `US`, `AU`, `KR`, `JP`, `DE`, `FR`, `TW` | Country of the customer's billing address. 1% of customers bill abroad: overseas Vietnamese. |
| `billing_province` | string | – | one of the 34 provinces in force since July 2025 (Resolution 202/2025/QH15); empty when billing is abroad | Province of the billing address, drawn by population. The six centrally run cities are weighted 1.5×, since online shoppers concentrate there. TP. Hồ Chí Minh 16.0%, Hà Nội 10.0%. |
| `dest_province` | string | – | 34 provinces; empty for `CASH_IN` and `DEBIT` | Counterparty province: the receiver for `TRANSFER`, the withdrawal point for `CASH_OUT`, the shipping address for `PAYMENT`. It equals the billing province unless the signal *province mismatch* is on, in which case another province is drawn by population. For customers billed abroad (no billing province) it is drawn by population, and no mismatch can be computed. This signal is near-neutral by design: 30% of ordinary legitimate rows and 100% of "sending money home" rows have it, against 40–45% of fraud. |
| `dest_prior_tx_90d` | nullable int | count | 0–52 (median 2); empty for `CASH_IN` and `DEBIT` | Earlier transactions from this customer to the same payee, cash-out point or merchant in the last 90 days, as kept by the platform (including history before this month). 0 means a first-time payee. When the payee is known, the count is Geometric(0.25), the same for fraud and legitimate rows. An account opened during the month has no earlier history, so the count never exceeds the customer's earlier `TRANSFER`/`CASH_OUT`/`PAYMENT` rows. |
| `channel` | string | – | `app` (89.6%), `web` (10.4%) | Session channel. Web sessions are a minority, as in Vietnam where about 96% of shoppers order by phone. |
| `os` | string | – | `Android`, `iOS` for app; `Windows`, `macOS`, `Android`, `iOS` for web | Operating system of the session device. The customer's home phone has a fixed OS: Android 61% (StatCounter, Vietnam). Web devices follow a Windows-heavy split (tablets and phone browsers included). |
| `browser` | string | – | `Chrome`, `Cốc Cốc`, `Edge`, `Safari`, `Firefox`; empty for app sessions | Browser of web sessions, drawn by operating system: Safari only on macOS and iOS, Edge only on Windows and macOS, Cốc Cốc (a Vietnamese browser) on Windows and Android. |
| `device_id` | string | – | 16 hex digits | Device fingerprint. A session uses one of:<ul><li>the customer's home phone, possibly shared with 1–3 family members;</li><li>the customer's own web device;</li><li>a brand-new device;</li><li>a device shared with unrelated accounts (borrowed phone, shop or office computer), 2–4 rows per device, grouped without looking at the scenario.</li></ul>1,771,646 devices; 92,228 of them used by 2 or more customers. Because shared devices are grouped without the scenario, "this device already had fraud", computed in time order, raises the fraud rate only 1.3× in `TRANSFER` and 1.4× in `CASH_OUT`. Any device or customer history must use earlier rows only. |
| `device_known_days` | int | days | 0–4,396 (median 169) | Days since this device was first linked to this account, as kept by the platform. 0 = linked today (new device) or account opened today. Consistent within a customer and device, and never larger than `account_age_days`. |
| `ip_country` | string | ISO-3166 alpha-2 | `VN` (92%), then SG, US, JP, DE, NL, HK, KR, TH, AU, TW, CN, KH, MY, FR | Country of the session IP. It differs from the billing country when the signal *foreign IP* is on. A foreign IP comes either from a regional list (travel, cross-border work) or a VPN-exit list. Which list is used is drawn with one share for every row (67% VPN), without the scenario, so the country adds nothing beyond "foreign". A customer billed abroad with a foreign IP is back in Vietnam or behind a VPN. |
| `ip_distance_km` | float | km | 0–16,668 (median 28) | Distance between the IP geolocation and the billing address, both at the level of a province administrative centre or a country point. For a domestic IP, 70% geolocate to the billing province (0–40 km); the rest geolocate to a carrier gateway in Hà Nội, TP. Hồ Chí Minh or Đà Nẵng, as mobile IPs in Vietnam often do. |
| `failed_attempts_24h` | int | count | 0–8 (median 0) | Failed logins, OTPs or payments by this customer in the previous 24 h. 1 + Poisson(0.7) when the signal *failed attempts* is on, otherwise 0. Drawn row by row, so two close transactions of one customer may disagree (a limitation). |

## 3. How the synthetic columns relate to fraud

No single synthetic field gives the label away. Measured inside `TRANSFER` and `CASH_OUT` separately (technical report, section 5):
- **Strongest single field:** first-time payee in `TRANSFER`, which raises the fraud rate 3.0× (precision 2.3%, AUC 0.742); new device in `CASH_OUT` raises it 3.7×.
- **No field:** has lift above 5, precision above 5%, or single-field AUC above 0.75.
- **Night hour** (`event_time` 00:00–05:59): 2.2×, as in IEEE-CIS.
- **Combinations:** they carry the information, as in real data. The best pair lifts 6.6–7.8×, the best triple 10.3–15.0×.
- **History per device or customer** (counts, shares of transfer types, new payees and new devices in earlier rows, time since the previous row): adds nothing beyond the signals.

## 4. Columns derived later (not in the raw file)

The project brief lists risk features such as "address mismatch flag", "new-device flag", "velocity per account" and "time since last purchase". These are left to feature engineering and can be computed from the columns above:
- **Address mismatch:** `dest_province` ≠ `billing_province`.
- **New device:** `device_known_days` = 0, or a device first seen for the customer.
- **Shared device:** distinct customers seen on the `device_id` so far, counted in time order.
- **Velocity and recency:** from `customer_id` and `event_time`.
- **Hour of day:** from `event_time`, never from `step`.

**Not features:** `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest` (PaySim's authors' rule; with them a model reaches AUC 0.998), `step`, `isFlaggedFraud`, `nameOrig`, `nameDest`, and the calendar day of `event_time`.

## 5. Cleaned file

**Dataset:** `transactions_clean.parquet`: 6,362,620 rows × 25 columns, one row per transaction. Built from the raw file by the cleaning program; the rules and the evidence for each are in the data cleaning report.

**What changes from the raw file:**

| Column | In the cleaned file |
|---|---|
| (rows) | The 9,476 events written twice are removed; `transaction_id` is unique. |
| `event_time` | A date-time (not text), local time UTC+7. Times written in UTC (ending in `Z`) are moved by +7 hours. The 1,805 times `1970-01-01 07:00:00` are empty. |
| `account_age_days` | `-1` is recomputed from the customer's other rows when they pin it to one value (2,414 rows), otherwise empty (728). Ages equal to the days since 1970-01-01 (12,729 rows of 1,554 customers) are empty. |
| `billing_province`, `dest_province` | One of the 34 current provinces. Pre-merger names are mapped to the new province; spellings without diacritics, in capitals, with "Tỉnh"/"TP." and HCM/Hanoi are matched to the official name. |
| `channel`, `os`, `browser` | Only the values listed in section 2. |
| `failed_attempts_24h` | `-1` (timeout marker) is empty. Counts missing while the counter was down stay empty, not 0. |
| `device_id`, `device_known_days`, `ip_country`, `ip_distance_km` | Unchanged; empty where the lookup failed. |
| `step`, `nameOrig`, `nameDest`, the four balance columns, `isFlaggedFraud` | Not in the cleaned file: kept in `paysim_source_columns.parquet`, by `transaction_id`, for checks. They are not features. |

**Flags for values missing because something failed** (bool; True = missing):

| Flag | True when |
|---|---|
| `event_time_missing` | the event time was the 1970 default |
| `account_age_missing` | the account age could not be recovered |
| `dest_province_missing` | the counterparty province is empty on `PAYMENT`, `TRANSFER` or `CASH_OUT` (on `CASH_IN` and `DEBIT` it is empty by design and not flagged) |
| `device_missing` | the device fingerprint failed (`device_id` and `device_known_days` empty) |
| `ip_missing` | the IP lookup failed (`ip_country` and `ip_distance_km` empty) |
| `failed_attempts_missing` | the failed-attempt count is unknown (counter down or timeout) |

Empty values that are not failures carry no flag: `browser` on app sessions, `dest_province` and `dest_prior_tx_90d` on `CASH_IN` and `DEBIT`, and `billing_province` for customers billed abroad.

**Left as in the source:** the 16 zero amounts (all `CASH_OUT` fraud) and the 10,000,000 cap. Neither "amount is 0" nor "amount is exactly 10,000,000" is a usable feature.
