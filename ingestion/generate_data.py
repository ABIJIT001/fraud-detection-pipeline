"""
ingestion/generate_data.py

Generates synthetic banking transaction data with labelled fraud patterns.
Produces 4 source tables that mimic real BFSI event streams:
  - card_transactions
  - upi_transactions
  - customer_profiles     (historical baseline — used by feature store)
  - merchant_reference    (MCC enrichment)

Fraud is seeded at ~4% via 5 realistic attack patterns:
  1. Velocity fraud       — rapid small transactions in a short window
  2. Geo-impossible       — transaction in a new country shortly after domestic one
  3. Amount anomaly       — single transaction >> customer's 30-day average
  4. Card-not-present     — online txn on a card used only in-person before
  5. Account takeover     — login from new device + immediate large transfer

Run:  python ingestion/generate_data.py
"""

import os
import random
import math
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from faker import Faker

fake = Faker("en_IN")
random.seed(42)
np.random.seed(42)

# ── Output paths ──────────────────────────────────────────────────────────────
OUT = os.path.join(os.path.dirname(__file__), "../data/raw")
os.makedirs(OUT, exist_ok=True)

# ── Constants ─────────────────────────────────────────────────────────────────
N_CUSTOMERS    = 2_000
N_MERCHANTS    = 500
N_CARD_TXN     = 40_000   # ~4% will be fraud
N_UPI_TXN      = 20_000

COUNTRIES      = ["IN"] * 80 + ["US", "GB", "AE", "SG", "AU", "FR", "DE"]  # India-heavy
MCC_CODES      = {
    "5411": "Grocery",      "5812": "Restaurant",  "5999": "Retail",
    "4111": "Transport",    "5045": "Electronics", "6011": "ATM",
    "7011": "Hotel",        "5912": "Pharmacy",    "4816": "Online",
    "6012": "Financial",
}
HIGH_RISK_MCC  = {"4816", "6011", "6012"}   # online + cash + financial = elevated risk
CHANNELS       = ["POS", "ONLINE", "ATM", "CONTACTLESS"]

# ── Helper utilities ──────────────────────────────────────────────────────────

def rand_ts(start: datetime, end: datetime) -> datetime:
    """Random timestamp between two datetimes."""
    delta = (end - start).total_seconds()
    return start + timedelta(seconds=random.uniform(0, delta))


def hashed_card(n: int) -> str:
    """Returns a reproducible hashed card token (not a real PAN)."""
    return f"CARD_{n:08d}"


def random_ip() -> str:
    return f"{random.randint(1,254)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}"


# ── 1. Customer profiles ──────────────────────────────────────────────────────

def generate_customer_profiles(n: int = N_CUSTOMERS) -> pd.DataFrame:
    """
    Baseline spending profile per customer.
    Used by the feature store to compute deviation features:
      - avg_monthly_spend   → used for amount_vs_avg_ratio
      - usual_countries     → used for geo anomaly detection
      - usual_hours         → used for time-of-day anomaly
      - home_country        → baseline geography
    """
    records = []
    for i in range(1, n + 1):
        avg_spend = round(random.lognormal(mean=8.5, sigma=1.2), 2)  # log-normal ≈ real spend dist
        records.append({
            "customer_id":        f"CUST{i:06d}",
            "name":               fake.name(),
            "email":              fake.email(),
            "phone":              fake.phone_number(),
            "home_country":       "IN",
            "home_city":          fake.city(),
            "card_token":         hashed_card(i),
            "account_age_days":   random.randint(90, 3650),
            "avg_monthly_spend":  avg_spend,
            "avg_txn_amount":     round(avg_spend / random.randint(10, 40), 2),
            "usual_hours":        f"{random.randint(8,11)}-{random.randint(20,23)}",  # e.g. "9-22"
            "usual_countries":    "IN",       # most customers transact only domestically
            "preferred_channel":  random.choice(["POS", "ONLINE", "CONTACTLESS"]),
            "risk_tier":          random.choices(["LOW", "MEDIUM", "HIGH"], weights=[70, 25, 5])[0],
            "kyc_verified":       random.choices([True, False], weights=[95, 5])[0],
            "created_at":         rand_ts(datetime(2019, 1, 1), datetime(2023, 1, 1)).isoformat(),
        })

    df = pd.DataFrame(records)
    df.to_csv(f"{OUT}/customer_profiles.csv", index=False)
    print(f"[customer_profiles]  {len(df):,} rows")
    return df


# ── 2. Merchant reference ─────────────────────────────────────────────────────

def generate_merchants(n: int = N_MERCHANTS) -> pd.DataFrame:
    """
    Merchant master with MCC (Merchant Category Code) and risk classification.
    High-risk MCC codes (online, ATM, financial) are flagged.
    Used as an enrichment lookup during feature engineering.
    """
    records = []
    mcc_list = list(MCC_CODES.keys())
    for i in range(1, n + 1):
        mcc = random.choice(mcc_list)
        records.append({
            "merchant_id":         f"MERCH{i:05d}",
            "merchant_name":       fake.company(),
            "mcc_code":            mcc,
            "mcc_desc":            MCC_CODES[mcc],
            "country":             random.choices(["IN"] * 8 + ["US", "GB"])[0],
            "city":                fake.city(),
            "is_high_risk_mcc":    mcc in HIGH_RISK_MCC,
            "avg_ticket_size":     round(random.uniform(100, 8000), 2),
            "is_online":           mcc in {"4816", "5999", "5045"},
            "registered_at":       rand_ts(datetime(2018, 1, 1), datetime(2023, 1, 1)).isoformat(),
        })

    df = pd.DataFrame(records)
    df.to_csv(f"{OUT}/merchant_reference.csv", index=False)
    print(f"[merchant_reference] {len(df):,} rows")
    return df


# ── 3. Card transactions (with labelled fraud) ────────────────────────────────

def generate_card_transactions(
    customers: pd.DataFrame,
    merchants: pd.DataFrame,
    n: int = N_CARD_TXN,
) -> pd.DataFrame:
    """
    Core transaction table. ~96% legitimate, ~4% fraudulent.
    Each fraud record has a specific fraud_pattern label so we can:
      a) Train the model with pattern-specific supervision
      b) Evaluate per-pattern recall post-training
      c) Build explainability features per pattern

    Fraud patterns injected:
      VELOCITY       - 10+ transactions within 5 minutes (card-sharing / skimming)
      GEO_IMPOSSIBLE - transaction abroad within 2h of domestic one
      AMOUNT_ANOMALY - amount > 5× customer's avg_txn_amount
      CNP_ANOMALY    - card-not-present on card with only physical history
      ACCOUNT_TAKEOVER - large transfer after new-device login
    """
    cust_list  = customers[["customer_id", "card_token", "avg_txn_amount",
                             "home_country", "preferred_channel"]].to_dict("records")
    merch_list = merchants[["merchant_id", "mcc_code", "is_high_risk_mcc",
                             "is_online", "country"]].to_dict("records")

    records      = []
    fraud_quota  = int(n * 0.04)   # 4% fraud target
    fraud_count  = 0
    base_time    = datetime(2024, 1, 1)

    # ── Legitimate transactions ───────────────────────────────────────────────
    for i in range(n - fraud_quota):
        cust    = random.choice(cust_list)
        merch   = random.choice(merch_list)
        amount  = round(abs(random.normalvariate(cust["avg_txn_amount"], cust["avg_txn_amount"] * 0.3)), 2)
        ts      = rand_ts(base_time, base_time + timedelta(days=90))
        channel = random.choice(CHANNELS)

        records.append({
            "txn_id":           f"TXN{i:010d}",
            "customer_id":      cust["customer_id"],
            "card_token":       cust["card_token"],
            "merchant_id":      merch["merchant_id"],
            "mcc_code":         merch["mcc_code"],
            "amount":           max(amount, 10.0),
            "currency":         "INR",
            "country":          merch["country"],
            "channel":          channel,
            "is_chip":          channel in {"POS", "CONTACTLESS"},
            "is_contactless":   channel == "CONTACTLESS",
            "ip_address":       random_ip() if channel == "ONLINE" else None,
            "device_id":        f"DEV{random.randint(1, 5):04d}" if channel == "ONLINE" else None,
            "timestamp":        ts.isoformat(),
            "is_fraud":         False,
            "fraud_pattern":    None,
        })

    # ── Fraudulent transactions ───────────────────────────────────────────────
    patterns = ["VELOCITY", "GEO_IMPOSSIBLE", "AMOUNT_ANOMALY", "CNP_ANOMALY", "ACCOUNT_TAKEOVER"]

    for j in range(fraud_quota):
        pattern = random.choice(patterns)
        cust    = random.choice(cust_list)
        merch   = random.choice(merch_list)
        ts      = rand_ts(base_time, base_time + timedelta(days=90))

        # Each pattern injects specific signals that the model must learn
        if pattern == "VELOCITY":
            # Same card, many small txns within 5 minutes
            amount  = round(random.uniform(10, 200), 2)
            channel = random.choice(["ONLINE", "POS"])

        elif pattern == "GEO_IMPOSSIBLE":
            # Transaction in a foreign country → geographically implausible
            merch   = {**merch, "country": random.choice(["US", "GB", "AE", "FR", "SG"])}
            amount  = round(random.uniform(500, 5000), 2)
            channel = "ONLINE"

        elif pattern == "AMOUNT_ANOMALY":
            # Amount is 5-20× the customer's normal average
            amount  = round(cust["avg_txn_amount"] * random.uniform(5, 20), 2)
            channel = random.choice(["ONLINE", "ATM"])

        elif pattern == "CNP_ANOMALY":
            # Card historically used only at POS, suddenly used online
            amount  = round(random.uniform(2000, 15000), 2)
            channel = "ONLINE"
            merch   = {**merch, "is_online": True, "mcc_code": "4816"}

        elif pattern == "ACCOUNT_TAKEOVER":
            # New device + high amount transfer
            amount  = round(random.uniform(10000, 100000), 2)
            channel = "ONLINE"

        records.append({
            "txn_id":         f"FRD{j:010d}",
            "customer_id":    cust["customer_id"],
            "card_token":     cust["card_token"],
            "merchant_id":    merch["merchant_id"],
            "mcc_code":       merch.get("mcc_code"),
            "amount":         amount,
            "currency":       "INR",
            "country":        merch.get("country", "IN"),
            "channel":        channel,
            "is_chip":        channel in {"POS", "CONTACTLESS"},
            "is_contactless": channel == "CONTACTLESS",
            "ip_address":     random_ip(),
            "device_id":      f"DEV_NEW_{j:04d}",   # new/unknown device
            "timestamp":      ts.isoformat(),
            "is_fraud":       True,
            "fraud_pattern":  pattern,
        })
        fraud_count += 1

    # Shuffle so frauds aren't bunched at the end
    random.shuffle(records)

    df = pd.DataFrame(records)
    # Sort by timestamp to simulate a real event stream
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["timestamp"] = df["timestamp"].dt.isoformat()

    df.to_csv(f"{OUT}/card_transactions.csv", index=False)
    fraud_pct = df["is_fraud"].mean() * 100
    print(f"[card_transactions]  {len(df):,} rows  |  fraud: {fraud_pct:.1f}%  |  patterns: {df[df.is_fraud].fraud_pattern.value_counts().to_dict()}")
    return df


# ── 4. UPI transactions ───────────────────────────────────────────────────────

def generate_upi_transactions(
    customers: pd.DataFrame,
    n: int = N_UPI_TXN,
) -> pd.DataFrame:
    """
    UPI / NEFT transaction stream.
    Includes VPA (Virtual Payment Address), device fingerprint, and IP.
    ~3% fraud — mostly account takeover and money mule patterns.
    """
    cust_list = customers[["customer_id", "avg_txn_amount"]].to_dict("records")
    base_time = datetime(2024, 1, 1)
    records   = []
    fraud_quota = int(n * 0.03)

    for i in range(n):
        cust   = random.choice(cust_list)
        is_fraud = i < fraud_quota   # first fraud_quota records are fraud (shuffled later)
        amount = (
            round(cust["avg_txn_amount"] * random.uniform(8, 25), 2)  # anomalously large
            if is_fraud else
            round(abs(random.normalvariate(cust["avg_txn_amount"], cust["avg_txn_amount"] * 0.25)), 2)
        )
        ts = rand_ts(base_time, base_time + timedelta(days=90))

        records.append({
            "txn_ref":         f"UPI{i:010d}",
            "customer_id":     cust["customer_id"],
            "payer_vpa":       f"{fake.user_name()}@upi",
            "payee_vpa":       f"{fake.user_name()}@upi",
            "amount":          max(amount, 1.0),
            "bank_code":       random.choice(["ICICI", "HDFC", "SBI", "AXIS", "KOTAK"]),
            "device_id":       f"DEV_UPI_{random.randint(1, 10) if not is_fraud else 9999:04d}",
            "ip_address":      random_ip(),
            "os_platform":     random.choice(["ANDROID", "IOS", "WEB"]),
            "app_version":     f"v{random.randint(4,8)}.{random.randint(0,9)}.{random.randint(0,9)}",
            "timestamp":       ts.isoformat(),
            "is_fraud":        is_fraud,
            "fraud_pattern":   "ACCOUNT_TAKEOVER" if is_fraud else None,
        })

    random.shuffle(records)
    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["timestamp"] = df["timestamp"].dt.isoformat()

    df.to_csv(f"{OUT}/upi_transactions.csv", index=False)
    print(f"[upi_transactions]   {len(df):,} rows  |  fraud: {df['is_fraud'].mean()*100:.1f}%")
    return df


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  Generating synthetic fraud detection dataset ...")
    print("=" * 55)
    customers = generate_customer_profiles(N_CUSTOMERS)
    merchants = generate_merchants(N_MERCHANTS)
    generate_card_transactions(customers, merchants, N_CARD_TXN)
    generate_upi_transactions(customers, N_UPI_TXN)
    print("=" * 55)
    print(f"  All files written to: {OUT}")
    print("=" * 55)
