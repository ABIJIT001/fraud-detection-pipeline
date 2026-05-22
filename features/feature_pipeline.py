"""
features/feature_pipeline.py

PySpark Structured Streaming feature engineering layer.
Reads raw transaction events, computes 25+ fraud-detection features,
and writes the enriched feature vectors to the Silver Delta table.

Feature groups:
  1. Velocity features      — txn count/sum in 5m, 1h, 24h windows
  2. Behavioural deviation  — deviation from customer's historical baseline
  3. Geographic features    — country change, impossible travel flag
  4. Device / channel       — new device, channel mismatch, IP risk
  5. Merchant features      — high-risk MCC, online merchant flag

In production:
  - Reads from Kafka topic 'txn-raw-card' via Spark readStream
  - Writes enriched features to 'features-enriched' Kafka topic
    AND persists to Delta Lake for model retraining

For local dev:
  - Reads from Bronze Parquet files (written by kafka_producer --local)
  - Uses processingTime trigger instead of Kafka offsets
"""

import os
import sys
from datetime import datetime

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType,
    BooleanType, IntegerType, TimestampType
)
from pyspark.sql.window import Window

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BRONZE_DIR   = os.path.join(ROOT, "data/bronze")
SILVER_DIR   = os.path.join(ROOT, "data/silver")
PROFILE_PATH = os.path.join(ROOT, "data/raw/customer_profiles.csv")
MERCH_PATH   = os.path.join(ROOT, "data/raw/merchant_reference.csv")
os.makedirs(SILVER_DIR, exist_ok=True)


# ── Spark session ─────────────────────────────────────────────────────────────

def get_spark() -> SparkSession:
    return (
        SparkSession.builder
        .appName("FraudPipeline_Features")
        .config("spark.sql.extensions",        "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.sql.shuffle.partitions", "4")
        # Watermark state store — keeps late data handling memory-bounded
        .config("spark.sql.streaming.stateStore.providerClass",
                "org.apache.spark.sql.execution.streaming.state.HDFSBackedStateStoreProvider")
        .getOrCreate()
    )


# ── Static lookup tables (broadcast joins) ────────────────────────────────────

def load_customer_profiles(spark: SparkSession) -> DataFrame:
    """
    Loads the customer baseline profile as a broadcast table.
    Broadcast join is critical here — customer_profiles is small (~2K rows)
    and joining it with a streaming DataFrame as a broadcast avoids
    shuffle overhead on every micro-batch.
    """
    return (
        spark.read.option("header", True).option("inferSchema", True)
        .csv(PROFILE_PATH)
        .select(
            "customer_id",
            "avg_txn_amount",
            "avg_monthly_spend",
            "home_country",
            "preferred_channel",
            "usual_hours",
            "risk_tier",
        )
        # Cache in memory — this DataFrame is read on every micro-batch
        .cache()
    )


def load_merchant_reference(spark: SparkSession) -> DataFrame:
    """Merchant MCC enrichment table — also broadcast."""
    return (
        spark.read.option("header", True).option("inferSchema", True)
        .csv(MERCH_PATH)
        .select("merchant_id", "mcc_code", "is_high_risk_mcc", "is_online", "avg_ticket_size")
        .cache()
    )


# ── Bronze schema ─────────────────────────────────────────────────────────────

BRONZE_SCHEMA = StructType([
    StructField("txn_id",         StringType(),  False),
    StructField("customer_id",    StringType(),  False),
    StructField("card_token",     StringType(),  True),
    StructField("merchant_id",    StringType(),  True),
    StructField("mcc_code",       StringType(),  True),
    StructField("amount",         DoubleType(),  False),
    StructField("currency",       StringType(),  True),
    StructField("country",        StringType(),  True),
    StructField("channel",        StringType(),  True),
    StructField("is_chip",        BooleanType(), True),
    StructField("is_contactless", BooleanType(), True),
    StructField("ip_address",     StringType(),  True),
    StructField("device_id",      StringType(),  True),
    StructField("timestamp",      StringType(),  False),
    StructField("is_fraud",       BooleanType(), True),   # label — present in training, absent in prod
    StructField("fraud_pattern",  StringType(),  True),
])


# ── Feature engineering ───────────────────────────────────────────────────────

def add_velocity_features(df: DataFrame) -> DataFrame:
    """
    Velocity features: how many transactions has this card/customer made
    in the last 5 minutes, 1 hour, and 24 hours?

    Implemented as window aggregations over a 24h sliding window.
    In production these run on PySpark Structured Streaming with
    watermarks (e.g. .withWatermark("event_time", "10 minutes"))
    to handle late data gracefully.

    High velocity (e.g. 10+ txns in 5 min) is a strong fraud signal
    for card skimming and enumeration attacks.
    """
    # Partition by customer, order by timestamp — look back 24h
    customer_window_24h = (
        Window
        .partitionBy("customer_id")
        .orderBy(F.col("event_ts").cast("long"))
        .rangeBetween(-86400, 0)   # 86400 seconds = 24 hours
    )
    customer_window_1h  = (
        Window
        .partitionBy("customer_id")
        .orderBy(F.col("event_ts").cast("long"))
        .rangeBetween(-3600, 0)
    )
    customer_window_5m  = (
        Window
        .partitionBy("customer_id")
        .orderBy(F.col("event_ts").cast("long"))
        .rangeBetween(-300, 0)
    )

    return (
        df
        # 5-minute velocity (most sensitive to card-present skimming)
        .withColumn("txn_count_5m",    F.count("txn_id").over(customer_window_5m))
        .withColumn("txn_sum_5m",      F.sum("amount").over(customer_window_5m))

        # 1-hour velocity
        .withColumn("txn_count_1h",    F.count("txn_id").over(customer_window_1h))
        .withColumn("txn_sum_1h",      F.sum("amount").over(customer_window_1h))
        .withColumn("unique_merch_1h", F.approx_count_distinct("merchant_id").over(customer_window_1h))

        # 24-hour velocity
        .withColumn("txn_count_24h",   F.count("txn_id").over(customer_window_24h))
        .withColumn("txn_sum_24h",     F.sum("amount").over(customer_window_24h))
        .withColumn("unique_countries_24h",
            F.approx_count_distinct("country").over(customer_window_24h))
    )


def add_deviation_features(df: DataFrame) -> DataFrame:
    """
    Behavioural deviation features: how much does this transaction
    deviate from the customer's established spending baseline?

    The most predictive single feature in most fraud models is
    'amount_vs_avg_ratio' — a £10,000 transaction on a card
    whose average spend is £50 is almost certainly fraud.
    """
    return (
        df
        # How many times the customer's average is this transaction?
        # Values > 5 are strong fraud signals
        .withColumn("amount_vs_avg_ratio",
            F.round(F.col("amount") / F.when(F.col("avg_txn_amount") > 0, F.col("avg_txn_amount")).otherwise(1.0), 4)
        )

        # Is the transaction happening outside the customer's usual active hours?
        # Splits "9-22" into hour_start=9, hour_end=22
        .withColumn("txn_hour",     F.hour("event_ts"))
        .withColumn("usual_start",  F.split("usual_hours", "-").getItem(0).cast("int"))
        .withColumn("usual_end",    F.split("usual_hours", "-").getItem(1).cast("int"))
        .withColumn("is_unusual_hour",
            ~F.col("txn_hour").between(F.col("usual_start"), F.col("usual_end"))
        )

        # Is the customer transacting in their home country?
        .withColumn("is_foreign_country",
            F.col("country") != F.col("home_country")
        )

        # Is the channel different from what this customer usually uses?
        .withColumn("is_unusual_channel",
            F.col("channel") != F.col("preferred_channel")
        )
    )


def add_geo_features(df: DataFrame) -> DataFrame:
    """
    Geographic risk features.

    'impossible_travel' is a hard fraud rule used in most production systems:
    if the last transaction was in India and this one is in the US,
    and they happened within 2 hours, it's physically impossible —
    the card must have been cloned or compromised.

    For the project, we approximate this with:
      - country_change_flag:  this transaction is in a different country than usual
      - foreign_high_amount:  foreign transaction with amount > 2× average
        (foreign transactions are legitimate ~5% of the time, but combined
         with a high amount they're a strong signal)
    """
    return (
        df
        .withColumn("country_change_flag",
            F.col("is_foreign_country").cast("int")
        )
        # High-value foreign transaction: both signals together
        .withColumn("foreign_high_amount",
            (F.col("is_foreign_country") & (F.col("amount_vs_avg_ratio") > 2.0)).cast("int")
        )
        # Multi-country in 24h: transacting in 2+ countries in a day
        .withColumn("multi_country_24h",
            (F.col("unique_countries_24h") > 1).cast("int")
        )
    )


def add_device_features(df: DataFrame) -> DataFrame:
    """
    Device and channel risk features.

    'new_device_flag' is the backbone of account takeover detection —
    a fraudster who compromises credentials will usually attempt the
    first fraudulent transaction from a device we've never seen before.

    In production this join against a device history table uses Redis
    (online feature store) for sub-millisecond lookups. Here we
    simulate it by flagging device IDs that contain "NEW".
    """
    return (
        df
        # Proxy for new device: device_id contains "NEW" (set by generator for fraud)
        # In production: join against device_history table in Redis feature store
        .withColumn("new_device_flag",
            (F.col("device_id").contains("NEW") | F.col("device_id").isNull()).cast("int")
        )

        # Card-not-present: online transaction where card is not physically present
        .withColumn("is_card_not_present",
            (F.col("channel") == "ONLINE").cast("int")
        )

        # High-risk channel + high-risk MCC together
        .withColumn("cnp_high_risk_mcc",
            (
                (F.col("channel") == "ONLINE") &
                (F.col("is_high_risk_mcc") == True)
            ).cast("int")
        )

        # ATM transactions with unusually high amounts (card cloning at ATMs)
        .withColumn("atm_high_amount",
            (
                (F.col("channel") == "ATM") &
                (F.col("amount_vs_avg_ratio") > 3.0)
            ).cast("int")
        )
    )


def add_merchant_features(df: DataFrame) -> DataFrame:
    """
    Merchant-level risk features.
    High-risk MCC codes (online, ATM, financial) have higher
    base fraud rates and must be weighted accordingly.
    """
    return (
        df
        # How much is this transaction vs the merchant's average ticket?
        # A ₹50,000 transaction at a ₹500-average merchant is suspicious
        .withColumn("amount_vs_merch_avg",
            F.round(
                F.col("amount") /
                F.when(F.col("avg_ticket_size") > 0, F.col("avg_ticket_size")).otherwise(1.0),
                4
            )
        )
        # Binary: is this a known high-risk merchant category?
        .withColumn("is_high_risk_mcc_flag",
            F.col("is_high_risk_mcc").cast("int")
        )
    )


def compute_composite_risk_score(df: DataFrame) -> DataFrame:
    """
    Rule-based composite risk score (0–100) computed before the ML model.
    Used as a feature itself AND as a fast pre-filter — transactions with
    score < 10 bypass the ML scorer entirely (cost optimisation).

    Weights are illustrative; in production these are tuned against
    labelled fraud data and reviewed quarterly by the fraud strategy team.
    """
    return df.withColumn(
        "rule_risk_score",
        F.least(F.lit(100.0),
            # Velocity signals
            F.when(F.col("txn_count_5m") >= 5,  30.0).otherwise(0.0) +
            F.when(F.col("txn_count_5m") >= 10, 20.0).otherwise(0.0) +
            F.when(F.col("txn_count_1h") >= 15, 15.0).otherwise(0.0) +

            # Amount anomaly
            F.when(F.col("amount_vs_avg_ratio") > 5.0,  25.0).otherwise(0.0) +
            F.when(F.col("amount_vs_avg_ratio") > 10.0, 15.0).otherwise(0.0) +

            # Geo risk
            F.when(F.col("foreign_high_amount") == 1, 20.0).otherwise(0.0) +
            F.when(F.col("multi_country_24h")   == 1, 10.0).otherwise(0.0) +

            # Device risk
            F.when(F.col("new_device_flag")     == 1, 20.0).otherwise(0.0) +
            F.when(F.col("cnp_high_risk_mcc")   == 1, 10.0).otherwise(0.0) +

            # Time anomaly
            F.when(F.col("is_unusual_hour"),     5.0).otherwise(0.0)
        )
    )


# ── Full feature pipeline ─────────────────────────────────────────────────────

def build_feature_vector(
    df: DataFrame,
    customer_profiles: DataFrame,
    merchant_ref: DataFrame,
) -> DataFrame:
    """
    Assembles the full feature vector by:
      1. Parsing the event timestamp
      2. Joining with customer profile (broadcast)
      3. Joining with merchant reference (broadcast)
      4. Computing all feature groups in order
      5. Selecting the final feature set for model scoring

    The final feature vector has 25 columns, matching the model's
    expected input schema registered in MLflow.
    """

    # Step 1: parse timestamp → event_ts (proper TimestampType)
    df = df.withColumn("event_ts", F.to_timestamp("timestamp"))

    # Step 2: broadcast join with customer profile
    # F.broadcast() hint tells Spark to replicate the small table to every executor
    df = df.join(F.broadcast(customer_profiles), on="customer_id", how="left")

    # Step 3: broadcast join with merchant reference
    df = df.join(F.broadcast(merchant_ref), on="merchant_id", how="left")

    # Step 4: compute all feature groups
    df = add_velocity_features(df)
    df = add_deviation_features(df)
    df = add_geo_features(df)
    df = add_device_features(df)
    df = add_merchant_features(df)
    df = compute_composite_risk_score(df)

    # Step 5: select final feature vector
    # Only include features — no raw PII (card_token, ip_address, etc.)
    feature_cols = [
        # Identity (for downstream joining, not model input)
        "txn_id", "customer_id", "merchant_id", "event_ts",

        # Raw transaction attributes
        "amount", "channel", "country", "mcc_code",

        # Velocity features (5m, 1h, 24h)
        "txn_count_5m",  "txn_sum_5m",
        "txn_count_1h",  "txn_sum_1h",  "unique_merch_1h",
        "txn_count_24h", "txn_sum_24h", "unique_countries_24h",

        # Behavioural deviation
        "amount_vs_avg_ratio", "is_unusual_hour", "is_unusual_channel",

        # Geographic
        "is_foreign_country", "country_change_flag", "foreign_high_amount", "multi_country_24h",

        # Device / channel
        "new_device_flag", "is_card_not_present", "cnp_high_risk_mcc", "atm_high_amount",

        # Merchant
        "amount_vs_merch_avg", "is_high_risk_mcc_flag",

        # Composite rule score (also a model feature)
        "rule_risk_score",

        # Label — kept in Silver for model training, excluded in production scoring
        "is_fraud", "fraud_pattern",
    ]

    return df.select(*[c for c in feature_cols if c in df.columns])


# ── Run feature pipeline ──────────────────────────────────────────────────────

def run_feature_pipeline():
    """
    Runs the feature engineering pipeline in batch mode over Bronze data.
    In production this runs as a Spark Structured Streaming job with:
      - readStream from Kafka
      - foreachBatch writer to Delta
      - processingTime trigger of "30 seconds"
    """
    print("\n" + "=" * 60)
    print("  FEATURE ENGINEERING PIPELINE")
    print("=" * 60)

    spark = get_spark()
    spark.sparkContext.setLogLevel("WARN")

    # Load static lookup tables (broadcast to all executors)
    print("  Loading lookup tables ...")
    customer_profiles = load_customer_profiles(spark)
    merchant_ref      = load_merchant_reference(spark)
    print(f"    customers: {customer_profiles.count():,}  |  merchants: {merchant_ref.count():,}")

    # Read Bronze card transactions
    bronze_path = os.path.join(ROOT, "data/raw/card_transactions.csv")
    if not os.path.exists(bronze_path):
        print(f"  [ERROR] Bronze data not found: {bronze_path}")
        print("  Run: python ingestion/generate_data.py")
        sys.exit(1)

    print("  Reading Bronze transactions ...")
    df_raw = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(bronze_path)
    )
    print(f"    {df_raw.count():,} transactions loaded")

    # Build feature vector
    print("  Computing features ...")
    df_features = build_feature_vector(df_raw, customer_profiles, merchant_ref)

    # Cache for stats
    df_features.cache()
    total         = df_features.count()
    fraud_count   = df_features.filter(F.col("is_fraud") == True).count()
    high_risk     = df_features.filter(F.col("rule_risk_score") >= 50).count()
    avg_ratio     = df_features.agg(F.avg("amount_vs_avg_ratio")).collect()[0][0]

    print(f"    Total records:   {total:,}")
    print(f"    Labelled fraud:  {fraud_count:,}  ({fraud_count/total*100:.1f}%)")
    print(f"    High rule score: {high_risk:,}  (score ≥ 50)")
    print(f"    Avg amount/avg:  {avg_ratio:.2f}×")

    # Write Silver features (Delta format)
    silver_path = os.path.join(SILVER_DIR, "txn_features")
    print(f"\n  Writing Silver features → {silver_path}")
    (
        df_features.write
        .format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .partitionBy("is_fraud")    # partition by label for fast training data reads
        .save(silver_path)
    )

    # Also export as CSV for model training (XGBoost reads pandas DataFrames)
    export_path = os.path.join(ROOT, "data/exports/txn_features.csv")
    os.makedirs(os.path.dirname(export_path), exist_ok=True)
    df_features.toPandas().to_csv(export_path, index=False)
    print(f"  CSV export → {export_path}")

    print("-" * 60)
    print("  Feature engineering complete.")
    print("=" * 60 + "\n")

    spark.stop()


if __name__ == "__main__":
    run_feature_pipeline()
