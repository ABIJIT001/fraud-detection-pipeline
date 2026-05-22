"""
ingestion/kafka_producer.py

Simulates the real-time transaction event stream by reading the generated
CSV files and publishing each row to Kafka as a JSON event, with a
configurable replay delay to mimic true streaming behaviour.

In production this is replaced by:
  - Oracle GoldenGate CDC → Kafka (card_transactions)
  - NPCI real-time API → Kafka (upi_transactions)

Topics produced:
  txn-raw-card   → raw card transaction events
  txn-raw-upi    → raw UPI transaction events

Usage:
  python ingestion/kafka_producer.py                     # stream both topics
  python ingestion/kafka_producer.py --topic card        # card only
  python ingestion/kafka_producer.py --delay 0.01        # 100 events/sec
  python ingestion/kafka_producer.py --local             # write to Delta instead of Kafka
"""

import os
import sys
import json
import time
import argparse
import pandas as pd
from datetime import datetime

# ── Try importing kafka; fall back to local Delta writer ─────────────────────
try:
    from kafka import KafkaProducer
    KAFKA_AVAILABLE = True
except ImportError:
    KAFKA_AVAILABLE = False

# ── Config ────────────────────────────────────────────────────────────────────
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
DATA_DIR        = os.path.join(os.path.dirname(__file__), "../data/raw")
BRONZE_DIR      = os.path.join(os.path.dirname(__file__), "../data/bronze")
os.makedirs(BRONZE_DIR, exist_ok=True)

TOPIC_MAP = {
    "card": "txn-raw-card",
    "upi":  "txn-raw-upi",
}
FILE_MAP = {
    "card": "card_transactions.csv",
    "upi":  "upi_transactions.csv",
}


# ── Serialiser: DataFrame row → Kafka message bytes ──────────────────────────

def row_to_bytes(row: dict) -> bytes:
    """
    Serialises a transaction row to JSON bytes for Kafka.
    Adds a Kafka-side ingestion timestamp so consumers can measure lag.
    """
    payload = {
        **row,
        "_kafka_ingestion_ts": datetime.utcnow().isoformat(),
    }
    return json.dumps(payload, default=str).encode("utf-8")


# ── Kafka producer ────────────────────────────────────────────────────────────

def create_producer() -> "KafkaProducer":
    """
    Creates a KafkaProducer with:
      - acks='all'            → wait for all ISR replicas to confirm (durability)
      - retries=5             → auto-retry on transient broker failures
      - linger_ms=5           → micro-batch for throughput (5ms batching window)
      - compression_type='lz4'→ reduces network I/O by ~60% for JSON payloads
    """
    return KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP,
        acks="all",
        retries=5,
        linger_ms=5,
        compression_type="lz4",
        value_serializer=lambda v: v,   # we handle serialisation manually above
    )


def produce_to_kafka(topic: str, source_file: str, delay: float, limit: int = None):
    """
    Reads the source CSV and publishes each row to the Kafka topic.

    Partition key = customer_id so all events for the same customer
    land on the same partition → ordering guarantee per customer,
    which is critical for velocity feature computation in PySpark.
    """
    df = pd.read_csv(os.path.join(DATA_DIR, source_file))
    if limit:
        df = df.head(limit)

    producer   = create_producer()
    sent       = 0
    errors     = 0
    t_start    = time.time()

    print(f"\n  Producing → {topic}  ({len(df):,} events, delay={delay}s)")

    for _, row in df.iterrows():
        record = row.to_dict()
        key    = record.get("customer_id", "unknown").encode("utf-8")
        msg    = row_to_bytes(record)

        try:
            producer.send(topic, key=key, value=msg)
            sent += 1

            # Progress print every 1 000 events
            if sent % 1_000 == 0:
                rate = sent / (time.time() - t_start)
                print(f"    sent {sent:>7,}  |  rate {rate:>6.0f} events/sec")

            if delay > 0:
                time.sleep(delay)

        except Exception as e:
            errors += 1
            print(f"  [ERROR] Failed to send event: {e}", file=sys.stderr)

    # Flush ensures all buffered messages are delivered before we exit
    producer.flush()
    elapsed = time.time() - t_start
    print(f"  Done. {sent:,} sent, {errors} errors in {elapsed:.1f}s  ({sent/elapsed:.0f} ev/s)")


# ── Local fallback: write to Delta-like Parquet ───────────────────────────────

def produce_local(source_file: str, topic: str):
    """
    When Kafka is not available, write events to a Bronze Parquet file
    partitioned by date — same schema as Kafka consumer output.
    Allows the rest of the pipeline to run without a Kafka cluster.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    df = pd.read_csv(os.path.join(DATA_DIR, source_file))
    df["_kafka_ingestion_ts"] = datetime.utcnow().isoformat()
    df["_topic"]              = topic
    df["_partition"]          = df["customer_id"].apply(lambda x: hash(x) % 8)

    out_path = os.path.join(BRONZE_DIR, topic.replace("-", "_"))
    os.makedirs(out_path, exist_ok=True)

    table = pa.Table.from_pandas(df)
    pq.write_to_dataset(
        table,
        root_path=out_path,
        partition_cols=["_partition"],
        compression="snappy",
    )
    print(f"  [LOCAL] {len(df):,} events written to {out_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fraud pipeline Kafka producer")
    parser.add_argument("--topic",  choices=["card", "upi", "both"], default="both")
    parser.add_argument("--delay",  type=float, default=0.0,
                        help="Seconds between events (0 = max speed)")
    parser.add_argument("--limit",  type=int,   default=None,
                        help="Max events to publish (default: all)")
    parser.add_argument("--local",  action="store_true",
                        help="Write to local Parquet instead of Kafka")
    args = parser.parse_args()

    topics = (
        [("card", TOPIC_MAP["card"], FILE_MAP["card"]),
         ("upi",  TOPIC_MAP["upi"],  FILE_MAP["upi"])]
        if args.topic == "both"
        else [(args.topic, TOPIC_MAP[args.topic], FILE_MAP[args.topic])]
    )

    for name, topic, src_file in topics:
        if args.local or not KAFKA_AVAILABLE:
            print(f"  [LOCAL MODE] Writing {name} to Bronze Parquet ...")
            produce_local(src_file, topic)
        else:
            produce_to_kafka(topic, src_file, delay=args.delay, limit=args.limit)
