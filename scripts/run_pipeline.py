"""
scripts/run_pipeline.py
Master orchestrator for the fraud detection pipeline.

Usage:
  python scripts/run_pipeline.py              # full run
  python scripts/run_pipeline.py --from model # resume from model training
  python scripts/run_pipeline.py --stage features
"""

import os, sys, time, argparse, traceback
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

STAGE_ORDER = ["generate", "features", "train", "serve"]

def banner(text):
    w = 62
    print("\n" + "█" * w)
    pad = (w - 2 - len(text)) // 2
    print("█" + " " * pad + text + " " * (w - 2 - pad - len(text)) + "█")
    print("█" * w)

def run_pipeline(start_from="generate"):
    banner(f"FRAUD DETECTION PIPELINE  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    timings = {}

    stages = {
        "generate": ("python ingestion/generate_data.py",    "Generating synthetic data"),
        "features": ("python features/feature_pipeline.py",  "Engineering features"),
        "train":    ("python model/train_model.py",           "Training XGBoost model"),
        "serve":    ("uvicorn serving.model_server:app --port 8000", "Starting serving endpoint"),
    }

    start_idx = STAGE_ORDER.index(start_from)

    for stage in STAGE_ORDER[start_idx:]:
        cmd, desc = stages[stage]
        print(f"\n  [{stage.upper()}]  {desc} ...")
        t0 = time.time()

        if stage == "serve":
            print(f"  Run manually: {cmd}")
            print(f"  Then: curl -X POST http://localhost:8000/score ...")
            break

        ret = os.system(f"cd {ROOT} && {cmd}")
        elapsed = time.time() - t0
        ok = ret == 0
        timings[stage] = {"ok": ok, "elapsed": elapsed}

        if not ok:
            print(f"\n  Pipeline halted at [{stage}]")
            sys.exit(1)

    print("\n" + "=" * 62)
    for stage, info in timings.items():
        sym = "✓" if info["ok"] else "✗"
        print(f"  [{sym}] {stage:<15}  {info['elapsed']:.1f}s")
    print("=" * 62)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="start_from", default="generate", choices=STAGE_ORDER)
    parser.add_argument("--stage", dest="only_stage", default=None, choices=STAGE_ORDER)
    args = parser.parse_args()
    run_pipeline(start_from=args.only_stage or args.start_from)
