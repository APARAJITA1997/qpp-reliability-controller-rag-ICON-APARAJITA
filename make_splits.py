"""Draw query-id splits (writes splits/<name>.txt).

Examples
--------
SciFact, 986 / 211 / 212 claims from all 1,409:
    python scripts/make_splits.py --data-dir data/scifact --source all \
        --names train val test --sizes 986 211 212

NQ, 1,000 development queries for testing:
    python scripts/make_splits.py --data-dir data/nq --source test --names test --sizes 1000

If you have the exact query ids used in the paper, write them to
splits/<name>.txt directly instead of running this script.
"""

import argparse
import random
from pathlib import Path

from qpp_rag.data import load_qrels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--source", default="all", help="qrels split to sample from, or 'all'")
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--sizes", nargs="+", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if len(args.names) != len(args.sizes):
        raise SystemExit("--names and --sizes must have the same length")

    qids = sorted(load_qrels(args.data_dir, args.source))
    random.Random(args.seed).shuffle(qids)
    if sum(args.sizes) > len(qids):
        raise SystemExit(f"Requested {sum(args.sizes)} queries but only {len(qids)} are available")

    out_dir = Path(args.data_dir) / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)
    start = 0
    for name, size in zip(args.names, args.sizes):
        part = sorted(qids[start : start + size])
        (out_dir / f"{name}.txt").write_text("\n".join(part) + "\n", encoding="utf-8")
        print(f"{name}: {len(part)} queries")
        start += size


if __name__ == "__main__":
    main()
