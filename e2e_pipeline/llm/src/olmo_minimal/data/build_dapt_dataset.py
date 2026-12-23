from __future__ import annotations

import argparse
import logging
import random
from typing import Dict, List

from olmo_minimal.io_utils import read_jsonl, write_jsonl
from olmo_minimal.logging_utils import configure_logging

LOGGER = logging.getLogger(__name__)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--val-jsonl", required=True)
    parser.add_argument("--val-fraction", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    configure_logging()
    rows: List[Dict] = read_jsonl(args.input_jsonl)
    rng = random.Random(args.seed)
    rng.shuffle(rows)

    n_val = max(1, int(round(len(rows) * args.val_fraction)))
    val_rows = rows[:n_val]
    train_rows = rows[n_val:]

    write_jsonl(args.train_jsonl, train_rows)
    write_jsonl(args.val_jsonl, val_rows)
    LOGGER.info("Train rows: %d | Val rows: %d", len(train_rows), len(val_rows))

if __name__ == "__main__":
    main()
