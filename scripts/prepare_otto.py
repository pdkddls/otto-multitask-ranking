"""One-time conversion of raw OTTO train.jsonl -> compact sorted parquet."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.otto import convert_jsonl_to_parquet
from src.utils import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert OTTO train.jsonl to canonical parquet.")
    parser.add_argument("--input", default="data/otto/train.jsonl")
    parser.add_argument("--output", default="data/otto_train.parquet")
    parser.add_argument("--chunk-lines", type=int, default=200_000)
    parser.add_argument("--max-sessions", type=int, default=None)
    args = parser.parse_args()

    setup_logging()
    out = convert_jsonl_to_parquet(
        args.input, args.output, chunk_lines=args.chunk_lines, max_sessions=args.max_sessions
    )
    print(f"Wrote canonical OTTO parquet to {out}")


if __name__ == "__main__":
    main()
