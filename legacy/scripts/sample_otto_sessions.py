from __future__ import annotations

import argparse
import random
from pathlib import Path


def reservoir_sample_jsonl(source: Path, destination: Path, sessions: int, seed: int) -> None:
    """Reservoir-sample complete OTTO session lines without loading the full corpus."""
    if sessions < 1:
        raise ValueError("sessions must be >= 1")
    rng = random.Random(seed)
    reservoir: list[str] = []
    seen = 0
    with source.open("r", encoding="utf-8") as src:
        for seen, line in enumerate(src, start=1):
            if seen <= sessions:
                reservoir.append(line)
                continue
            j = rng.randint(1, seen)
            if j <= sessions:
                reservoir[j - 1] = line

    if seen < sessions:
        raise ValueError(f"Requested {sessions} sessions but source only contains {seen}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as dst:
        dst.writelines(reservoir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Randomly sample complete sessions from OTTO train.jsonl.")
    parser.add_argument("--input", default="data/train.jsonl")
    parser.add_argument("--output", default="data/train_sample_50000.jsonl")
    parser.add_argument("--sessions", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    reservoir_sample_jsonl(Path(args.input), Path(args.output), args.sessions, args.seed)
    print(f"Wrote {args.sessions} real OTTO sessions to {args.output}")


if __name__ == "__main__":
    main()
