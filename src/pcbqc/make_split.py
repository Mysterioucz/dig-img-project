"""Make the fixed train/val/test split for one track. Run ONCE, commit the JSON,
never regenerate (otherwise classical and DL get scored on different images).

    python -m pcbqc.make_split data/gt/copper_trace.jsonl data/splits/copper_trace.json --seed 42

Stratified by verdict so PASS/FAIL ratios match across subsets.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .schema import read_jsonl


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("gt")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.7, 0.15, 0.15))
    args = ap.parse_args(argv)
    if Path(args.out).exists():
        raise SystemExit(f"{args.out} already exists; splits must not change once made")

    groups: dict[str, list[str]] = {}
    for r in read_jsonl(args.gt):
        groups.setdefault(r.verdict, []).append(r.image_id)
    rng = random.Random(args.seed)
    split = {"train": [], "val": [], "test": []}
    for ids in groups.values():
        ids = sorted(ids)
        rng.shuffle(ids)
        n = len(ids)
        a = round(n * args.ratios[0])
        b = a + round(n * args.ratios[1])
        split["train"] += ids[:a]
        split["val"] += ids[a:b]
        split["test"] += ids[b:]
    for k in split:
        split[k].sort()
    split["_meta"] = {"seed": args.seed, "ratios": list(args.ratios), "source": args.gt}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(split, indent=1))
    print({k: len(v) for k, v in split.items() if k != "_meta"})


if __name__ == "__main__":
    main()
