"""Check a predictions file before handing it in.

    python -m pcbqc.validate results/copper_trace/classical/predictions.jsonl \
        --gt data/gt/copper_trace.jsonl --split data/splits/copper_trace.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from .schema import read_jsonl, validate_result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("preds")
    ap.add_argument("--gt", help="ground-truth JSONL; checks ids and image sizes match")
    ap.add_argument("--split", help="split JSON; checks every test image has a prediction")
    ap.add_argument("--subset", default="test")
    args = ap.parse_args(argv)

    errors, warnings = [], []
    try:
        preds = list(read_jsonl(args.preds))
    except ValueError as e:
        print(f"FAIL: {e}")
        return 1

    ids = Counter(r.image_id for r in preds)
    for i, n in ids.items():
        if n > 1:
            errors.append(f"{i}: appears {n} times")
    tracks = {r.track for r in preds}
    methods = {r.method for r in preds}
    if len(tracks) > 1 or len(methods) > 1:
        errors.append(f"one file = one track + one method; found tracks={tracks} methods={methods}")

    for r in preds:
        for msg in validate_result(r):
            (warnings if msg.endswith("(warning)") else errors).append(f"{r.image_id}: {msg}")

    if args.gt:
        gt = {r.image_id: r for r in read_jsonl(args.gt)}
        for r in preds:
            g = gt.get(r.image_id)
            if g is None:
                errors.append(f"{r.image_id}: not in ground truth")
            elif list(g.image_size) != list(r.image_size):
                errors.append(f"{r.image_id}: image_size {r.image_size} != GT {g.image_size}")
    if args.split:
        with open(args.split) as f:
            wanted = set(json.load(f)[args.subset])
        missing = wanted - set(ids)
        if missing:
            errors.append(f"{len(missing)} {args.subset} images have no prediction, "
                          f"e.g. {sorted(missing)[:5]}")
        extra = set(ids) - wanted
        if extra:
            warnings.append(f"{len(extra)} predictions are not in the {args.subset} split "
                            "(ignored by evaluate)")

    for w in warnings[:20]:
        print("WARN:", w)
    for e in errors[:50]:
        print("ERROR:", e)
    if len(errors) > 50:
        print(f"... and {len(errors) - 50} more errors")
    print(f"{'FAIL' if errors else 'OK'}: {len(preds)} records, "
          f"{len(errors)} errors, {len(warnings)} warnings")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
