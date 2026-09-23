#!/usr/bin/env python3
"""Aggregate matching numeric JSON metrics across independently trained seeds."""

import argparse
import json
import statistics
from pathlib import Path


def numeric_leaves(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else key
            yield from numeric_leaves(child, path)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield prefix, float(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.inputs]
    leaves = [dict(numeric_leaves(report)) for report in reports]
    common = set.intersection(*(set(item) for item in leaves))
    summary = {}
    for key in sorted(common):
        values = [item[key] for item in leaves]
        summary[key] = {
            "mean": statistics.fmean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "values": values,
        }
    payload = {
        "num_seeds": len(args.inputs),
        "source_files": [str(path.resolve()) for path in args.inputs],
        "std_definition": "sample standard deviation (n-1)",
        "metrics": summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(summary)} aggregated numeric metrics to {args.output}")


if __name__ == "__main__":
    main()
