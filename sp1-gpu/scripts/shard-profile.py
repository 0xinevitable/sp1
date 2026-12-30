"""Summarize one SP1_GPU_PROFILE=1 server log, including interrupted attempts."""
import argparse
import collections
import json
import math
import re
import statistics
from pathlib import Path

EVENT = re.compile(
    r"SP1_GPU_PROFILE id=(\d+) stage=(\w+) phase=(\w+) elapsed_ms=(\d+) "
    r"wall_ms=(\d+) next=(\w+) permit_ms=(\d+)"
)


def summary(samples):
    values = sorted(samples)
    return {
        "count": len(values),
        "median_ms": statistics.median(values),
        "p95_ms": values[math.ceil(len(values) * .95) - 1],
        "max_ms": values[-1],
    }


def parse(lines):
    shards = {}
    for line in lines:
        match = EVENT.search(line)
        if not match:
            continue
        ident, stage, phase, elapsed, wall, after, permit = match.groups()
        row = shards.setdefault((int(ident), stage), dict(
            id=int(ident), stage=stage, phases_ms={}, next="queue", wall_ms=0, permit_ms=None,
        ))
        if row["next"] != phase or int(wall) < row["wall_ms"]:
            raise ValueError(f"Missing or reordered profile events at {ident}/{stage}/{phase}")
        row["phases_ms"][phase] = int(elapsed)
        row.update(next=after, wall_ms=int(wall))
        if after == "end":
            row["permit_ms"] = int(permit)
    if not shards:
        raise ValueError("No shard events; check server stderr and SP1_GPU_PROFILE=1")

    groups = collections.defaultdict(list)
    active = []
    for row in shards.values():
        if row["next"] != "end":
            active.append({k: row[k] for k in ("id", "stage", "next")})
            continue
        groups[row["stage"]].append(row)
    stages = {}
    for stage, rows in groups.items():
        phases = collections.defaultdict(list)
        for row in rows:
            for phase, value in row["phases_ms"].items():
                phases[phase].append(value)
        stages[stage] = {
            "wall": summary(r["wall_ms"] for r in rows),
            "permit": summary(r["permit_ms"] for r in rows),
            "phases": {name: summary(values) for name, values in phases.items()},
            "slowest_id": max(rows, key=lambda r: r["wall_ms"])["id"],
        }
    return {"completed": len(shards)-len(active), "unfinished": active,
            "stages": stages, "shards": list(shards.values())}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("log", type=Path)
    cli.add_argument("--summary", action="store_true", help="omit per-shard details")
    args = cli.parse_args()
    with args.log.open("rb") as raw:
        encoding = "utf-16" if raw.read(2) in (b"\xff\xfe", b"\xfe\xff") else "utf-8"
    with args.log.open(encoding=encoding, errors="replace") as stream:
        result = parse(stream)
    if args.summary:
        result.pop("shards")
    print(json.dumps(result, indent=2))
