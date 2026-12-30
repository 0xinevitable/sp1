"""Summarize the stdout/stderr of one bounded normalize-bench process."""
import argparse
import json
import re
from pathlib import Path


def summarize(paths):
    pool = None
    core = None
    result = None
    peak = reserved = allocations = 0
    pressure = []
    for path in paths:
        with path.open("rb") as f:
            encoding = "utf-16" if f.read(2) in (b"\xff\xfe", b"\xfe\xff") else "utf-8"
        with path.open(encoding=encoding, errors="replace") as stream:
            for line in stream:
                fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
                if line.startswith("SP1_GPU_BUDGET "):
                    if pool is not None:
                        raise ValueError("use logs from one process only")
                    pool = int(fields["pool_mib"])
                elif line.startswith("SP1_GPU_ALLOC "):
                    event = fields["event"]
                    if event == "alloc":
                        allocations += 1
                    else:
                        pressure.append({"event": event, "status": line.split("status=")[-1].strip(),
                                         **{k: int(fields[k]) for k in ("requested", "used", "reserved")}})
                    peak = max(peak, int(fields["peak"]))
                    reserved = max(reserved, int(fields["reserved"]))
                elif line.startswith("core_verified=true "):
                    core = float(fields["core_seconds"])
                elif line.startswith("normalize_verified=true "):
                    if result is not None:
                        raise ValueError("multiple results")
                    result = {"backend": fields["backend"],
                              "setup_and_prove_seconds": float(fields["setup_and_prove_seconds"]),
                              "verify_seconds": float(fields["verify_seconds"])}
    if pool is None:
        raise ValueError("missing bounded-pool marker")
    return {"pool_mib": pool, "core_seconds": core,
            "verified": core is not None and result is not None, "normalize": result,
            "allocation_events": allocations, "pressure": pressure,
            "pool_peak_mib": peak / 2**20 if peak else None,
            "sampled_pool_reserved_mib": reserved / 2**20 if reserved else None}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("logs", type=Path, nargs="+")
    args = cli.parse_args()
    print(json.dumps(summarize(args.logs), indent=2))
