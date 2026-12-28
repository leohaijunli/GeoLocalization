"""Check a closed-loop candidate against the frozen RC6 observations."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from experiments.rc6_navigation import baseline


def metrics(errors):
    if len(errors) != 32 or any(type(e) not in (float, int) or not math.isfinite(e)
                                or e < 0 for e in errors):
        raise ValueError("Expected 32 finite horizontal errors in metres")
    return math.sqrt(math.fsum(x*x for x in errors)/len(errors)), max(errors)


def compare(case, result, spec, *, verify=False):
    ref = spec["cases"][case]
    for key in ("delay_s", "provider", "models", "inputs", "reference_hash"):
        if result[key] != (ref[key] if key in ref else spec[key]):
            raise ValueError(f"{case}: changed {key}")
    frames = [[j["visual"]["frame"], j["visual"]["timestamp_us"]] for j in result["jobs"]]
    if result["case"] != case or frames != [row[:2] for row in ref["frames"]]:
        raise ValueError(f"{case}: changed frame sequence")
    errors = result["errors_m"]
    current, peak = metrics(errors)
    original = [row[2] for row in ref["frames"]]
    previous, limit = metrics(original)
    if verify:
        passed = errors == original
    else:
        passed = peak <= limit and (case != "water_long_31s" or current < previous)
    print(f"{case}: RMSE {previous:.6f} -> {current:.6f} m, max {limit:.6f} -> {peak:.6f} m",
          "PASS" if passed else "FAIL")
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify-source", action="store_true")
    group.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    spec = baseline()
    folder = args.candidate or Path(spec["source"])
    passed = True
    for case, ref in spec["cases"].items():
        data = (folder / (case + ".json")).read_bytes()
        if args.verify_source and hashlib.sha256(data).hexdigest() != ref["source_sha256"]:
            raise ValueError(f"{case}: source file changed")
        passed &= compare(case, json.loads(data), spec, verify=args.verify_source)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
