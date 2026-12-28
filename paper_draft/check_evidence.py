"""Check the paper's frame summaries, calibrations and photo manifest using Python 3."""
from collections import defaultdict
import csv
import hashlib
import json
from math import atan, degrees, dist, isclose, sqrt
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def check_scores(queries, expected):
    assert len(queries) == expected["n"]
    errors = sorted(float(q["navigation_error_m"]) for q in queries if q["navigation_error_m"])
    assert len(errors) == expected["outputs"]
    assert sum(e <= 10 for e in errors) == expected["within_10"]
    assert sum(int(q["pairs_evaluated"]) for q in queries) == expected["pairs"]
    assert sum(int(q["shifted_tile"]) for q in queries) == expected["crops"]
    assert sum(q["update"] == "accepted" for q in queries) == expected["accepted"]
    assert sum(q["search_mode"] == "fallback_global" for q in queries) == expected["fallback"]
    if errors:
        assert isclose(sqrt(sum(x*x for x in errors)/len(errors)), expected["rmse"])
        assert isclose(errors[-1], expected["peak"])
        t = 0.95 * (len(errors)-1)
        i = int(t)
        p95 = errors[i] + (t-i)*(errors[min(i+1, len(errors)-1)] - errors[i])
        assert isclose(p95, expected["p95"])


def main():
    cal = json.loads((HERE / "ltc_calibration.json").read_bytes())
    records = rows("ltc_frames.csv")
    groups = defaultdict(list)
    for row in records:
        group = groups[row["arm"], row["clip"]]
        assert int(row["query_index"]) == len(group)
        group.append(row)
    assert {item["flight"] for item in cal} == {r["flight"] for r in records}
    for item in cal:
        c = item["camera"]
        assert (c["width"], c["height"]) == (1600, 1100)
        assert len(c["dist"]) == 4
        assert item["imu_noise"] == cal[0]["imu_noise"]
        a, b = (item["extrinsics"][k] for k in ("T_bc", "T_cb"))
        for i in range(4):
            for j in range(4):
                # The supplied rotation matrices are orthogonal to about eight decimal places.
                assert isclose(sum(a[i][k]*b[k][j] for k in range(4)), int(i == j), abs_tol=1e-7)
        lever = dist([r[3] for r in a[:3]], (0, 0, 0))
        fov = [2 * degrees(atan(v/(2*c["K"][i][i]))) for i, v in enumerate([c["width"], c["height"]])]
        print(item["flight"], f"lever arm {lever*1000:.2f} mm, nominal FoV {fov[0]:.1f} x {fov[1]:.1f} deg")
    stats = json.loads((HERE / "ltc_evidence.json").read_bytes())
    for arm, clips in stats["ablation"].items():
        for clip, s in clips.items():
            q = groups[arm, clip]
            check_scores(q, s)
            assert [(r["flight"], r["frame"], r["timestamp_us"]) for r in q] == [
                (r["flight"], r["frame"], r["timestamp_us"]) for r in groups["proposed", clip]]
    for category in ("regions", "seasons"):
        for clip, s in stats[category].items():
            check_scores(groups["proposed", clip][:s["n"]], s)
    photos = rows("photos/frames.csv")
    for photo in photos:
        q = groups["proposed", photo["clip"]][int(photo["query_index"])]
        assert all(q[k] == photo[k] for k in ("flight", "timestamp_us", "frame"))
        data = (HERE / "photos" / photo["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == photo["sha256"]
        assert struct.unpack(">II", data[16:24]) == (1600, 1100)
    assert (len(cal), len(records), len(photos)) == (5, 516, 11)
    if __package__:
        from .navigation_metrics import read_frames, tables
    else:
        from navigation_metrics import read_frames, tables
    nav = read_frames(HERE / "navigation_frames.csv")
    assert len(nav) == 6 and sum(map(len, nav.values())) == 132
    for c, frames in nav.items():
        for a, b in zip(frames, groups["proposed",c], strict=True):
            assert all(a[k] == b[k] for k in ("frame","timestamp_us","update"))
            if not b["navigation_error_m"]:
                assert a["spatial_m"] is None
                continue
            assert isclose(float(a["horizontal_m"]),float(b["navigation_error_m"]),abs_tol=1e-6)
            assert isclose(float(a["estimated_height_m"])-float(a["reference_nhn_m"]),
                           float(a["up_error_m"]),abs_tol=1e-7)
    nav_table = rows("navigation_summary.csv")
    assert len(nav_table) == 9
    for a,b in zip(nav_table,tables(nav),strict=True):
        assert a.keys() == b.keys()
        for k,v in b.items():
            if isinstance(v, float):
                assert isclose(float(a[k]),v,abs_tol=1e-9,rel_tol=1e-10), k
            else:
                assert a[k] == (str(v) if v is not None else ""), k
    print("Verified 132 navigation queries and 9 summaries against the horizontal baseline.")
    if __package__:
        from .ltc_rates import calculate
    else:
        from ltc_rates import calculate
    rates = rows("ltc_rates.csv")
    expected_rates = calculate()
    assert len(rates) == len(expected_rates) == 40
    for actual, expected in zip(rates, expected_rates):
        for k, v in expected.items():
            if isinstance(v, float):
                assert isclose(float(actual[k]), v, rel_tol=1e-10, abs_tol=1e-10), k
            else:
                assert actual[k] == ("" if v is None else str(v)), k
    coverage = stats["visual_calibration"]
    assert sum(v["inside95"] for v in coverage.values()) == 70
    assert sum(v["visual_poses"] for v in coverage.values()) == 82
    print("Verified 40 rate summaries and the 70/82 visual coverage tally.")
    print("Verified 516 closed-loop records, 11 original photos and 5 sets of calibration parameters.")


if __name__ == "__main__":
    main()
