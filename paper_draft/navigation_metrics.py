"""LTC navigation evaluation protocol v1. Standard library only.

Run python navigation_metrics.py to rebuild navigation_summary.csv from
navigation_frames.csv. No models, imagery or reference INS slices are required.
"""
import csv
from itertools import groupby
from math import hypot, isclose, isfinite, sqrt
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
SITES = ("water_long_31s", "forest_long_31s", "suburb_long_31s")
SEASONS = (SITES[1], "forest_summer_11s", "suburb_winter_11s", SITES[2], "suburb_summer_11s")
AXES = ("east_error_m", "north_error_m", "up_error_m")
THRESHOLDS = (5, 10, 25)


def quantile(values, q):
    """Linear interpolation at index (n-1)q. No parametric distribution."""
    if not values:
        return None
    a = sorted(values)
    pos = (len(a)-1)*q
    i = int(pos)
    return a[i] + (a[min(i+1, len(a)-1)] - a[i])*(pos-i)


def rms(seq):
    return sqrt(fmean(x*x for x in seq)) if seq else None


def metrics(rows):
    """One uninterrupted clip per case. Never connect or time across resets."""
    if not rows:
        raise ValueError("An evaluation needs at least one scheduled query")
    distances, durations, uninterrupted, seen = [], [], [], set()
    for case, part in groupby(rows, key=lambda x: x["case"]):
        clip = list(part)
        if case in seen:
            raise ValueError("Each clip must be contiguous")
        seen.add(case)
        stamps = [int(r["timestamp_us"]) for r in clip]
        if any(a >= b for a, b in zip(stamps, stamps[1:])):
            raise ValueError("Invalid query ordering")
        durations.append((stamps[-1]-stamps[0])/1e6)
        length = streak = 0.
        for i, r in enumerate(clip):
            step = float(r["step_m"])
            if not isfinite(step) or step < 0 or (i == 0 and step != 0):
                raise ValueError("Clip must begin at zero reference distance")
            length += step
            connected = i and all(q["spatial_m"] is not None for q in (clip[i-1], r))
            streak = streak + step if connected else 0.
            uninterrupted.append(streak)
        distances.append(length)
    xyz, horizontal, spatial = [], [], []
    for r in rows:
        values = [r[k] for k in AXES + ("horizontal_m", "spatial_m")]
        if all(x is None for x in values):
            continue
        if not all(x is not None and isfinite(float(x)) for x in values):
            raise ValueError("Incomplete or invalid fix")
        e, n, u, h, d = map(float, values)
        if not (isclose(h, hypot(e, n), abs_tol=1e-7) and isclose(d, hypot(e, n, u), abs_tol=1e-7)):
            raise ValueError("Radial errors disagree with the signed coordinate errors")
        xyz.append((e, n, u))
        horizontal.append(h)
        spatial.append(d)
    N, V = len(rows), len(spatial)
    out = dict(queries=N, outputs=V, availability=V/N,
               flight_s=sum(durations), sampled_distance_m=sum(distances),
               longest_gnss_free_m=max(distances), longest_valid_run_m=max(uninterrupted),
               rmse_e_m=rms([p[0] for p in xyz]), rmse_n_m=rms([p[1] for p in xyz]),
               rmse_z_m=rms([p[2] for p in xyz]), rmse_xy_m=rms(horizontal), rmse_3d_m=rms(spatial),
               max_3d_m=max(spatial, default=None), p95_3d_m=quantile(spatial, .95),
               cep50_m=quantile(horizontal,.5), cep95_m=quantile(horizontal,.95))
    for axis, errors in (("xy", horizontal), ("3d", spatial)):
        for threshold in THRESHOLDS:
            count = sum(x <= threshold for x in errors)
            out[f"hits_{axis}_{threshold}m"] = count
            out[f"rate_{axis}_{threshold}m"] = count/N
    times = [float(r["compute_s"]) for r in rows if r.get("compute_s") is not None]
    if any(not isfinite(x) or x <= 0 for x in times):
        raise ValueError("Invalid elapsed time")
    # Never use a partial timing sample as a complete benchmark.
    total = sum(times) if len(times) == N else None
    out.update(timed_queries=len(times), compute_s=total,
               wall_nav_hz=V/total if total else None,
               latency_mean_ms=1e3*fmean(times) if total else None,
               latency_p95_ms=1e3*quantile(times,.95) if total else None,
               latency_max_ms=1e3*max(times) if total else None,
               service_over_1s=sum(t>1 for t in times) if total else None)
    # Online-only fields require timestamps from one physical clock. Never
    # substitute LTC camera time or simulated filter time for a host clock.
    delays, intervals = [], []
    for _, clip in groupby(rows, key=lambda x: x["case"]):
        prev = None
        for r in clip:
            if r["spatial_m"] is None:
                continue
            capture, release = r.get("capture_wall_us"), r.get("publish_wall_us")
            if (capture is None) != (release is None):
                raise ValueError("Online timing requires both capture and publish timestamps")
            if capture is not None:
                capture, release = int(capture), int(release)
                if release < capture or (prev is not None and release <= prev):
                    raise ValueError("Invalid online clock sequence")
                delays.append((release-capture)/1000.)
                if prev is not None:
                    intervals.append((release-prev)/1e6)
                prev = release
    full = bool(V and len(delays) == V)
    out.update(live_publish_hz=len(intervals)/sum(intervals) if full and intervals else None,
               capture_to_publish_mean_ms=fmean(delays) if full else None,
               capture_to_publish_p95_ms=quantile(delays,.95) if full else None)
    return out


def tables(data):
    areas = {c:data[c] for c in SITES}
    for c, rows in areas.items():
        yield dict(group="regions", clip=c, **metrics(rows))
    yield dict(group="regions", clip="pooled", **metrics([r for rows in areas.values() for r in rows]))
    for c in SEASONS:
        yield dict(group="seasons", clip=c, **metrics(data[c][:12]))


def read_frames(path):
    data = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            data.setdefault(row["case"], []).append({k: v if v != "" else None for k,v in row.items()})
    return data


def write_table(file, rows):
    rows = list(rows)
    with file.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    write_table(HERE/"navigation_summary.csv", tables(read_frames(HERE/"navigation_frames.csv")))
