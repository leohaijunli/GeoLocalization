"""Score RC8 after replay. Run python -m experiments.score_rc8_3d from project root."""
from argparse import ArgumentParser
import json

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.rc8_3d import CACHE, OUT, SITES, REVISITS, source, read
from lab.ltc.io_utils import fingerprint
from lab.ltc.ltc_flight_overview import GEOID_NAME, GEOID_SHA256, height_transform, ins_at_camera_times
from lab.ltc.ltc_forest_score import parse_reference
from lab.ltc.ltc_visual_recall import reference_at_keyframes
from paper_draft.navigation_metrics import metrics, tables, write_table


def score_case(case, transform):
    record = read(OUT / (case + ".json"))
    base = read(source(case))
    data = CACHE / case
    ins = CACHE / "long_assets" / f"ins-slice-{case}.csv"
    if (record["case"] != case or record["source_sha256"] != fingerprint(source(case))
            or record["reference_hash"] != fingerprint(ins) or base["reference_hash"] != fingerprint(ins)):
        raise ValueError(f"Changed reference or baseline for {case}")
    for name in ("extrinsics.json", "map.json", "inputs.json"):
        if fingerprint(data / name) != base["inputs"][name]:
            raise ValueError(f"{case}: changed {name}")
    info = read(data / "map.json")
    if info["dsm_vertical_crs"] != "DHHN2016 (EPSG:7837)" or info["horizontal_crs"] != "EPSG:25832":
        raise ValueError("Map CRS mismatch")
    rows = record["rows"]
    timed_path = OUT / "timed" / (case + ".json")
    timing = read(timed_path) if timed_path.exists() else None
    if timing:
        for key in ("case", "source_sha256", "reference_hash", "inputs"):
            if timing[key] != record[key]:
                raise ValueError(f"{case}: timing used different inputs")
        if timing["benchmark"]["query_pair_cache"] or len(timing["rows"]) != len(rows):
            raise ValueError("Incomplete timing or use of pair cache")
        for a,b in zip(rows,timing["rows"],strict=True):
            if any(a[k] != b[k] for k in ("frame","timestamp_us","update")):
                raise ValueError("Timing does not match replay")
            if a["body_enh_m"] is not None:
                np.testing.assert_allclose(a["body_enh_m"], b["body_enh_m"], rtol=0, atol=1e-6)
            elif b["body_enh_m"] is not None:
                raise ValueError("Wrong number of timed outputs")
    stamps = np.array([r["timestamp_us"] for r in rows], dtype=np.int64)
    text = ins.read_text("ascii")
    xy, qa = parse_reference(text, stamps)
    lon, lat, msl, h, _ = ins_at_camera_times(text, stamps)
    e, n, nhn = transform.transform(lon, lat, h, errcheck=True)
    np.testing.assert_allclose(np.c_[e, n], xy, atol=0.001, rtol=0)
    ref = np.column_stack((xy, nhn))
    if not np.isfinite(ref).all():
        raise ValueError("Invalid reference")
    ext = np.array(read(data / "extrinsics.json")["T_bc"])
    cameras, _, angles, offset = reference_at_keyframes(text, stamps, ext, transform)
    if offset != qa["max_camera_to_nearest_reference_us"]:
        raise ValueError("INS sampling mismatch")
    out = []
    for i, (row, old, old_err) in enumerate(zip(rows, base["jobs"], base["errors_m"], strict=True)):
        if (row["timestamp_us"] != old["visual"]["timestamp_us"] or row["update"] != old["result"]
                or row["frame"] != old["visual"]["frame"]):
            raise ValueError("Mismatched query")
        pos = row["body_enh_m"]
        if (pos is None) != (old_err is None):
            raise ValueError("Availability mismatch")
        error = [None] * 5
        if pos is not None:
            delta = np.array(pos) - ref[i]
            if not np.isfinite(delta).all() or delta.shape != (3,):
                raise ValueError("Invalid estimated position")
            error = [*delta, np.linalg.norm(delta[:2]), np.linalg.norm(delta)]
            np.testing.assert_allclose(error[3], old_err, atol=1e-6, rtol=0)
        pose = row["camera_pose"]
        trans = angle = None
        if pose is not None:
            trans = float(np.linalg.norm(np.array(pose["enu_m"]) - cameras[i]))
            angle = float(np.rad2deg(Rotation.from_matrix(
                angles[i].T @ np.asarray(pose["r_world_camera"])).magnitude()))
        out.append(dict(case=case, frame=row["frame"], timestamp_us=row["timestamp_us"],
                        update=row["update"], estimated_height_m=pos[2] if pos else None,
                        reference_nhn_m=nhn[i], nhn_minus_msl_m=nhn[i]-msl[i],
                        east_error_m=error[0], north_error_m=error[1], up_error_m=error[2],
                        horizontal_m=error[3], spatial_m=error[4],
                        step_m=np.linalg.norm(xy[i]-xy[i-1]) if i else 0.,
                        visual_3d_m=trans, visual_deg=angle,
                        compute_s=timing["rows"][i]["compute_s"] if timing else None,
                        visual_s=timing["rows"][i]["visual_s"] if timing else None,
                        pairs=timing["rows"][i]["pairs"] if timing else None))
    return out


def summarize(rows):
    valid = [r for r in rows if r["spatial_m"] is not None]
    poses = [r for r in rows if r["visual_3d_m"] is not None]
    def vals(key):
        return np.array([r[key] for r in valid])
    def rms(x):
        return float(np.sqrt(np.mean(x*x))) if len(x) else None
    dist = sum(r["step_m"] for r in rows)
    # Conservative sampled-distance proxy. Never join the end of one flight to another.
    hit_dist = sum(b["step_m"] for a,b in zip(rows, rows[1:]) if a["case"] == b["case"]
                   and all(q["horizontal_m"] is not None and q["horizontal_m"] < 25 for q in (a,b)))
    hits = {f"visual_hits_{k}m_{k}deg": sum(r["visual_3d_m"] <= k and r["visual_deg"] <= k
                                          for r in poses) for k in (2,5,10)}
    stats = metrics(rows)
    stats.update(both_endpoints_below_25m_fraction=hit_dist/dist if dist else None,
                 visual_outputs=len(poses), visual_median_3d_m=float(np.median(
                     [r["visual_3d_m"] for r in poses])) if poses else None, **hits)
    if not valid:
        return stats
    xy, z, xyz = vals("horizontal_m"), vals("up_error_m"), vals("spatial_m")
    np.testing.assert_allclose(xyz**2, xy**2 + z**2, atol=1e-9, rtol=1e-10)
    stats.update(bias_z_m=float(z.mean()), mae_z_m=np.mean(abs(z)), max_abs_z_m=max(abs(z)),
                 mae_e_m=np.mean(abs(vals("east_error_m"))), mae_n_m=np.mean(abs(vals("north_error_m"))),
                 median_xy_m=stats["cep50_m"], p95_xy_m=stats["cep95_m"], max_xy_m=max(xy),
                 median_3d_m=np.median(xyz), mean_xy_m=np.mean(xy),
                 rmse_3d_if_raw_msl_m=rms(np.hypot(xy,z+vals("nhn_minus_msl_m"))))
    return stats


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--publish-tables", action="store_true",
                        help="Also refresh the two CSV inputs in the local paper_draft directory")
    opt = parser.parse_args()
    transform = height_transform(OUT / GEOID_NAME)
    data = {c:score_case(c,transform) for c in SITES + REVISITS}
    rows = [r for c in data for r in data[c]]
    if (any(len(data[c]) != (32 if c in SITES else 12) for c in data)
            or len({(r["timestamp_us"], r["frame"]) for r in rows}) != 132):
        raise ValueError("Wrong query inventory")
    group = [r for c in SITES for r in data[c]]
    revisit_order = (SITES[1], REVISITS[0], REVISITS[1], SITES[2], REVISITS[2])
    summary = dict(protocol="ltc-navigation-v1", grid_sha256=GEOID_SHA256, transform=transform.description,
                   areas={c:summarize(data[c]) for c in SITES}, pooled_areas=summarize(group),
                   seasons={c:summarize(data[c][:12]) for c in revisit_order},
                   recordings={c:fingerprint(OUT / (c + ".json")) for c in data},
                   timing={c:dict(**read(f)["benchmark"], sha256=fingerprint(f)) for c in data
                           if (f := OUT / "timed" / (c + ".json")).is_file()})
    write_table(OUT/"frames_3d.csv", rows)
    write_table(OUT/"navigation_summary.csv", tables(data))
    if opt.publish_tables:
        paper = OUT.parents[1] / "paper_draft"
        write_table(paper/"navigation_frames.csv", rows)
        write_table(paper/"navigation_summary.csv", tables(data))
    (OUT / "metrics_3d.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    for table in ("areas","seasons"):
        for c,stats in summary[table].items():
            print(table,c,stats["outputs"],*[round(stats[k],3) if stats[k] is not None else None for k in (
                "rmse_xy_m","rmse_z_m","rmse_3d_m","max_3d_m","bias_z_m")],stats["hits_3d_10m"])
    print(summary["pooled_areas"])


if __name__ == "__main__":
    main()
