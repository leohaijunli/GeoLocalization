"""Compare frozen LTC camera fixes with causal IMU propagation in the forest."""

from argparse import ArgumentParser
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import scipy
from scipy.spatial.transform import Rotation

from .ltc_forest_cases import MAP_CRS, ORIGINAL, case_for
from .ltc_forest_inputs import IMU_AXES
from lab.uav_visloc_check import fingerprint, write_json


ORIGIN = np.array([*ORIGINAL.bounds[:2], 0.])  # Map origin, not a target position.
GRAVITY = np.array([0., 0., -9.81])
POSITION_STD = np.array([3., 3., 6.])
ANGLE_STD = math.radians(2)
INIT_DISTANCE_S = 3.1
MAX_COAST_S = 5.01
MAX_NIS = 22.458  # Chi-square quantile 0.999, 6 degrees of freedom.
H_POSE = np.zeros((6, 15))
H_POSE[:3, :3] = H_POSE[3:, 6:9] = np.eye(3)
R_POSE = np.diag(np.r_[POSITION_STD, [ANGLE_STD]*3]**2)


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def exp(v):
    return Rotation.from_rotvec(v).as_matrix()


@dataclass
class Fix:
    t: float
    p: np.ndarray
    r: np.ndarray


@dataclass
class IMU:
    t: np.ndarray
    axes: np.ndarray

    def intervals(self, start, stop):
        if not self.t[0] <= start < stop <= self.t[-1]:
            raise ValueError("IMU does not bracket visual timestamps")
        left, right = self.t.searchsorted(start, side="right"), self.t.searchsorted(stop)
        t = np.r_[start, self.t[left:right], stop]
        # Zero-order hold: no IMU measurement after the output timestamp is used.
        for step, value in zip(np.diff(t), self.axes[left-1:right]):
            yield step, value[:3], value[3:]


def load_imu(path, origin_us):
    with path.open(encoding="ascii", newline="") as f:
        table = csv.DictReader(f)
        if table.fieldnames != ["timestamp", *IMU_AXES]:
            raise ValueError("Expected only synchronized gyro and accelerometer channels")
        t, axes = [], []
        for row in table:
            t.append((int(row["timestamp"]) - origin_us) * 1e-6)
            axes.append([float(row[key]) for key in IMU_AXES])
    dt, axes = np.diff(t), np.asarray(axes)
    if not len(dt) or (dt <= 0).any() or dt.max() > .010001 or not np.isfinite(axes).all():
        raise ValueError("Invalid IMU samples or missing IMU timestamps")
    return IMU(np.asarray(t), axes)


def imu_noise(spec):
    keys = ("accelerometer_noise_density", "gyroscope_noise_density",
            "accelerometer_random_walk", "gyroscope_random_walk")
    values = np.array([spec[key] for key in keys])
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Expected positive IMU noise parameters")
    return np.diag(np.r_[[0.]*3, np.repeat(values**2, 3)])


def body_fix(pose, t, t_bc, origin):
    r = np.asarray(pose["r_world_camera"]) @ t_bc[:3, :3].T
    camera = np.asarray(pose["enu_m"]) - origin
    return Fix(t, camera - r @ t_bc[:3, 3], r)


class Filter:
    """Inertial nominal state plus right-perturbation attitude error covariance."""

    def __init__(self, fix, velocity):
        self.t, self.last = fix.t, fix.t
        self.p, self.v, self.r = fix.p.copy(), velocity.copy(), fix.r.copy()
        self.ba, self.bg = np.zeros(3), np.zeros(3)
        std = np.r_[POSITION_STD, [5.]*3, [ANGLE_STD]*3, [.15]*3, [.005]*3]
        self.cov = np.diag(std**2)

    def predict(self, imu, stop, noise):
        eye = np.eye(15)
        for dt, gyro, accel in imu.intervals(self.t, stop):
            w, f = gyro - self.bg, accel - self.ba
            mid = self.r @ exp(w * (dt * .5))
            a = mid @ f + GRAVITY
            self.p += self.v*dt + a*(.5*dt**2)
            self.v += a*dt
            self.r = self.r @ exp(w*dt)
            jac = np.zeros((15, 15))
            jac[:3, 3:6] = np.eye(3)
            jac[3:6, 6:9], jac[3:6, 9:12] = -mid @ skew(f), -mid
            jac[6:9, 6:9], jac[6:9, 12:15] = -skew(w), -np.eye(3)
            small = jac * dt
            a_discrete = eye + small + .5 * (small @ small)
            # Sensor densities are isotropic, so rotating accelerometer noise leaves its covariance unchanged.
            self.cov = a_discrete @ self.cov @ a_discrete.T + noise * dt
        self.t = stop

    def correct(self, fix):
        residual = np.r_[fix.p - self.p, Rotation.from_matrix(self.r.T @ fix.r).as_rotvec()]
        cov_observation = H_POSE @ self.cov @ H_POSE.T + R_POSE
        weighted = np.linalg.solve(cov_observation, residual)
        nis = float(residual @ weighted)
        if nis > MAX_NIS:
            return False, nis
        gain = np.linalg.solve(cov_observation, H_POSE @ self.cov).T
        dx = gain @ residual
        self.p += dx[:3]
        self.v += dx[3:6]
        self.r = self.r @ exp(dx[6:9])
        self.ba += dx[9:12]
        self.bg += dx[12:15]
        j = np.eye(15) - gain @ H_POSE
        reset = np.eye(15)
        reset[6:9, 6:9] -= .5 * skew(dx[6:9])
        self.cov = reset @ (j @ self.cov @ j.T + gain @ R_POSE @ gain.T) @ reset.T
        self.cov = .5 * (self.cov + self.cov.T)
        self.last = fix.t
        return True, nis


def output_position(p, origin):
    return (p[:2] + origin[:2]).tolist() if p is not None else None


def replay(visual, imu, noise, t_bc, blackout=None, origin=ORIGIN, *, camera_rotations=None):
    t0 = visual[0]["timestamp_us"]
    seed = state = None
    cv_last = cv_velocity = None
    rows = []
    for row in visual:
        frame, stamp = row["frame"], row["timestamp_us"]
        t = (stamp - t0)*1e-6
        hidden = blackout is not None and blackout[0] <= frame <= blackout[1]
        pose = row["camera_pose"] if not hidden else None
        fix = body_fix(pose, t, t_bc, origin) if pose is not None else None
        cv_p = cv_age = None
        if fix is not None:
            if cv_last is not None and fix.t - cv_last.t <= INIT_DISTANCE_S:
                cv_velocity = (fix.p - cv_last.p) / (t - cv_last.t)
            else:
                cv_velocity = None
            cv_last = fix
            cv_p, cv_age = fix.p, 0.
        elif cv_last is not None and cv_velocity is not None and t-cv_last.t <= MAX_COAST_S:
            cv_age = t - cv_last.t
            cv_p = cv_last.p + cv_velocity * cv_age

        if state is not None and t - state.last > MAX_COAST_S:
            state = seed = None
        nis = None
        status, p, age = "no_position", None, None
        if state is not None:
            state.predict(imu, t, noise)
            accepted = False
            if fix is not None:
                accepted, nis = state.correct(fix)
            status, p, age = ("vision_imu" if accepted else "imu_only"), state.p, t - state.last
        elif fix is not None:
            if seed is not None and t-seed.t <= INIT_DISTANCE_S:
                velocity = (fix.p - seed.p) / (t - seed.t)
                state = Filter(fix, velocity)
                status = "initialized"
            else:
                status = "visual_seed"
            seed = fix
            p, age = fix.p, 0.

        rows.append({
            "frame": frame, "timestamp_us": stamp, "t_s": t,
            "cov_forest": row["cov_forest"], "map_match_status": row["status"], "visual_withheld": hidden,
            "visual_en_m": output_position(fix.p if fix is not None else None, origin),
            "vision_imu_en_m": output_position(p, origin), "fusion_status": status, "imu_age_s": age,
            "constant_velocity_en_m": output_position(cv_p, origin), "constant_velocity_age_s": cv_age,
            "visual_innovation_nis": nis,
        })
        if camera_rotations is not None:
            # Display-only attitude at the camera timestamp, including inertial coast.
            rotation = None if p is None else (state.r if state is not None else fix.r) @ t_bc[:3, :3]
            camera_rotations.append(rotation)
    return rows


def fuse(data, visual, expected_sha256, out):
    if out.exists():
        raise FileExistsError(out)
    if fingerprint(visual) != expected_sha256.lower():
        raise ValueError("Frozen visual estimate hash mismatch")
    obs = json.loads(visual.read_bytes())
    in_path = data / "inputs.json"
    if obs["schema"] != "ltc-forest-visual-v1" or fingerprint(in_path) != obs["inputs_sha256"]:
        raise ValueError("Wrong visual observation file for these LTC inputs")
    manifest = json.loads(in_path.read_bytes())
    case = case_for(manifest)
    if case_for(obs) != case:
        raise ValueError("Vision and IMU refer to different forest cases")
    case.validate_timeline(obs["rows"])
    ids = [(r["frame"], r["timestamp_us"]) for r in manifest["camera"]["frames"]]
    if [(r["frame"], r["timestamp_us"]) for r in obs["rows"]] != ids:
        raise ValueError("Visual timeline differs from the frozen camera inputs")

    def checked(name, digest):
        path = data / name
        if fingerprint(path) != digest:
            raise ValueError(f"Unexpected {name} contents")
        return path

    imu_path = checked("imu.csv", manifest["imu"]["sha256"])
    specs = {k: json.loads(checked(k, manifest["calibrations"][k]["sha256"]).read_bytes())
             for k in ("extrinsics.json", "imu_noise.json")}
    t_bc = np.asarray(specs["extrinsics.json"]["T_bc"])
    t_cb = np.asarray(specs["extrinsics.json"]["T_cb"])
    if t_bc.shape != (4, 4) or not np.allclose(t_bc @ t_cb, np.eye(4), atol=1e-7):
        raise ValueError("Invalid body-camera calibration")
    imu = load_imu(imu_path, ids[0][1])
    origin = np.array([*case.bounds[:2], 0.])
    noise = imu_noise(specs["imu_noise.json"])
    main = replay(obs["rows"], imu, noise, t_bc, origin=origin)
    gap = replay(obs["rows"], imu, noise, t_bc, case.blackout, origin=origin)
    report = {
        "schema": "ltc-forest-trajectories-v1", "campaign": case.campaign, "horizontal_crs": MAP_CRS,
        **({} if case == ORIGINAL else {"case": case.name}),
        "frozen_visual": {"file": visual.name, "sha256": expected_sha256.lower()},
        "code_sha256": fingerprint(Path(__file__)), "imu_sha256": fingerprint(imu_path),
        "parameters": {"initial_pose_and_velocity": "two past/current map fixes only", "max_seed_sep_s": INIT_DISTANCE_S,
                       "max_coast_s": MAX_COAST_S, "position_std_m": POSITION_STD.tolist(),
                       "attitude_std_deg": math.degrees(ANGLE_STD), "max_innovation_nis": MAX_NIS,
                       "reference_ins_or_gnss_input": False, "imu_resampling": "causal zero-order hold",
                       "gravity_grid_enu_mps2": GRAVITY.tolist(),
                       "blackout_frames_inclusive": case.blackout, "scipy": scipy.__version__},
        "natural": main, "controlled_blackout": gap,
    }
    write_json(out, report)
    for key in ("natural", "controlled_blackout"):
        status = [r["fusion_status"] for r in report[key]]
        print(key, {s: status.count(s) for s in sorted(set(status))}, flush=True)
    print(f"Frozen trajectories: {out} sha256 {fingerprint(out)}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--visual", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    fuse(a.data, a.visual, a.expected_sha256, a.out)
