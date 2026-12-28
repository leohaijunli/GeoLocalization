"""MIT Båtvik CSV convention, see mit-acl/Batvik-seasonal-dataset-loader."""
import csv
from functools import cached_property

import numpy as np
from pyproj import Transformer
from scipy.spatial.transform import Rotation

from trailfix.datasets.sequence import Sequence, MapStore


def table(path, clock, *, allow_equal=False):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    stamps = np.array([round(float(r[clock])*1e6) for r in rows], dtype=np.int64)
    if not len(rows) or (np.diff(stamps) < (0 if allow_equal else 1)).any():
        raise ValueError(f"Invalid timeline {path}")
    return stamps, rows


def align_bgc(host, ticks):
    """Unwrap 16-bit milliseconds and fit one offline clock, without GPS."""
    ticks = np.asarray(ticks, dtype=float)*1000
    if (len(ticks)<2 or len(ticks)!=len(host) or not np.isfinite(ticks).all()
            or not np.allclose(ticks,np.rint(ticks),rtol=0,atol=.001)
            or ticks.min()<0 or ticks.max()>=65536 or (np.diff(host)<0).any()):
        raise ValueError("Invalid BGC clock")
    step = np.diff(np.rint(ticks).astype(np.int64))
    wraps = step < -32768
    step[wraps] += 65536
    if (step<=0).any() or (step>32768).any() or (np.diff(host)>32768000).any():
        raise ValueError("Ambiguous BGC time discontinuity")
    elapsed = np.r_[0,step.cumsum()]*1000
    rate,offset = np.polyfit(elapsed,host-host[0],1)
    if not .99<=rate<=1.01:
        raise ValueError("Unreliable BGC clock fit")
    aligned = host[0]+np.rint(elapsed*rate+offset).astype(np.int64)
    info = dict(clock="bgc_offline_affine", wraps=int(wraps.sum()),
                host_duplicates=int((np.diff(host)==0).sum()), rate=float(rate),
                host_residual_p95_us=float(np.percentile(abs(host-aligned),95)),
                device_max_gap_us=int(step.max()*1000))
    return aligned, info


def channels(rows, names):
    x = np.array([[float(r[k]) for k in names] for r in rows])
    if not np.isfinite(x).all():
        raise ValueError("Non-finite telemetry")
    return x


class Batvik(Sequence):
    def __init__(self, root, ortho, dem):
        self.root = root.resolve()
        times, rows = table(root/"camera/image_timestamps.csv", "timestamp [s]")
        images = []
        for row in rows:
            name = row["filename"]
            paths = {(base/name).resolve() for base in (root/"camera", root/"camera/images", root)}
            found = [p for p in paths if p.is_relative_to(self.root) and p.is_file()]
            if len(found) != 1:
                raise ValueError(f"Missing or ambiguous camera image {name}")
            images.append(found[0])
        frames = [dict(frame=i, timestamp_us=int(t), forest_fraction=None) for i,t in enumerate(times)]
        camera = dict(width=960, height=540,
                      K=[[782.215325118697, 0., 498.33643785710705],
                         [0., 777.15751271533485, 280.9999085826019], [0., 0., 1.]],
                      dist=[-0.10381091174304308, 0.06234361571694061,
                            0.00280555268843055, -0.0011575804154380536, 0.])
        super().__init__("batvik", camera, frames, images,
                         MapStore(ortho, dem, expected_crs="EPSG:3067"), "DEM")

    @cached_property
    def telemetry(self):
        host,rows = table(self.root/"gimbal/realtime_data_custom.csv", "ts [s]",allow_equal=True)
        key = "bgcTimestamp [s]"
        if key in rows[0]:
            stamps,info = align_bgc(host,[r[key] for r in rows])
            return stamps,rows,info
        if (np.diff(host)<=0).any():
            raise ValueError("Repeated host timestamps without BGC clock")
        return host,rows,dict(clock="host",rate=1.)

    @cached_property
    def gimbal(self):
        return self.telemetry[:2]

    @property
    def clock_info(self):
        return self.telemetry[2]

    @cached_property
    def angles(self):
        values = channels(self.gimbal[1], [f"statorRotorAngle{k} [deg]" for k in ("Yaw","Pitch","Roll")])
        return np.unwrap(np.deg2rad(values * [-1, 1, 1]), axis=0)

    def rotation_at(self, stamp_us):
        t = self.gimbal[0]
        if not t[0] <= stamp_us <= t[-1]:
            raise ValueError("No gimbal coverage at camera exposure")
        ypr = [np.interp(stamp_us, t, a) for a in self.angles.T]
        return Rotation.from_euler("ZYX", ypr).as_matrix() @ np.array([[0,0,1],[-1,0,0],[0,-1,0]])

    def gimbal_imu(self):
        """Sensor axes only. Not the vehicle IMU expected by the RC5 filter."""
        t, rows = self.gimbal
        gyro = channels(rows, [f"gyro{a} [deg/s]" for a in "XYZ"])
        acc = channels(rows, [f"acc{a} [m/s^2]" for a in "XYZ"])
        return t, np.deg2rad(gyro), acc


def reference_xy(root, stamps):
    """Scoring only. No endpoint extrapolation."""
    t, rows = table(root/"mavlink/AHRS3.csv", "timestamp [s]")
    if min(stamps) < t[0] or max(stamps) > t[-1]:
        raise ValueError("GPS does not bracket predictions")
    ll = channels(rows, ["lng", "lat"]) / 1e7
    xy = Transformer.from_crs(4326, 3067, always_xy=True).transform(*ll.T, errcheck=True)
    return np.column_stack([np.interp(stamps, t, x) for x in xy])
