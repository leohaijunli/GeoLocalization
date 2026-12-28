"""D5D-2 causal 6-axis attitude. One INS quaternion for initialization only."""
import argparse
import csv
import ctypes
from threading import Lock
import numpy as np
from scipy.spatial.transform import Rotation
from experiments import rc9d5c as base
from experiments.rc9d5c import HOME, CASE, OUT, load, save, NED_TO_ENU
from trailfix.core.filter import skew, exp

DATA = HOME / CASE
REF = HOME / 'long_assets' / f'ins-slice-{CASE}.csv'


def ground_bias(first_stamp, data=DATA):
    campaign = load(data/'inputs.json')['campaign']
    raw = HOME / campaign / 'imu.csv'
    with raw.open() as f:
        fields = next(csv.reader(f))
    cols = [fields.index(k) for k in ('timestamp','gyro.x','gyro.y','gyro.z','accel.x','accel.y','accel.z')]
    a = np.loadtxt(raw, delimiter=',', skiprows=1, usecols=cols, max_rows=24000)
    if len(a)!=24000 or a[-1,0]>=first_stamp or not np.all(np.diff(a[:,0])==5000):
        raise ValueError('Missing preflight interval')
    blocks = a[:,1:].reshape(12,2000,6).mean(axis=1)
    if (not np.isfinite(a).all() or np.ptp(blocks[:,:3],axis=0).max()>.001
            or np.ptp(blocks[:,3:],axis=0).max()>.08
            or abs(np.linalg.norm(blocks[:,3:].mean(0))-9.81)>.2):
        raise ValueError('Unstable preflight interval')
    return blocks[:,:3].mean(0)


class GravityESKF:
    """Left attitude error in ENU, gyro bias in body. SI units."""
    def __init__(self, rotation, noise):
        self.r = rotation.copy()
        self.bias = np.zeros(3)
        self.p = np.diag(np.deg2rad([.1, .1, 1., .01, .01, .01])**2)
        self.q = np.diag(np.repeat([noise['gyroscope_noise_density'],
                                   noise['gyroscope_random_walk']], 3)**2)
        self.window = []
        self.updates = 0

    def step(self, gyro, accel, dt):
        self.window.append((self.r @ accel, np.linalg.norm(gyro)))
        f = np.eye(6)
        f[:3, 3:] = -self.r * dt
        self.p = f @ self.p @ f.T + self.q * dt
        self.r = self.r @ exp((gyro - self.bias)*dt)
        if len(self.window) == 50:
            a = np.mean([v for v, _ in self.window], axis=0)
            rate = np.mean([w for _, w in self.window])
            self.window.clear()
            self.correct(a, rate)
        return self.r

    def correct(self, a, rate):
        # Under a small left correction d, measured R*f = up + up x d.
        vertical = abs(a[2]-9.81)
        horizontal = np.linalg.norm(a[:2])
        if vertical > .45 or horizontal > .5 or rate > .18:
            return
        h = np.zeros((2, 6))
        h[:, :3] = skew([0., 0., 9.81])[:2]
        v = np.eye(2) * (.15**2 + vertical**2 + horizontal**2 + (2*rate)**2)
        k = np.linalg.solve(h @ self.p @ h.T + v, h @ self.p).T
        k[2] = 0.  # gravity provides no heading observation
        dx = k @ a[:2]
        self.r = exp(dx[:3]) @ self.r
        self.bias += dx[3:]
        j = np.eye(6) - k @ h
        reset = np.eye(6)
        reset[:3,:3] += .5*skew(dx[:3])
        self.p = reset @ (j @ self.p @ j.T + k @ v @ k.T) @ reset.T
        self.updates += 1


class Madgwick:
    """Six-axis IMU equations from https://ahrs.readthedocs.io/en/latest/filters/madgwick.html.
    Body to ENU, specific force points up at rest. Internal quaternion wxyz.
    """
    def __init__(self, rotation, beta=.033):
        if not np.isfinite(beta) or beta <= 0:
            raise ValueError('Positive Madgwick gain required')
        self.beta = beta
        self.q = np.roll(Rotation.from_matrix(rotation).as_quat(), 1)
        self.updates = 0

    def step(self, gyro, accel, dt):
        w,x,y,z = self.q
        i,j,k = gyro
        dq = .5*np.array([-x*i-y*j-z*k, w*i+y*k-z*j, w*j+z*i-x*k, w*k+x*j-y*i])
        norm = np.linalg.norm(accel)
        if norm > 1e-12:
            err = np.array([2*(x*z-w*y), 2*(w*x+y*z), 1-2*(x*x+y*y)]) - accel/norm
            jac = np.array([[-2*y,2*z,-2*w,2*x],[2*x,2*w,2*z,2*y],[0,-4*x,-4*y,0]])
            gradient = jac.T @ err
            length = np.linalg.norm(gradient)
            if length > 1e-12:
                dq -= self.beta * gradient/length
                self.updates += 1
        self.q += dt*dq
        self.q /= np.linalg.norm(self.q)
        return Rotation.from_quat(np.roll(self.q,-1)).as_matrix()


class JohnsonMadgwick:
    """Blake Johnson's C imu_filter with an explicit, per-instance state."""
    lock = Lock()  # upstream q_est and the configured gain are shared

    def __init__(self, rotation, beta):
        if not np.isfinite(beta) or beta <= 0:
            raise ValueError('Positive Madgwick gain required')
        self.beta = beta
        self.q = (ctypes.c_float*4)(*np.roll(Rotation.from_matrix(rotation).as_quat(),1))
        dll = ctypes.CDLL(str((OUT/'native'/'madgwick_ltc.dll').resolve()))
        self.update = dll.ltc_update
        self.update.argtypes = [ctypes.POINTER(ctypes.c_float)]+[ctypes.c_float]*7
        self.update.restype = ctypes.c_int
        self.updates = 0

    def step(self, gyro, accel, dt):
        if dt != .005:
            raise ValueError('C build requires 200 Hz')
        with self.lock:
            ok = self.update(self.q,self.beta,*accel,*gyro)
        if not ok:
            raise FloatingPointError('Invalid C quaternion, check acceleration and gradient norms')
        self.updates += 1
        return Rotation.from_quat(np.roll(self.q,-1)).as_matrix()


class VQF6:
    def __init__(self, rotation):
        from vqf import PyVQF
        self.filter = PyVQF(.005)
        state = self.filter.state
        state['gyrQuat'] = np.roll(Rotation.from_matrix(rotation).as_quat(), 1)
        self.filter.state = state
        np.testing.assert_allclose(self.matrix(), rotation, atol=1e-8)

    def matrix(self):
        return Rotation.from_quat(np.roll(self.filter.getQuat6D(), -1)).as_matrix()

    def step(self, gyro, accel, dt):
        self.filter.update(gyro, accel)
        return self.matrix()


class ImuAttitude:
    def __init__(self, engine='johnson', preflight=True, beta=.005, *, case=CASE):
        self.data = HOME/case
        self.ref = HOME/'long_assets'/f'ins-slice-{case}.csv'
        self.bc = np.array(load(self.data/'extrinsics.json')['T_bc'])[:3,:3]
        imu = np.loadtxt(self.data/'imu.csv', delimiter=',', skiprows=1)
        self.times = imu[:,0].astype(np.int64)
        if not np.isfinite(imu).all() or not np.all(np.diff(self.times)==5000):
            raise ValueError('Expected complete 200 Hz LTC IMU')
        with self.ref.open() as f:
            first = next(csv.DictReader(f))
        if int(first['timestamp']) != self.times[0]:
            raise ValueError('Initial orientation must coincide with first IMU sample')
        r0 = NED_TO_ENU @ Rotation.from_quat([float(first['quat.'+i]) for i in 'xyzw']).as_matrix()
        self.filter = {'madgwick':lambda: Madgwick(r0,beta),
                       'johnson':lambda: JohnsonMadgwick(r0,beta),
                       'eskf':lambda: GravityESKF(r0,load(self.data/'imu_noise.json')),
                       'vqf':lambda: VQF6(r0)}[engine]()
        b0 = ground_bias(self.times[0],self.data) if preflight else np.zeros(3)
        print('Preflight bias rad/s', b0)
        if preflight and engine=='eskf':
            self.filter.p[3:,3:] = np.eye(3)*np.deg2rad(.08)**2
        self.rot = [r0]
        self.omega = []
        for row in imu[:-1]:
            gyro = row[1:4] - b0
            self.omega.append(gyro - getattr(self.filter, 'bias', 0.))
            self.rot.append(self.filter.step(gyro, row[4:], .005))
        self.rot = np.array(self.rot)

    def body(self, stamp):
        if not self.times[0] <= stamp <= self.times[-1]:
            raise ValueError('Time outside IMU coverage')
        i = self.times.searchsorted(stamp, side='right') - 1
        dt = (stamp-self.times[i])*1e-6
        return self.rot[i] if not dt else self.rot[i] @ exp(self.omega[i]*dt)


def score(att, folder):
    ref = base.Attitude(att.ref, load(att.data/'extrinsics.json'))
    frames = load(att.data/'inputs.json')['camera']['frames']
    t0 = frames[0]['timestamp_us']
    seconds = len(frames)-1
    stamps = t0 + np.arange(seconds*200+1)*5000
    pred = Rotation.from_matrix(NED_TO_ENU.T @ np.array([att.body(t) for t in stamps]))
    truth = ref.interp(stamps-ref.first)
    e = (pred.as_euler('xyz', degrees=True)-truth.as_euler('xyz', degrees=True)+180)%360-180
    np.savetxt(folder/'attitude_errors.csv', np.column_stack((stamps,e)), delimiter=',',
               header='timestamp_us,roll_deg,pitch_deg,yaw_deg', comments='', fmt=['%d']+['%.9f']*3)
    rows = []
    for name, a in zip(('roll','pitch','yaw'),e.T):
        rows.append(dict(axis=name, rmse_deg=np.sqrt(np.mean(a*a)), p95_deg=np.percentile(abs(a),95),
                         max_deg=max(abs(a)), end_deg=a[-1], net_change_deg_min=(a[-1]-a[0])*60/seconds,
                         gravity_updates=getattr(att.filter,'updates',None)))
        print(rows[-1])
    save('attitude_stats.csv',rows,folder)


def name(engine, beta=.005):
    if engine in ('madgwick','johnson'):
        return 'd5d_'+engine+'_'+str(float(beta)).replace('.','p')
    return 'd5d2' if engine=='eskf' else 'd5d_vqf'


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine',choices=['eskf','vqf','madgwick','johnson'],default='johnson')
    parser.add_argument('--beta',type=float,default=.005)
    parser.add_argument('--cache-replay',action='store_true')
    parser.add_argument('--zero-init',action='store_true')
    args = parser.parse_args()
    mode = name(args.engine,args.beta)
    if not args.zero_init:
        mode += '_ground'
    att = ImuAttitude(args.engine, not args.zero_init,args.beta)
    (OUT/mode).mkdir(parents=True,exist_ok=True)
    score(att, OUT/mode)
    if args.cache_replay:
        from experiments.rc9_readonly import offline
        with offline():
            base.run(att, mode)
