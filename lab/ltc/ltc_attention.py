"""Causal attention over independent visual hypotheses, without learned weights."""
import numpy as np
from scipy.special import softmax
from scipy.stats import chi2
from trailfix.core.filter import log_so3, preintegrate
from trailfix.core.matcher import horizontal_covariance

ROTATION_GATE = float(chi2.ppf(.99,3))


def key(pose):
    """Camera rotation and its marginal covariance in the local tangent frame."""
    info = pose.get("info_6x6")
    if info is None:
        return None
    info = np.asarray(info,float)
    if info.shape != (6,6) or not np.isfinite(info).all():
        return None
    try:
        L = np.linalg.cholesky((info+info.T)*.5)
        B = np.linalg.solve(L,np.eye(6)[:,3:])
    except np.linalg.LinAlgError:
        return None
    return np.asarray(pose["r_world_camera"]),B.T@B


def quality(p):
    return p["inliers"]*p["hull_fraction"]/max(p["median_px"]**2,1.)


class GeometricAttention:
    def __init__(self,imu,ext,noise,horizon,ambiguous_only=False):
        self.ambiguous_only = ambiguous_only
        self.imu,self.mount = imu,ext[:3,:3]
        self.q = noise[6:9,6:9]
        self.horizon = horizon
        self.history = []

    def update(self,row,t,prior,gate):
        self.history = [(s,p,k) for s,p,k in self.history if 0<t-s<=self.horizon]
        current = row.get("camera_pose")
        candidates = row.get("candidates") or []
        # Only independent strict poses can enter memory. Never recycle an attention winner.
        if (len(candidates)<=1 or row.get("anchor") in ("single","joint_improved")
                or (self.ambiguous_only and row.get("status")!="ambiguous")):
            if current and current.get("geometry_ok") and current.get("acceptance_mode")=="strict":
                k = key(current)
                if k is not None:
                    self.history.append((t,current,k))
            return
        if len(self.history)<2 or prior is None or prior.cov_3x3 is None or gate is None:
            return
        predictions = []
        for s,p,(R,C) in self.history:
            _,_,dr = preintegrate(self.imu,np.eye(3),s,t)
            D = self.mount.T@dr@self.mount
            predictions.append((R@D,D.T@C@D+(t-s)*self.q,quality(p)))
        # Camera covariance conditional on a single match can be optimistic.
        # Include dispersion of the independently propagated history rotations.
        if self.ambiguous_only:
            angles = np.array([log_so3(predictions[0][0].T@r) for r,_,_ in predictions])
            scatter = np.cov(angles.T)
            predictions = [(r,c+scatter,q) for r,c,q in predictions]
        logits = []
        weights = []
        for candidate in candidates:
            k = key(candidate)
            H = horizontal_covariance(candidate.get("info_6x6")) if k else None
            if H is None:
                return
            R,C = k
            d = np.asarray(candidate["enu_m"])[:2]-prior.position_m[:2]
            dist = float(d@np.linalg.solve(H+prior.cov_3x3[:2,:2],d))
            errors = []
            for r,c,_ in predictions:
                rot = log_so3(r.T@R)
                errors.append(float(rot@np.linalg.solve(C+c,rot)))
            errors = np.array(errors)
            allowed = errors<=ROTATION_GATE
            if dist>gate or allowed.sum()<2:
                logits.append(-np.inf)
                weights.append([])
                continue
            q = np.array([p[2] for p in predictions])
            w = softmax(np.where(allowed,np.log(np.maximum(q,1e-12))-.5*errors,-np.inf))
            weights.append(w.tolist())
            logits.append(np.log(max(quality(candidate),1e-12))-.5*(dist+w@errors))
        audit = row["attention"] = dict(reason="abstain",times=[h[0] for h in self.history],weights=weights)
        if not np.isfinite(logits).any():
            return
        prob = softmax(logits)
        audit["probability"] = prob.tolist()
        i = int(np.argmax(prob))
        if prob[i]<=.5:
            return
        # Submit the original current observation once. Do not add precision from the history.
        p = candidates[i]
        row.update(candidates=[p],camera_pose=p,status="visual_fix" if p["geometry_ok"] else "partial_geometry_fix")
        audit.update(reason="selected",index=i)


class VelocityAttention:
    """Combine overlapping DSM flow tracks as one conservative velocity observation."""
    def __init__(self,surface,camera,window):
        from trailfix.core.dsm_vo import DsmVoBridge
        self.bridge = DsmVoBridge(surface,camera["K"],camera["dist"])
        self.window = window
        self.frames = []

    def observe(self,t,gray,position,rotation,velocity,covariance,coasting):
        from trailfix.core.filter import VEL_HARD_NIS
        self.frames = [f for f in self.frames if 0<t-f[0]<=self.window]
        evidence = []
        if coasting:
            for stamp,image,p,r in reversed(self.frames):
                dt = t-stamp
                est = self.bridge.estimate(image,gray,p,r,rotation,dt)
                if not est.valid or est.delta_pos_world is None or est.cov_vel is None:
                    continue
                # Correct the interval mean for inertial acceleration and camera lever arm.
                bias = (est.delta_pos_world-(position-p))/dt
                cov = est.cov_vel
                nis = float(bias@np.linalg.solve(covariance+cov,bias))
                if not np.isfinite(nis) or nis>VEL_HARD_NIS:
                    continue
                score = np.log(est.inliers/max(est.total_tracked,1))-.5*(nis+np.linalg.slogdet(cov)[1])
                evidence.append((stamp,bias,cov,score))
        self.frames.append((t,gray,position.copy(),rotation.copy()))
        if not evidence:
            return None,dict(reason="no_flow" if coasting else "tracking")
        # A lone track would have unit softmax mass regardless of quality.
        # Require pairwise agreement, not just agreement with the IMU.
        if len(evidence)<2:
            return None,dict(reason="single_track")
        for i,(_,a,C,_) in enumerate(evidence):
            for _,b,D,_ in evidence[i+1:]:
                if (a-b)@np.linalg.solve(C+D,a-b)>ROTATION_GATE:
                    return None,dict(reason="flow_conflict")
        weights = softmax([e[3] for e in evidence])
        bias = sum(w*e[1] for w,e in zip(weights,evidence))
        # Tracks share the query image. Mixture covariance avoids treating them as independent.
        cov = sum(w*(e[2]+np.outer(e[1]-bias,e[1]-bias)) for w,e in zip(weights,evidence))
        return (velocity+bias,cov),dict(reason="velocity",times=[e[0] for e in evidence],
                                       weights=weights.tolist())
