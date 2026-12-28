"""D4B. Use multiscale first-frame search only, then the D3 tracking loop."""
from unittest.mock import patch
import argparse
from experiments.rc9d4a import Startup,compare,solver,replay,OUT,CASE
from experiments.rc9_multiscale import multiscale,matcher,g


def run(handoff=False):
    window=Startup()
    window.name='d4b_cov' if handoff else 'd4b'
    window.handoff=handoff
    original=replay.Capture.visual_row

    def visual(self,frame,gray,refs,model,surface,cam,bounds,**kw):
        if self.count:
            return original(self,frame,gray,refs,model,surface,cam,bounds,**kw)
        before=model.hits+model.misses
        trials=multiscale(gray,self.image,self.affine,model,lambda:refs)
        if trials:
            a=trials[-1][1]
            fit=matcher._solve_pnp_attempt(a[:,:2],a[:,2:],surface,cam,bounds,kw['minimum_inliers'],
                min_inlier_ratio=.2,max_median_px=7.,min_hull=.06,min_cells=3,max_reproject_px=8.,
                allow_partial_geometry=True,enforce_geometry_gate=False,strict_partial_reference=True,
                min_pos_rank=kw['min_pos_rank'],max_obs_pos_sigma_m=50.,compute_info=True,
                dsm_sigma_m=kw['dsm_sigma_m'])
            if fit.pose is not None and fit.pose.geometry_ok:
                self.count+=1
                self.streak=1
                self.seeds[frame['frame']]=(a[:,:2],a[:,2:])
                window.first=dict(method='merged',pairs=len(a),inliers=int(fit.count),
                                  hull=float(fit.hull_fraction),cells=int(fit.grid_cells))
                print(window.first,flush=True)
                return dict(frame=frame['frame'],timestamp_us=frame['timestamp_us'],
                            camera_pose=g.fv._pose_dict(fit.pose),status='visual_fix',
                            pairs_evaluated=model.hits+model.misses-before)
        window.first=dict(method='baseline_fallback')
        extra=model.hits+model.misses-before
        row=original(self,frame,gray,refs,model,surface,cam,bounds,**kw)
        row['pairs_evaluated']+=extra
        return row
    with solver('lk_huber'),patch.object(replay.Capture,'visual_row',visual):
        replay.run(30,'fixed',65,'d1c',long_case=CASE,output_dir=OUT/window.name,window=window)
    compare(window.name)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--handoff',action='store_true')
    run(parser.parse_args().handoff)
