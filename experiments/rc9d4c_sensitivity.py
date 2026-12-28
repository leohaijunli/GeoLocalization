"""Offline first-frame sensitivity. No INS trajectory is given to the estimator."""
from copy import deepcopy
import cv2
import numpy as np
from experiments.rc9d3 import HOME,CASE,load,OUT,BASE,tr,save,matcher
from experiments.rc9d4c_attitude import fix_position, initial_attitude, exp, log_so3


def inputs():
    data=HOME/CASE
    cfg=load(data/'map.json')
    bounds=tuple(cfg['bounds_m'])
    cam=load(data/'camera.json')
    surface=tr.g.MapStore(data/'ortho.tif',data/'dsm.tif',expected_crs=tr.g.MAP_CRS,
        expected_bounds=bounds,expected_ortho_sha256=cfg['ortho']['sha256'],
        expected_dsm_sha256=cfg['dsm']['sha256']).load_surface()
    obs=next(o for o in load(OUT/'observations.json') if o['key']=='map_0')
    with np.load(OUT/'correspondences.npz') as bank:
        a=bank['map_0']
    fit=matcher._solve_pnp_attempt(a[:,:2],a[:,2:],surface,cam,bounds,*obs['args'],**obs['kw'])
    pose=tr.g.fv._pose_dict(fit.pose)
    stamps=np.array([r['timestamp_us'] for r in load(BASE)['rows'][:2]])
    ref,offset=initial_attitude(stamps[0])
    return pose,a,surface,cam,ref,offset,stamps


def main():
    pose,a,surface,cam,ref,offset,stamps=inputs()
    # Move along the actual angular discrepancy, no invented image data.
    delta=log_so3(ref.T@pose['r_world_camera'])
    results=[]
    for fraction in (0,.1,.25,.5,.75,1.):
        q=deepcopy(pose)
        info=fix_position(q,a[:,:2],a[:,2:],surface,cam,ref@exp(delta*fraction))
        results.append(dict(fraction=fraction,angle_error_deg=np.degrees(np.linalg.norm(delta))*fraction,
                            position=q['enu_m'],**info))
    text=(HOME/'long_assets'/f'ins-slice-{CASE}.csv').read_text('ascii')
    ext=np.array(load(HOME/CASE/'extrinsics.json')['T_bc'])
    pos,_,rot,_=tr.reference_at_keyframes(text,stamps,ext,tr.height_transform(tr.OLD/tr.GEOID_NAME))
    np.testing.assert_allclose(ref,rot[0],atol=1e-9)
    for r in results:
        e=np.array(r.pop('position'))-pos[0]
        r.update(e_m=e[0],n_m=e[1],u_m=e[2],error_m=np.linalg.norm(e))
        print(r['angle_error_deg'],r['median_px'],r['error_m'])
    save('d4c_first_sensitivity.csv',results,OUT)


if __name__=='__main__':
    main()
