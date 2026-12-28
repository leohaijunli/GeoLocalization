"""Offline sensitivity check. INS attitude used for diagnosis only, never for navigation."""
import numpy as np
import cv2
from scipy.optimize import least_squares
from experiments.rc9d3 import HOME,CASE,load,OUT,BASE,tr,save,matcher


def main():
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
    p=np.array(fit.pose.easting_northing_height)
    R=fit.pose.r_world_camera
    z,valid=surface.heights(a[:,2:])
    xyz=np.column_stack((a[valid,2:],z))
    uv=a[valid,:2]
    def residual(pos,rot):
        rays=(xyz-pos)@rot
        return cv2.projectPoints(rays,np.zeros(3),np.zeros(3),np.array(cam['K']),np.array(cam['dist']))[0].reshape(-1,2)-uv
    mask=np.linalg.norm(residual(p,R),axis=1)<=8.
    assert mask.sum()==fit.count
    stamps=np.array([r['timestamp_us'] for r in load(BASE)['rows'][:2]])
    ins=(HOME/'long_assets'/f'ins-slice-{CASE}.csv').read_text('ascii')
    ext=np.array(load(data/'extrinsics.json')['T_bc'])
    pos,_,rots,_=tr.reference_at_keyframes(ins,stamps,ext,tr.height_transform(tr.OLD/tr.GEOID_NAME))
    stats=[]
    for mode,rot in [('pnp',R),('reference_attitude_only',rots[0])]:
        # Optimize translation alone with the same 47 inliers and starting centre.
        fit=least_squares(lambda d:residual(p+d,rot)[mask].ravel(),np.zeros(3))
        q=p+fit.x
        err=np.linalg.norm(residual(q,rot)[mask],axis=1)
        stats.append(dict(mode=mode,n=int(mask.sum()),original_error_m=np.linalg.norm(p-pos[0]),
            angle_deg=np.degrees(np.linalg.norm(cv2.Rodrigues(rot.T@rots[0])[0])),
            tilt_deg=np.degrees(np.arccos(np.clip(rot[:,2]@rots[0,:,2],-1,1))),
            error_m=np.linalg.norm(q-pos[0]),median_px=np.median(err),rms_px=np.sqrt(np.mean(err**2))))
    print(stats)
    save('first_attitude_diagnostic.csv',stats,OUT)


if __name__=='__main__':
    main()
