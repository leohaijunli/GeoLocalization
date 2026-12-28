"""Post-hoc coordinate checks. Never feed reference positions into search."""
import json
import cv2
import numpy as np
import rasterio
from batvik.scale import ROOT, FLIGHT, OUT, save
from batvik.dataset import Batvik,reference_xy
from trailfix.core.matcher import _solve_pnp_attempt, source_pixels


def diagnose():
    seq=Batvik(FLIGHT,ROOT/'maps/K4224H.jp2',ROOT/'maps/K4224H.tif')
    surface=seq.maps.load_surface()
    pred=json.loads((ROOT/'early_visual.json').read_bytes())
    bounds=pred['bounds']
    rows=pred['rows']
    truth=reference_xy(FLIGHT,[r['timestamp_us'] for r in rows])
    checks=[]
    with rasterio.open(seq.maps.ortho_path) as src:
        tr=src.window_transform(src.window(*bounds))
        for row,center in zip(rows,truth):
            # Construct an independent 0.5 m pixel grid from the known tile bounds.
            u,v=np.meshgrid(np.arange(-90,91,10),np.arange(-48,49,8))
            u=u.ravel()+int((center[0]-bounds[0])*2)
            v=v.ravel()+int((bounds[3]-center[1])*2)
            world=np.column_stack((bounds[0]+(u+.5)/2,bounds[3]-(v+.5)/2))
            mapped=np.column_stack(tr*(u+.5,v+.5))
            z,valid=surface.heights(world)
            world,mapped,z=world[valid],mapped[valid],z[valid]
            C=np.r_[center,100.+np.median(z)]
            obj=np.column_stack((world,z))-C
            image=cv2.projectPoints(obj,np.array([np.pi,0.,0.]),np.zeros(3),
                np.array(seq.camera['K']),np.array(seq.camera['dist']))[0].reshape(-1,2)
            fit=_solve_pnp_attempt(image,mapped,surface,seq.camera,bounds,20)
            rot_err=[]
            for k in range(4):
                xy=image.copy()
                h,w=540,960
                for _ in range(k):
                    xy=np.column_stack((xy[:,1],w-1-xy[:,0]))
                    h,w=w,h
                grid=np.array([640,352] if k%2==0 else [352,640])
                back=source_pixels((xy+.5)*grid/[w,h]-.5,(540,960),grid,k)
                rot_err.append(float(np.max(abs(back-image))))
            checks.append(dict(frame=row['frame'],valid=int(valid.sum()),points=len(valid),
                pixel_map_err_m=float(np.max(abs(mapped-world))),rot_err_px=max(rot_err),
                reason=fit.reason,err3d_m=None if fit.pose is None else float(
                    np.linalg.norm(fit.pose.easting_northing_height-C))))
    print(checks)
    save(OUT/'coordinate_check.json',checks)


if __name__=='__main__':
    diagnose()
