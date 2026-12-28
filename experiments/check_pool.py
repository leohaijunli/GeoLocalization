from experiments.probe_rotations import *
from trailfix.core.matcher import _solve_pnp_attempt
for row,tiles,surf,cam,bounds in probe(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])):
    src,dst=merge_correspondences(sum(tiles,[]),px_bin=4)
    k=np.array(cam['K'])
    uv=cv2.undistortPoints(src.reshape(-1,1,2),k,np.array(cam['dist']),P=k).reshape(-1,2)
    norm=(dst-dst.mean(0))*[1,-1]
    for radius in [16,24,32]:
        A,idx=cv2.estimateAffinePartial2D(norm,uv,ransacReprojThreshold=radius,maxIters=10000,confidence=.999)
        mask=idx.ravel().astype(bool)
        a=_solve_pnp_attempt(src[mask],dst[mask],surf,cam,bounds,6,min_inlier_ratio=0,min_hull=0,min_cells=1,max_median_px=8,enforce_geometry_gate=False,compute_info=True)
        print(row['frame'],radius,int(mask.sum()),a.count,a.reason,round(a.hull_fraction,2),a.centre_in,round(a.median_px,2),np.round(a.pose.easting_northing_height,1) if a.pose else '',flush=True)
