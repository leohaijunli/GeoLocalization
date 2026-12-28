"""Test statistical safeguards and LTC replay invariants; do not generate imagery."""
import unittest
import numpy as np
from experiments.rc9b import apply_velocity, velocity_residual
from trailfix.core.filter import RobustFilter,Fix


class TestRelative(unittest.TestCase):
    def test_innovation(self):
        state=RobustFilter(Fix(0.,np.zeros(3),np.eye(3)),np.zeros(3))
        state.t=.4
        result=apply_velocity(state,(np.array([.5,-.8,.2]),np.eye(3)*2,40))
        self.assertEqual(result['reason'],'accepted')
        self.assertEqual(state.last,0.)
        self.assertEqual(state.last_vo,.4)
        self.assertGreater(state.v[0],0.)
        self.assertLess(state.v[1],0.)
        self.assertTrue(np.linalg.eigvalsh(state.cov).min()>0)
        before=state.clone()
        rejected=apply_velocity(state,(np.ones(3)*100,np.eye(3),40))
        self.assertEqual(rejected['reason'],'innovation')
        np.testing.assert_array_equal(state.cov,before.cov)
        np.testing.assert_array_equal(state.v,before.v)

    def test_constrained_gain(self):
        state=RobustFilter(Fix(1.,np.zeros(3),np.eye(3)),np.ones(3))
        state.t=1.5
        state.cov[0,3]=state.cov[3,0]=1.
        prior=state.clone()
        result=apply_velocity(state,(np.ones(3),np.eye(3),31),velocity_only=True)
        self.assertEqual(result['reason'],'accepted')
        self.assertTrue(np.all(state.v>prior.v))
        self.assertEqual(state.last,1.)
        for key in ('p','r','ba','bg'):
            np.testing.assert_array_equal(getattr(state,key),getattr(prior,key))
        keep=np.r_[0:3,6:15]
        np.testing.assert_array_equal(state.cov[np.ix_(keep,keep)],prior.cov[np.ix_(keep,keep)])
        self.assertGreater(np.linalg.eigvalsh(state.cov).min(),0.)

    def test_short_input(self):
        for dt,reason in ((0,'gap'),(.25,'gap'),(.04,'few')):
            self.assertEqual(velocity_residual([],[],None,None,None,None,dt),(None,reason))

    def test_real_bearings(self):
        from experiments.rc9a2 import CASE,read,CACHE,source,g
        from experiments.rc9_capture import OUT
        from experiments.rc9_tracking import support
        if not (OUT/(CASE+'.npz')).exists():
            self.skipTest('No LTC keyframe bank')
        data=CACHE/CASE
        info=read(data/'map.json')
        cam=read(data/'camera.json')
        surface=g.MapStore(data/'ortho.tif',data/'dsm.tif',expected_crs=g.MAP_CRS,
            expected_bounds=tuple(info['bounds_m']),expected_ortho_sha256=info['ortho']['sha256'],
            expected_dsm_sha256=info['dsm']['sha256']).load_surface()
        pose=read(source(CASE))['jobs'][0]['visual']['camera_pose']
        pose['enu_m']=np.asarray(pose['enu_m'])
        pose['r_world_camera']=np.asarray(pose['r_world_camera'])
        with np.load(OUT/(CASE+'.npz')) as f:
            tracks=support(f['75100'],pose,surface,cam)
        # Same real frame twice: a prediction error must have the opposite residual.
        guess=dict(pose,enu_m=pose['enu_m']+np.array([.08,-.04,.02]))
        result,why=velocity_residual(tracks,tracks,pose,guess,surface,cam,.04)
        self.assertEqual(why,'candidate')
        np.testing.assert_allclose(result[0],[-2,1,-.5],atol=1.e-5)
        self.assertGreater(np.linalg.eigvalsh(result[1]).min(),0.)
