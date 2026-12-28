import unittest
import numpy as np
from trailfix.core.filter import Fix,IMU,RobustFilter,exp
from lab.ltc.ltc_window import project,MapWindow


class Flat:
    def heights(self,xy):
        return np.zeros(len(xy)),np.ones(len(xy),bool)


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.cam=dict(K=[[500.,0.,500.],[0.,500.,400.],[0.,0.,1.]],dist=[0.]*5,width=1000,height=800)
        self.ext=np.diag([1.,-1.,-1.,1.])
        self.ext[:3,3]=[.4,.2,.1]
        self.origin=np.zeros(3)
        self.imu=IMU(np.arange(10.),np.tile([0.,0.,0.,0.,0.,9.81],(10,1)))
        self.noise=np.eye(15)*1e-6
        self.state=RobustFilter(Fix(0.,np.array([0.,0.,150.]),np.eye(3)),np.zeros(3))
        self.window=MapWindow(self.imu,self.noise,self.ext,self.origin,Flat(),self.cam,4.,1.5)
        self.xyz=np.array([[x,y,0.] for x in (-105.,0.,105.) for y in (-90.,0.,90.)])

    def projection(self,s):
        return project(self.xyz,s,self.ext,self.origin,self.cam)

    def test_jacobian(self):
        p,H,_=self.projection(self.state)
        for i in [0,1,2,6,7,8]:
            dx=np.eye(3)[i%3]*1e-6
            s=self.state.clone()
            if i<3:
                s.p+=dx
            else:
                s.r=s.r@exp(dx)
            np.testing.assert_allclose((self.projection(s)[0]-p)/1e-6,H[:,:,i],atol=.001)

    def test_single_consumption(self):
        uv=self.projection(self.state)[0]+[4.,-2.]
        pairs=[(uv,self.xyz[:,:2])]*3
        ans,log=self.window.collect(pairs,self.state)
        self.assertIsNone(ans)
        self.assertEqual(log['points'],9)
        self.state.predict(self.imu,1.,self.noise)
        ans,log=self.window.collect(pairs,self.state)
        self.assertEqual(log['reason'],'partial_update')
        self.assertEqual(ans.last,0.)
        self.assertFalse(self.window.frames)
        self.assertLess(np.linalg.norm(self.projection(ans)[0]-uv),np.linalg.norm(self.projection(self.state)[0]-uv))
        self.assertGreater(np.linalg.eigvalsh(ans.cov).min(),0.)

    def test_expiry(self):
        pairs=[(self.projection(self.state)[0]+2.,self.xyz[:,:2])]
        self.window.collect(pairs,self.state)
        self.state.predict(self.imu,5.,self.noise)
        self.assertIsNone(self.window.collect(pairs,self.state)[0])
        self.assertEqual(len(self.window.frames),1)

    def test_narrow_subspace(self):
        self.window.partial = True
        self.xyz = np.array([[float(x),float(y),0.] for x in range(0,30,6) for y in (0,8)])
        pairs=[(self.projection(self.state)[0]+[2.,1.],self.xyz[:,:2])]
        self.window.collect(pairs,self.state)
        self.state.predict(self.imu,1.,self.noise)
        ans,log=self.window.collect(pairs,self.state)
        self.assertTrue(log['narrow'])
        self.assertIsNotNone(ans)
        self.assertEqual(ans.last,0.)
        self.assertGreater(np.linalg.eigvalsh(ans.cov).min(),0.)

    def test_stale_observations(self):
        pairs=[(self.projection(self.state)[0]+2.,self.xyz[:,:2])]
        self.window.collect(pairs,self.state)
        self.state.predict(self.imu,1.,self.noise)
        self.state.last=1.
        self.assertIsNone(self.window.collect(pairs,self.state)[0])
        self.assertEqual(len(self.window.frames),1)
