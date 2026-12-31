"""Regression conditions for ordered Cartesian increments and strongly discrete jaw control."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from phase import advance


class OrderedPhaseTest(unittest.TestCase):
    def setUp(self):
        self.plan=np.random.default_rng(16).uniform(-.7,.7,(20,7)).astype('f')
        self.plan[:,6]=np.where(np.arange(20)%2,1.,-1.)
        self.prev=np.array([0.,0.,0.,0.,0.,0.,1.],'f')

    def test_original_exact_and_each_half_composes(self):
        for tick,source in enumerate(self.plan):
            out,end=advance(self.plan,tick,1.,self.prev)
            self.assertEqual(end,tick+1);np.testing.assert_array_equal(out,source)
            first,middle=advance(self.plan,tick,.5,self.prev);second,end=advance(self.plan,middle,.5,first)
            self.assertEqual(end,tick+1);np.testing.assert_array_equal(first[:3]+second[:3],source[:3])
            interpolated=Rotation.from_rotvec(.5*second[3:6])*Rotation.from_rotvec(.5*first[3:6])
            np.testing.assert_allclose(interpolated.as_matrix(),Rotation.from_rotvec(.5*source[3:6]).as_matrix(),atol=1e-7)
            self.assertEqual(first[6],source[6]);self.assertEqual(second[6],source[6])

    def test_noncommuting_rotation_and_discrete_jaw(self):
        out,end=advance(self.plan,.5,1.,self.prev)
        rotation=Rotation.from_rotvec(.25*self.plan[1,3:6])*Rotation.from_rotvec(.25*self.plan[0,3:6])
        np.testing.assert_allclose(.5*out[3:6],rotation.as_rotvec(),atol=1e-7)
        self.assertEqual(out[6],self.plan[0,6]);self.assertEqual(end,1.5)

    def test_zero_keeps_prior_jaw_and_phase(self):
        action,after=advance(self.plan,3.5,0.,self.prev)
        np.testing.assert_array_equal(action,[0,0,0,0,0,0,1]);self.assertEqual(after,3.5)
        with self.assertRaises(ValueError):advance(self.plan,0,0.,np.zeros(7))
        with self.assertRaises(ValueError):advance(self.plan,19.5,1.,self.prev)


if __name__=='__main__':unittest.main()
