import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from publish_mast3r_pilot import align_camera_gauge


class CameraGaugeTests(unittest.TestCase):
    def test_recovers_similarity_with_nearly_collinear_centers(self):
        centers=np.array([[0,0,0],[1,0,0],[2,.01,0],[3,0,0.]])
        rotations=Rotation.from_euler('xyz',[[.1,.2,.3],[.1,.1,.4],[0,.3,.2],[.1,.3,0]]).as_matrix()
        expected=Rotation.from_rotvec([.3,-.4,.2]).as_matrix();translation=np.array([3.,-1.,2.])
        scale,rotation,shift=align_camera_gauge(centers,rotations,1.7*centers@expected.T+translation,expected@rotations)
        np.testing.assert_allclose(scale,1.7,atol=1e-12)
        np.testing.assert_allclose(rotation,expected,atol=1e-12)
        np.testing.assert_allclose(shift,translation,atol=1e-12)

    def test_rejects_stationary_camera_scale_estimation(self):
        with self.assertRaises(ValueError):
            align_camera_gauge(np.zeros((3,3)),np.tile(np.eye(3),(3,1,1)),np.zeros((3,3)),np.tile(np.eye(3),(3,1,1)))


if __name__=='__main__':unittest.main()
