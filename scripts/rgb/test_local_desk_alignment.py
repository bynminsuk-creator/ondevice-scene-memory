import unittest
import numpy as np
from align_local_desk import fit_similarity
from single_desk import project


class SimilarityTests(unittest.TestCase):
    def setUp(self):
        self.K=np.array([[900.,0,640],[0,900,360],[0,0,1]])
        self.frames=[dict(camera_to_world=np.column_stack((np.eye(3),[x,0,-3.])).tolist()) for x in [-.5,0,.5]]

    def test_recovers_planar_anchor_transform_and_preserves_shape(self):
        # Planar desk anchors still determine a proper three-dimensional rotation.
        source=np.array([[0,0,0],[1.2,0,0],[1.2,.7,0],[0,.7,0.]])
        angle=.23
        expected_rotation=np.array([[1,0,0],[0,np.cos(angle),-np.sin(angle)],[0,np.sin(angle),np.cos(angle)]])
        target=1.07*source@expected_rotation.T+np.array([.1,-.2,.08])
        scale,rotation,translation=fit_similarity(source,project(target,self.frames,self.K),self.frames,self.K)
        np.testing.assert_allclose(scale,1.07,atol=1e-8)
        np.testing.assert_allclose(rotation,expected_rotation,atol=1e-8)
        np.testing.assert_allclose(scale*source@rotation.T+translation,target,atol=1e-8)
        self.assertAlmostEqual(np.linalg.det(rotation),1.)
        cloud=np.array([[.2,.4,-.5],[.7,.1,.2],[-.3,.6,.4]])
        transformed=scale*cloud@rotation.T+translation
        np.testing.assert_allclose(np.linalg.norm(transformed[:,None]-transformed,axis=2),
                                   scale*np.linalg.norm(cloud[:,None]-cloud,axis=2),atol=1e-12)

    def test_identity_does_not_move_points(self):
        source=np.array([[.2,1,.4],[1,1,.4],[1,2,.4],[.2,2,.4]])
        scale,rotation,translation=fit_similarity(source,project(source,self.frames,self.K),self.frames,self.K)
        np.testing.assert_allclose(scale*source@rotation.T+translation,source,atol=1e-12)


if __name__=='__main__':unittest.main()
