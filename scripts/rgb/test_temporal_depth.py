"""Analytic geometry/occlusion tests for the new temporal RGB depth filter."""
import unittest
import numpy as np
from temporal_depth import warp_neighbor,fuse_frame


class TemporalGeometryTests(unittest.TestCase):
    def setUp(self):
        self.k=[90.,90.,32.,24.]
        self.pose=np.column_stack([np.eye(3),np.zeros(3)])
        self.rgb=np.full((48,64,3),128,np.uint8)
        self.depth=np.full((48,64),2.,np.float32)

    def test_translated_camera_preserves_true_plane(self):
        neighbor=self.pose.copy();neighbor[0,3]=.05
        depth,valid=warp_neighbor(self.depth,self.depth,self.rgb,self.rgb,self.k,self.k,self.pose,neighbor)
        self.assertGreater(valid.mean(),.8)
        np.testing.assert_allclose(depth[valid],2.,atol=1e-6)

    def test_occluded_foreground_is_not_replaced_by_background(self):
        foreground=self.depth.copy();foreground[12:36,16:48]=1.
        _,valid=warp_neighbor(foreground,self.depth,self.rgb,self.rgb,self.k,self.k,self.pose,self.pose)
        self.assertFalse(valid[15:33,20:44].any())

    def test_invalid_pixels_stay_unknown_and_noise_is_reduced(self):
        rng=np.random.default_rng(8)
        depths=[self.depth+rng.normal(0,.012,self.depth.shape).astype(np.float32) for _ in range(5)]
        for d in depths:d[10:14,10:14]=0
        frames=[dict(k=self.k,camera_to_world=self.pose) for _ in depths]
        out,_=fuse_frame(2,depths,[self.rgb]*5,frames,[0,1,3,4])
        self.assertTrue((out[10:14,10:14]==0).all())
        region=np.s_[20:40,20:50]
        self.assertLess(np.mean((out[region]-2)**2),np.mean((depths[2][region]-2)**2)*.8)


if __name__=='__main__':unittest.main()
