"""Geometry behavior checks, including a false foreground and a true occluder."""
import unittest

import numpy as np
import torch

from multiview_depth import reproject
from sparse_guided_depth import calibrate
from tabletop_planes import regularize_tabletop,tabletop_mask
from clean_native_geometry import regularize_surface_points


class RefinedDepthTests(unittest.TestCase):
    def scene(self,target_z=2.,neighbor_z=2.):
        h,w=24,32
        target=torch.full((h,w),target_z)
        neighbors=torch.full((2,h,w),neighbor_z)
        rgb=torch.full((3,h,w),180,dtype=torch.uint8)
        poses=torch.eye(4)[:3].repeat(2,1,1);poses[0,0,3]=-.2;poses[1,0,3]=.2
        return reproject(target,neighbors,rgb,rgb[None].repeat(2,1,1,1),
            torch.zeros((2,h,w),dtype=torch.bool),torch.tensor([40.,40.,16.,12.]),
            torch.tensor([[40.,40.,16.,12.]]).repeat(2,1),torch.eye(4)[:3],poses)

    def test_translated_camera_keeps_true_plane(self):
        z,agree,free=self.scene()
        self.assertTrue(agree[:,5:18,8:24].all())
        self.assertFalse(free.any())
        self.assertTrue(torch.allclose(z[:,5:18,8:24],torch.full((2,13,16),2.)))

    def test_occluder_does_not_disprove_hidden_background(self):
        _,agree,free=self.scene(target_z=2.,neighbor_z=1.)
        self.assertFalse(agree.any())
        self.assertFalse(free.any())

    def test_false_foreground_receives_free_space_votes(self):
        _,agree,free=self.scene(target_z=1.5,neighbor_z=2.)
        self.assertFalse(agree.any())
        self.assertTrue(free[:,5:18,8:24].all())

    def test_sparse_calibration_reduces_plane_bias_without_filling_unknown(self):
        h,w=64,96
        xx=np.arange(w)[None,:]
        depth=np.broadcast_to(2.2+.08*np.sin(xx/12),(h,w)).astype(np.float32).copy()
        depth[:3]=0
        rgb=np.full((h,w,3),180,np.uint8)
        yy,xx=np.mgrid[8:h-5:4,8:w-5:4]
        uv=np.column_stack((xx.ravel(),yy.ravel()))
        target=np.full(len(uv),2.);train=np.arange(len(uv))%5!=0
        corrected,*_=calibrate(depth,rgb,uv,target,train)
        held=uv[~train]
        before=np.mean((depth[held[:,1],held[:,0]]-2)**2)
        after=np.mean((corrected[held[:,1],held[:,0]]-2)**2)
        self.assertLess(after,before*.1)
        self.assertTrue((corrected[:3]==0).all())

    def test_horizontal_prior_preserves_unknown_and_unrelated_surface(self):
        h,w=32,40
        depth=np.full((h,w),.8,np.float32);depth[:3]=0
        mask=np.ones((h,w),bool);mask[:,30:]=False
        pose=np.column_stack((np.diag([1.,-1.,-1.]),[0,0,1.5]))
        frame=dict(camera_to_world=pose.tolist(),k=[40,40,20,16])
        corrected,use=regularize_tabletop(depth,np.full_like(depth,.8),mask,frame,.75)
        self.assertTrue((corrected[:3]==0).all())
        self.assertTrue(np.allclose(corrected[use],.75))
        self.assertTrue(np.allclose(corrected[5:,32:],depth[5:,32:]))
        # A floor at a very different height must not become a tabletop.
        floor=np.full_like(depth,1.4)
        floor_mask,*_=tabletop_mask(floor,np.full((h,w,3),180,np.uint8),frame)
        self.assertFalse(floor_mask.any())
        kept,use=regularize_tabletop(floor,floor,floor_mask,frame,.75)
        self.assertFalse(use.any());self.assertTrue(np.array_equal(kept,floor))

    def test_map_regularization_keeps_vertical_wall_and_colored_chair(self):
        y,x=np.mgrid[-.4:.41:.025,-.4:.41:.025]
        top=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.70)))
        red=top+np.array([2.,0,-.05])
        wall=np.column_stack((np.full(x.size,4.),y.ravel(),.75+x.ravel()))
        xyz=np.concatenate((top,red,wall));n=len(top)
        colors=np.concatenate((np.full((n,3),200),np.tile([130,10,10],(n,1)),np.full((n,3),200)))
        result,stats=regularize_surface_points(xyz,colors,.80)
        self.assertGreater(stats['regularized_horizontal_points'],n*.8)
        interior=(abs(x.ravel())<.3)&(abs(y.ravel())<.3)
        self.assertTrue(np.allclose(result[:n,2][interior],.80))
        self.assertTrue(np.array_equal(result[:,:2],xyz[:,:2]))
        self.assertTrue(np.array_equal(result[n:],xyz[n:]))


if __name__=='__main__':unittest.main()
