"""Protect the chosen baseline and stop ambiguous object association."""
import unittest
import numpy as np
from local_desk_fill import append_points,choose_mask


class LocalFillTests(unittest.TestCase):
    def test_existing_points_are_never_moved_or_replaced(self):
        base=np.array([[0.,0,0],[1.,0,0]]);original=base.copy()
        new=np.array([[.02,0,0],[.99,0,0],[2.,0,0]]);rgb=np.full((3,3),200,np.uint8)
        xyz,colors,stats=append_points(base,new,rgb)
        self.assertTrue(np.array_equal(base,original));self.assertTrue(np.array_equal(xyz,[[2.,0,0]]))
        self.assertEqual(stats['near_existing_points_skipped'],2)

    def test_patch_duplicates_are_limited_to_one_world_voxel(self):
        xyz,colors,_=append_points(np.array([[0.,0,0]]),np.array([[2.,0,0],[2.001,0,0]]),np.full((2,3),200,np.uint8))
        self.assertEqual(len(xyz),1)

    def test_similar_overlapping_masks_are_rejected_as_ambiguous(self):
        mask=np.zeros((30,40),np.uint8);mask[5:25,5:30]=1
        a=dict(mask=mask.copy(),index=0);b=dict(mask=mask.copy(),index=1)
        result,reason=choose_mask(mask,[a,b])
        self.assertIsNone(result);self.assertEqual(reason,'ambiguous_RGB_instance')


if __name__=='__main__':unittest.main()
