"""Geometry and identity checks for the isolated RGB tabletop experiment."""
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from single_desk import detect_quad,fit_rectangle,project,rectangle_points


class SingleDeskTests(unittest.TestCase):
    def camera_frames(self):
        frames=[]
        for x in np.linspace(-.45,.45,12):
            # Cameras face along positive camera z; an arbitrary world basis
            # avoids introducing a horizontal-plane assumption into this test.
            tf=np.column_stack((np.eye(3),[x,0,0]))
            frames.append(dict(camera_to_world=tf.tolist()))
        return frames

    def test_noisy_rectangle_reprojects_in_unfitted_views(self):
        k=np.array([[1200,0,960],[0,1200,540],[0,0,1.]])
        parameters=np.r_[[0,.1,2.5],Rotation.from_euler('xyz',[20,12,8],degrees=True).as_rotvec(),np.log([.8,.55])]
        points=rectangle_points(parameters);frames=self.camera_frames()
        rng=np.random.default_rng(9);observed=project(points,frames,k)+rng.normal(0,.4,(12,4,2))
        train=[i for i in range(12) if i%3!=1];held=[i for i in range(12) if i%3==1]
        fitted,_,_=fit_rectangle(observed[train],[frames[i] for i in train],k)
        errors=np.linalg.norm(project(fitted,[frames[i] for i in held],k)-observed[held],axis=2)
        self.assertLess(np.median(errors),1.)
        self.assertLess(np.max(np.linalg.norm(fitted-points,axis=1)),.015)

    def test_substantially_nonplanar_corners_do_not_pass_as_rectangle(self):
        k=np.array([[1200,0,960],[0,1200,540],[0,0,1.]])
        points=np.array([[-.4,-.3,2.5],[.4,-.3,2.5],[.4,.3,2.9],[-.4,.3,2.5]])
        frames=self.camera_frames();observed=project(points,frames,k)
        train=list(range(8));fitted,_,_=fit_rectangle(observed[train],frames[:8],k)
        held_error=np.linalg.norm(project(fitted,frames[8:],k)-observed[8:],axis=2)
        self.assertGreater(np.percentile(held_error,95),10.)

    def test_detector_keeps_selected_desk_identity(self):
        image=np.full((600,1000,3),80,np.uint8)
        chosen=np.array([[100,150],[430,160],[460,350],[90,340]],np.int32)
        other=chosen+np.array([500,0])
        cv2.fillConvexPoly(image,chosen,(230,230,230));cv2.fillConvexPoly(image,other,(230,230,230))
        result=detect_quad(image,chosen.astype(float)+3)
        self.assertIsNotNone(result)
        self.assertLess(np.max(np.linalg.norm(result[0]-chosen,axis=1)),3.)

    def test_truncated_table_is_rejected(self):
        image=np.full((600,1000,3),80,np.uint8)
        clipped=np.array([[0,150],[330,160],[360,350],[0,340]],np.int32)
        cv2.fillConvexPoly(image,clipped,(230,230,230))
        self.assertIsNone(detect_quad(image,clipped.astype(float)))


if __name__=='__main__':unittest.main()
