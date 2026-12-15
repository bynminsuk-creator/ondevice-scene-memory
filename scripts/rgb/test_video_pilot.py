"""Guard against calibration leakage and falsely thin duplicated surfaces."""
import unittest
import numpy as np
from evaluate_video_pilot import scale_samples, plane_width


class VideoPilotTests(unittest.TestCase):
    def test_held_out_tracks_cannot_change_fitted_scale(self):
        prediction=np.full((20,30),2.,np.float32)
        y,x=np.mgrid[2:18,2:28]
        uv=np.column_stack((x.ravel(),y.ravel()));ids=np.arange(1,len(uv)+1)
        samples=np.column_stack((uv,np.full(len(uv),3.),np.zeros((len(uv),3))))
        initial=scale_samples(prediction,samples,ids,1.)[-1]
        samples[ids%5==0,2]=100.
        modified=scale_samples(prediction,samples,ids,1.)[-1]
        self.assertAlmostEqual(initial,np.log(1.5))
        self.assertEqual(initial,modified)

    def test_sparse_pixels_outside_image_are_excluded(self):
        prediction=np.full((20,30),2.,np.float32)
        samples=np.tile([12.,10.,2.,0.,0.,0.],(40,1))
        samples[0,0]=-5;samples[1,1]=90
        result=scale_samples(prediction,samples,np.arange(40),1.)
        self.assertEqual(len(result[0]),38)
        self.assertAlmostEqual(result[-1],0.)

    def test_second_plane_is_included_in_thickness(self):
        y,x=np.mgrid[-2:2:.1,-2:2:.1]
        plane=np.column_stack((x.ravel(),y.ravel(),np.zeros(x.size)))
        self.assertLess(plane_width(plane)['central_90_width'],1e-10)
        layers=np.concatenate((plane,plane+[0,0,.2]))
        self.assertGreater(plane_width(layers)['central_90_width'],.19)


if __name__=='__main__': unittest.main()
