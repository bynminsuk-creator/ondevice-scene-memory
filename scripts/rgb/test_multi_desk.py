"""Validate instance separation, conservative deduplication and low-baseline rejection."""
import copy
import json
import unittest

import numpy as np

from multi_desk import associate,fit_track,identity_relation,scene_admission
from single_desk import project


class MultiDeskTests(unittest.TestCase):
    def make_track(self,offset=0.,detection_id=0,stationary=False):
        k=np.array([[1200.,0,960],[0,1200,540],[0,0,1.]])
        points=np.array([[-.3,-.2,.8],[.3,-.2,.8],[.3,.2,.8],[-.3,.2,.8]])+[offset,0,0]
        frames=[]
        for i,x in enumerate(np.linspace(-.6,.6,18)):
            center=np.array([0 if stationary else x,-1.8,1.5])
            forward=-center+np.array([0,0,.8]);forward/=np.linalg.norm(forward)
            right=np.cross(forward,[0,0,1.]);right/=np.linalg.norm(right)
            down=np.cross(forward,right)
            frames.append(dict(name=f'f{i}.jpg',time=i*.2,camera_to_world=np.column_stack((np.column_stack((right,down,forward)),center)).tolist()))
        observed=project(points,frames,k)
        rng=np.random.default_rng(19);observed+=rng.normal(0,.2,observed.shape)
        observations={i:dict(corners=q,detection_id=detection_id) for i,q in enumerate(observed)}
        return fit_track(observations,frames,k),k

    def test_neighboring_identical_desks_are_distinct(self):
        a,k=self.make_track(0,0);b,_=self.make_track(.75,1)
        self.assertTrue(a['accepted']);self.assertTrue(b['accepted'])
        relation,_=identity_relation(a,b,k)
        self.assertEqual(relation,'distinct')

    def test_repeat_requires_bidirectional_rgb_agreement(self):
        a,k=self.make_track();b=copy.deepcopy(a)
        relation,evidence=identity_relation(a,b,k)
        self.assertEqual(relation,'confirmed_repeat')
        self.assertTrue(evidence['existing_to_candidate']['passed'])
        self.assertTrue(evidence['candidate_to_existing']['passed'])

    def test_overlapping_disagreement_is_quarantined(self):
        a,k=self.make_track(0,0);b,_=self.make_track(.10,1)
        self.assertTrue(a['accepted']);self.assertTrue(b['accepted'])
        relation,_=identity_relation(a,b,k)
        self.assertEqual(relation,'overlapping_geometry_unresolved')

    def test_shared_rgb_identity_does_not_hide_bad_3d(self):
        a,k=self.make_track();b=copy.deepcopy(a)
        b['rectangle_vertices']=(np.array(b['rectangle_vertices'])+[.1,0,0]).tolist()
        relation,_=identity_relation(a,b,k)
        self.assertEqual(relation,'same_RGB_instance_inconsistent_3D')

    def test_stationary_camera_is_not_accepted(self):
        model,_=self.make_track(stationary=True)
        self.assertFalse(model['accepted'])
        self.assertIn('insufficient_camera_baseline',model['reasons'])
        json.dumps(model,allow_nan=False)

    def test_ambiguous_rgb_neighbor_is_not_arbitrarily_chosen(self):
        quad=np.array([[100,100],[400,100],[400,300],[100,300]],float)
        candidates=[dict(corners=quad.tolist()),dict(corners=(quad+[200,0]).tolist())]
        selected,reason=associate(quad+[100,0],candidates)
        self.assertIsNone(selected);self.assertEqual(reason,'ambiguous_adjacent_tabletops')

    def test_extra_view_conflict_withholds_the_earlier_model_too(self):
        models=[dict(id='a',scene_status='published'),dict(id='b',scene_status='published')]
        trials=[dict(trial_id='t3',scene_status='same_RGB_instance_inconsistent_3D',related_model='a')]
        published,withheld=scene_admission(models,trials)
        self.assertEqual([m['id'] for m in published],['b'])
        self.assertEqual([m['id'] for m in withheld],['a'])
        self.assertEqual(withheld[0]['scene_status'],'withheld_after_extra_view_conflict')


if __name__=='__main__':unittest.main()
