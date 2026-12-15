"""Check solid geometry and exported coordinates, including rotated tabletops."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from build_mesh_pilot import box_mesh,polygon_slab,signed_volume,upright_plane,write_glb


class MeshPilotTests(unittest.TestCase):
    def test_rotated_solid_top_preserves_rectangle(self):
        r=Rotation.from_euler('xyz',[.04,-.06,.7]).as_matrix();top=np.array([2.,-1.,.8]);thickness=.035
        mesh=box_mesh(top-r[:,2]*thickness/2,r,[.6,.4,thickness])
        local=(np.asarray(mesh.vertices)-top)@r
        self.assertTrue(mesh.is_watertight())
        self.assertAlmostEqual(signed_volume(mesh),.6*.4*thickness)
        self.assertTrue(np.allclose(np.sort(np.unique(np.round(local[:,2],8))),[-thickness,0]))

    def test_slab_has_outward_faces_and_no_floor_height_offset(self):
        mesh=polygon_slab([[0,0],[3,0],[3,2],[0,2]],0.,.08)
        self.assertTrue(mesh.is_watertight());self.assertTrue(mesh.is_edge_manifold())
        self.assertAlmostEqual(signed_volume(mesh),3*2*.08)
        self.assertAlmostEqual(mesh.get_max_bound()[2],0.)

    def test_vertical_plane_rejects_outliers(self):
        rng=np.random.default_rng(8);t=rng.uniform(-2,2,3000);normal=np.array([.98,.2]);normal/=np.linalg.norm(normal)
        tangent=np.array([-normal[1],normal[0]]);xy=-normal*.9+t[:,None]*tangent+rng.normal(0,.003,(3000,2))
        xyz=np.column_stack((xy,rng.uniform(.2,1.3,3000)));xyz[:300,:2]=rng.uniform(-2,2,(300,2))
        n,d,_=upright_plane(xyz)
        self.assertGreater(n@normal,.999);self.assertAlmostEqual(d,.9,delta=.01)

    def test_glb_round_trip_keeps_real_triangle_positions(self):
        mesh=box_mesh([1,2,3],np.eye(3),[.6,.4,.03]);mesh.paint_uniform_color([.9,.8,.7])
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'test.glb';write_glb(path,mesh);actual=o3d.io.read_triangle_mesh(str(path))
        self.assertEqual(len(actual.triangles),12)
        distance,mapping=cKDTree(np.asarray(mesh.vertices)).query(actual.vertices)
        self.assertLess(distance.max(),1e-6)
        self.assertEqual({tuple(sorted(f)) for f in np.asarray(mesh.triangles)},
                         {tuple(sorted(f)) for f in mapping[np.asarray(actual.triangles)]})
        self.assertAlmostEqual(signed_volume(actual),signed_volume(mesh),places=6)


if __name__=='__main__':unittest.main()
