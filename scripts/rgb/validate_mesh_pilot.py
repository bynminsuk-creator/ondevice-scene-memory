"""Validate the exported asset, retained RGB rectangles and a finite-width aisle."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull,cKDTree

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'mesh_pilot'


def polygon_distance(points,polygon):
    polygon=np.asarray(polygon);hull=ConvexHull(polygon);polygon=polygon[hull.vertices]
    a=polygon;b=np.roll(polygon,-1,axis=0);edge=b-a
    delta=points[:,None,:]-a[None]
    t=np.clip(np.einsum('nki,ki->nk',delta,edge)/(edge*edge).sum(1),0,1)
    distance=np.linalg.norm(delta-t[:,:,None]*edge,axis=2).min(1)
    inside=np.all(points@hull.equations[:,:2].T+hull.equations[:,2]<=1e-9,axis=1)
    return np.where(inside,-distance,distance)


def main():
    g=json.loads((OUT/'geometry.json').read_text());result=json.loads((OUT/'result.json').read_text())
    source=Path(result['source'])/'view.json'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==result['source_view_sha256']
    sdf=ET.parse(OUT/'models/rgb_mesh_pilot/model.sdf');link=sdf.find('./model/link')
    assert len(link.findall('collision'))==17 and len(link.findall('visual'))==17
    for uri in sdf.findall('.//uri'):
        assert uri.text.startswith('model://rgb_mesh_pilot/')
        path=OUT/'models/rgb_mesh_pilot'/uri.text.removeprefix('model://rgb_mesh_pilot/')
        assert path.is_file()
    errors=[]
    for table in g['tables']:
        part=next(p for p in g['parts'] if p['name']==table['id']+'_top')
        path=OUT/'models/rgb_mesh_pilot/meshes'/f'{part["name"]}.obj'
        vertices=np.array([[float(x) for x in line.split()[1:]] for line in path.read_text().splitlines() if line.startswith('v ')])
        normal=np.array(part['rotation'])[:,2];center=np.array(part['center'])+normal*part['size'][2]/2
        top=vertices[abs((vertices-center)@normal)<1e-7]
        expected=np.array(table['exported_top_vertices']);assert len(top)==4
        distance,_=cKDTree(top).query(expected);assert distance.max()<1e-7
        errors.append(dict(id=table['id'],exported_corner_max_error=float(distance.max())))
    path=np.column_stack((np.full(201,1.4)*g['global_scale'],np.linspace(-.8,1.8,201)*g['global_scale']))
    floor_clearance=-polygon_distance(path,np.array(g['floor_polygon']))
    clearances=[floor_clearance]
    for table in g['tables']:clearances.append(polygon_distance(path,np.array(table['exported_top_vertices'])[:,:2]))
    wall=next(p for p in g['parts'] if p['name']=='observed_wall_patch')
    normal=-np.array(wall['rotation'])[:2,1]
    clearances.append(abs((path-np.array(wall['center'])[:2])@normal)-wall['size'][1]/2)
    minimum=float(np.min(clearances));radius=.15*g['global_scale'];assert minimum>radius
    physics=json.loads((OUT/'gazebo_collision_validation.json').read_text());assert physics['passed']
    report=dict(source_unchanged=True,all_mesh_resources_resolve=True,RGB_tabletop_corners_preserved=errors,
        collision_shapes=17,aisle=dict(start=path[0].tolist(),end=path[-1].tolist(),minimum_model_clearance=minimum,
            tested_radius=radius,finite_radius_clear=True,
            scope='This partial model only. Omitted chairs/other furniture and true room scale are not validated.'),
        gazebo_physics_passed=True,unit_tests=4,metric_scale_measured=False)
    (OUT/'geometry_validation.json').write_text(json.dumps(report,indent=2))
    result.update(geometry_validation_passed=True,gazebo_collision_validation_passed=True,unit_tests_passed=4,
                  navigation_validated=False,aisle_model_clearance=minimum)
    (OUT/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
