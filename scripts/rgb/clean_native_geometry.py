"""Finish native geometry using an explicitly inferred classroom desk prior.

Only observed white, locally horizontal surfaces close to the RGB-triangulated
desk height are moved. Orthogonal projection preserves their x/y layout.
Vertical walls and colored chair surfaces are excluded. Duplicate world voxels
are merged and isolated samples removed. No holes are filled or mesh invented.
"""
import json
import shutil
import struct
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from native_cloud import read_cloud_arrays,native_shift

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'rgb_adapter_refined'


def local_normals(tree,points,k=20):
    distance,index=tree.query(points,k=k,workers=4)
    neighbors=tree.data[index]
    center=neighbors.mean(1)
    delta=neighbors-center[:,None]
    covariance=np.einsum('nki,nkj->nij',delta,delta)/k
    values,vectors=np.linalg.eigh(covariance)
    planar=(values[:,0]/np.maximum(values[:,1],1e-9)<.25)&(values[:,1]>1e-7)&(distance[:,-1]<.10)
    return vectors[:,:,0],planar


def regularize_surface_points(xyz,rgb,height):
    tree=cKDTree(xyz)
    color=rgb.astype(float)
    candidate=(color.min(1)>170)&(np.ptp(color,axis=1)<50)&(np.abs(xyz[:,2]-height)<.25)
    index=np.flatnonzero(candidate)
    normals,planar=local_normals(tree,xyz[index])
    horizontal=np.abs(normals[:,2])>.90
    selected=index[planar&horizontal]
    result=xyz.copy()
    result[selected,2]=height
    return result,dict(candidate_white_points=len(index),regularized_horizontal_points=len(selected),
        maximum_displacement=float(np.max(np.linalg.norm(result-xyz,axis=1))),
        median_regularized_displacement=float(np.median(np.linalg.norm(result[selected]-xyz[selected],axis=1))) if len(selected) else 0)


def main():
    source=OUT/'memory_planar';destination=OUT/'memory_clean'
    adapter=json.loads((OUT/'adapter_result.json').read_text())
    plane=json.loads((OUT/'tabletop_result.json').read_text())
    shift,_=native_shift(source,adapter)
    xyz,rgb=read_cloud_arrays(source)
    view=json.loads((source/'view.json').read_text())
    height=plane['height_estimated_units']+shift[2]
    cleaned,stats=regularize_surface_points(xyz,rgb,height)
    # One world grid prevents different native chunks from publishing copies of
    # the same corrected surface. Keep the centroid and observed mean color.
    voxel=.015
    cells=np.floor(cleaned/voxel).astype(np.int32)
    unique,inverse=np.unique(cells,axis=0,return_inverse=True)
    counts=np.bincount(inverse);n=len(unique)
    merged=np.column_stack([np.bincount(inverse,weights=cleaned[:,axis])/counts for axis in range(3)])
    colors=np.column_stack([np.bincount(inverse,weights=rgb[:,axis])/counts for axis in range(3)])
    tree=cKDTree(merged)
    distance,_=tree.query(merged,k=4,workers=4)
    keep=distance[:,3]<.06
    merged,colors=merged[keep],np.rint(colors[keep]).astype(np.uint8)
    if np.max(np.abs(merged*1000))>32767:raise ValueError('Clean map exceeds native chunk coordinate range')
    shutil.copytree(source,destination,dirs_exist_ok=True)
    run=int(time.time()*1e6)
    directory=destination/'chunks'/str(run);directory.mkdir(parents=True,exist_ok=True)
    encoded=np.rint(merged*1000).astype('<i2')
    (directory/'c0.bin').write_bytes(struct.pack('<I',len(merged))+encoded.tobytes()+colors.tobytes())
    sub=dict(chunks=1,dir=f'chunks/{run}',list=[[0,1,len(merged),1,0,0,0,1,0,0,0,1,0,0,0]],
        n=len(merged),run=run,voxel=voxel)
    view['scene_points']['submap']=sub
    view['scene_points']['run']=run
    (destination/'view.json').write_text(json.dumps(view,separators=(',',':')))
    report=dict(source=str(source),destination=str(destination),input_points=len(xyz),
        after_global_voxel_merge=n,output_points=len(merged),isolated_points_removed=int((~keep).sum()),
        world_voxel=voxel,isolation_fourth_neighbor_radius=.06,
        desk_height_estimated_units=plane['height_estimated_units'],
        **stats,structural_prior=plane['assumption'],
        geometry_only=True,holes_filled=False,metric_accuracy_validated=False,
        tabletop_xy_preserved=True,
        note='Regularized geometry export. Existing object records and 2D occupancy were retained; navigation and collisions are not validated.')
    (OUT/'cleanup_result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
