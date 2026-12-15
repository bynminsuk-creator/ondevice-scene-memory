"""Read the final application's actual point chunks, with no surface filling."""
import json
import struct

import numpy as np


def read_cloud_arrays(folder):
    view = json.loads((folder / 'view.json').read_text())
    sub = view['scene_points']['submap']
    points, colors = [], []
    for row in sub['list']:
        blob = (folder / sub['dir'] / f'c{row[0]}.bin').read_bytes()
        n = struct.unpack_from('<I', blob)[0]
        if len(blob) != 4 + 9 * n:
            raise ValueError('Native chunk size disagrees with point count')
        if not n:
            continue
        xyz = np.frombuffer(blob, dtype='<i2', count=n*3, offset=4).reshape(n,3).astype(float)/1000
        rgb = np.frombuffer(blob, dtype=np.uint8, count=n*3, offset=4+n*6).reshape(n,3)
        points.append(xyz @ np.array(row[3:12]).reshape(3,3).T + np.array(row[12:15]))
        colors.append(rgb)
    if not points:
        raise ValueError('No published native surface')
    xyz, rgb = np.concatenate(points), np.concatenate(colors)
    if len(xyz) != sub['n']:
        raise ValueError('Native view total disagrees with chunk point count')
    return xyz, rgb


def native_shift(folder, adapter):
    """Account for the app's own one-time floor-origin shift, checked on all poses."""
    poses = np.loadtxt(folder / 'poses_map.txt', ndmin=2)
    frames = adapter['frames_detail']
    differences = []
    for pose in poses:
        frame = min(frames, key=lambda f:abs(f['time']-pose[0]))
        if abs(frame['time']-pose[0]) > 1e-4:
            raise ValueError('Native camera not found in RGB adapter manifest')
        q=pose[4:8]/np.linalg.norm(pose[4:8])
        x,y,z,w=q
        rotation=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
            [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
            [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
        if np.max(np.abs(rotation-np.array(frame['camera_to_world'])[:,:3]))>1e-4:
            raise ValueError('Native camera rotation differs from common RGB gauge')
        differences.append(pose[1:4]-np.array(frame['camera_to_world'])[:,3])
    differences = np.array(differences)
    shift = np.median(differences, axis=0)
    residual = float(np.max(np.linalg.norm(differences-shift,axis=1)))
    if residual > 1e-4:
        raise ValueError(f'Native map is not a constant translation of input gauge: {residual}')
    return shift, residual
