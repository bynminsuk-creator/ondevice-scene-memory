"""Export existing RGB SfM poses for post-hoc submap registration only."""
import json
from pathlib import Path
import numpy as np
import pycolmap
from native_cloud import native_shift

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'mast3r_full';BASE=ROOT/'rgb_adapter_5fps'


def main():
    model=pycolmap.Reconstruction(ROOT/'pose_full5fps/registered_model')
    images={im.name:im for im in model.images.values() if im.has_pose}
    adapter=json.loads((BASE/'adapter_result.json').read_text());baseline={row['name']:row for row in adapter['frames_detail']}
    frame=adapter['frames_detail'][0];tf=np.array(frame['camera_to_world']);im=images[frame['name']]
    scale=adapter['world_scale_from_sfm'];rotation=tf[:,:3]@im.cam_from_world().rotation.matrix()
    translation=tf[:,3]-scale*rotation@im.projection_center();native,_=native_shift(BASE/'memory_temporal',adapter)
    manifest=json.loads((OUT/'source_manifest.json').read_text());poses={}
    for row in manifest['frames']:
        name=row['source_name']
        if name not in images:continue
        im=images[name];pose=np.column_stack((rotation@im.cam_from_world().rotation.matrix().T,
                  scale*rotation@im.projection_center()+translation+native))
        poses[name]=dict(time=row['time'],camera_to_world=pose.tolist())
    delta=max(np.max(abs(np.array(poses[name]['camera_to_world'])-np.column_stack((np.array(row['camera_to_world'])[:,:3],np.array(row['camera_to_world'])[:,3]+native)))) for name,row in baseline.items())
    if delta>1e-8:raise ValueError('RGB reference changed selected baseline gauge')
    (OUT/'rgb_reference_poses.json').write_text(json.dumps(dict(poses=poses,selected_baseline_camera_max_delta=float(delta),
        used_as_input_to_SLAM=False,source='Existing globally registered RGB SfM feature tracks; no depth sensor or IMU'),indent=2))
    print('Exported',len(poses),'RGB post-registration poses; baseline camera delta',delta,flush=True)


if __name__=='__main__':main()
