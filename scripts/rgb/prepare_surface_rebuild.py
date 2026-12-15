"""Stage late RGB/depth for calibration without modifying previous products."""
import json,shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'local_surface_rebuild'


def main():
    OUT.mkdir(exist_ok=True);folder=OUT/'fusion_inputs';folder.mkdir(exist_ok=True)
    full=json.loads((ROOT/'mast3r_full/source_manifest.json').read_text());indices={row['source_name']:row['index'] for row in full['frames']}
    pilot=json.loads((ROOT/'mast3r_pilot/source_manifest.json').read_text())['frames']
    manifest=json.loads((ROOT/'mast3r_pilot/fusion_inputs/manifest.json').read_text())
    for frame in manifest['frames']:
        name=pilot[frame['frame_id']]['source_name'];frame['frame_id']=indices[name]
        for suffix in ['_depth.npy','_rgb.png']:
            path=folder/(frame['stem']+suffix)
            if not path.exists():path.symlink_to(ROOT/'mast3r_pilot/fusion_inputs'/(frame['stem']+suffix))
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2))
    for name in ['source_manifest.json','rgb_reference_poses.json']:shutil.copy2(ROOT/'mast3r_full'/name,OUT/name)
    print('Staged',len(manifest['frames']),'late views for independent RGB registration')


if __name__=='__main__':main()
