"""Read every encoded pilot frame; require identical RGB, poses and timestamps."""
import json
from pathlib import Path
import cv2
import numpy as np
from evaluate_video_pilot import OUT, ROOT, VARIANTS
from export_stream import HEADER


def main():
    manifest=json.loads((OUT/'inputs.json').read_text())['frames']
    reference={f['name']:f for f in json.loads((ROOT/'rgb_adapter_refined/adapter_result.json').read_text())['frames_detail']}
    streams=[(OUT/variant/'iphone_rgb.mmf').open('rb') for variant in VARIANTS]
    try:
        previous=-1.
        for seq,frame in enumerate(manifest):
            headers=[];colors=[]
            assert frame['time']>previous;previous=frame['time']
            for variant,stream in zip(VARIANTS,streams):
                header=stream.read(HEADER.size);values=HEADER.unpack(header)
                assert values[:5]==(b'MMF1',176,64,1,seq)
                assert values[5]==frame['time']
                assert values[-4:-2]==(640,360)
                assert np.array_equal(np.array(values[6:18]).reshape(3,4),reference[frame['name']]['camera_to_world'])
                rgb=stream.read(640*360*3);raw=stream.read(640*360*2)
                assert len(rgb)==640*360*3 and len(raw)==640*360*2
                expected=cv2.imread(str(OUT/variant/f'depth_estimated_mm/{Path(frame["name"]).stem}.png'),cv2.IMREAD_UNCHANGED)
                assert raw==expected.astype('<u2').tobytes()
                headers.append(header);colors.append(rgb)
            assert len(set(headers))==1 and len(set(colors))==1
        assert all(not stream.read(1) for stream in streams)
    finally:
        for stream in streams:stream.close()
    result=dict(frames_per_variant=len(manifest),variants=VARIANTS,identical_headers_rgb=True,
                exact_reference_poses=True,exact_png_depth_payload=True,checks_passed=True)
    (OUT/'stream_validation.json').write_text(json.dumps(result,indent=2));print(result)


if __name__=='__main__':main()
