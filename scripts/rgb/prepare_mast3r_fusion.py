"""Export final optimized MASt3R RGB/depth views for geometry fusion."""
import argparse,json,sys,os
from pathlib import Path
import cv2,numpy as np,torch,yaml
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'mast3r_pilot'
sys.path.insert(0,str(ROOT/'external/MASt3R-SLAM'))
from mast3r_slam.config import load_config
from mast3r_slam.dataloader import Intrinsics


def main():
    os.chdir(ROOT/'external/MASt3R-SLAM')
    load_config(str(OUT/'config.yaml'))
    calib=yaml.safe_load((OUT/'intrinsics.yaml').read_text())
    camera=Intrinsics.from_calib(512,calib['width'],calib['height'],calib['calibration'])
    data=torch.load(OUT/'run/rgb_keyframes.pt',map_location='cpu',weights_only=False)
    result=json.loads((OUT/'result.json').read_text());alignment=result['coordinate_alignment']
    factor=alignment['scale'];rotation=np.array(alignment['rotation']);translation=np.array(alignment['translation'])
    folder=OUT/'fusion_inputs';folder.mkdir(exist_ok=True);frames=[]
    for index,row in enumerate(data):
        pose=row['sim3'].reshape(-1);R=rotation@Rotation.from_quat(pose[3:7]).as_matrix();center=factor*rotation@pose[:3]+translation
        rgb=row['rgb'];h,w=rgb.shape[:2];depth=row['xyz'][:,2].reshape(h,w)*pose[7]*factor
        confidence=row['confidence'].reshape(h,w)
        valid=np.isfinite(depth)&(depth>.05)&(depth<20)&(confidence>1.5)
        # Do not fuse pixels across large depth discontinuities.
        edge=np.zeros_like(valid)
        for axis in [0,1]:
            delta=abs(depth-np.roll(depth,1,axis=axis))
            edge|=delta>(.05+.02*depth)
        edge=cv2.dilate(edge.astype(np.uint8),np.ones((3,3),np.uint8))>0
        valid&=~edge;valid[[0,-1],:]=False;valid[:,[0,-1]]=False;depth[~valid]=0
        stem=f'{index:03d}';np.save(folder/f'{stem}_depth.npy',depth.astype(np.float32))
        cv2.imwrite(str(folder/f'{stem}_rgb.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        frames.append(dict(stem=stem,frame_id=row['frame_id'],time=row['timestamp'],width=w,height=h,
                           camera_to_world=np.column_stack((R,center)).tolist(),valid_depth_pixels=int(valid.sum())))
    (folder/'manifest.json').write_text(json.dumps(dict(K=camera.K_frame.tolist(),frames=frames,confidence_threshold=1.5,
        sensor_depth=False,imu=False,world_gauge='Single similarity into original native viewer gauge; not measured meters'),indent=2))
    print('Prepared optimized RGB/depth maps',len(frames))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=OUT);args=parser.parse_args();OUT=args.output.resolve();main()
