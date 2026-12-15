"""Register new observed depth to RGB SfM poses with held-out sparse anchors."""
import argparse,json
from pathlib import Path
import cv2,numpy as np,pycolmap

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'mast3r_full'


def main():
    cv2.setNumThreads(4);model=pycolmap.Reconstruction(ROOT/'pose_full5fps/registered_model')
    images={im.name:im for im in model.images.values() if im.has_pose}
    source=json.loads((OUT/'source_manifest.json').read_text())['frames'];original=json.loads((OUT/'fusion_inputs/manifest.json').read_text())
    K=np.array(original['K']);f,cx,cy,k=model.cameras[1].params
    sourceK=np.array([[f,0,cx],[0,f,cy],[0,0,1.]])
    native=json.loads((OUT/'rgb_reference_poses.json').read_text())['poses']
    scale=json.loads((ROOT/'rgb_adapter_5fps/adapter_result.json').read_text())['world_scale_from_sfm']
    folder=OUT/'registered_inputs';folder.mkdir(exist_ok=True);accepted=[];rejected=[]
    for frame in original['frames']:
        name=source[frame['frame_id']]['source_name'];stem=frame['stem']
        if name not in images or name not in native:rejected.append(dict(name=name,reason='No registered RGB pose'));continue
        image=images[name];tf=image.cam_from_world();R=tf.rotation.matrix();t=tf.translation
        obs=[p for p in image.points2D if p.has_point3D() and model.points3D[p.point3D_id].error<2. and len(model.points3D[p.point3D_id].track.elements)>=3]
        if len(obs)<60:rejected.append(dict(name=name,reason='Too few sparse RGB anchors'));continue
        xy=np.array([p.xy for p in obs]);xyz=np.array([model.points3D[p.point3D_id].xyz for p in obs]);ids=np.array([p.point3D_id for p in obs],np.uint64)
        uv=cv2.undistortPoints(xy[:,None],sourceK,np.array([k,0,0,0,0.]),P=K)[:,0];uv=np.rint(uv).astype(int)
        z=((xyz@R.T+t)[:,2])*scale;depth=np.load(OUT/f'fusion_inputs/{stem}_depth.npy')
        h,w=depth.shape;inside=(uv[:,0]>=1)&(uv[:,0]<w-1)&(uv[:,1]>=1)&(uv[:,1]<h-1)&(z>.05)
        uv,z,ids=uv[inside],z[inside],ids[inside];pred=depth[uv[:,1],uv[:,0]]
        valid=pred>.05;z,pred,ids=z[valid],pred[valid],ids[valid]
        held=ids%5==0;train=~held
        if train.sum()<40 or held.sum()<10:rejected.append(dict(name=name,reason='Too few independent depth anchors'));continue
        ratios=z[train]/pred[train];ratio=float(np.exp(np.median(np.log(ratios))))
        consistent=abs(np.log(ratios/ratio))<.15
        if consistent.sum()<40:rejected.append(dict(name=name,reason='Scale anchor disagreement'));continue
        ratio=float(np.exp(np.median(np.log(ratios[consistent]))))
        error=abs(ratio*pred[held]-z[held])/z[held]
        median=float(np.median(error));p90=float(np.percentile(error,90))
        if median>.08 or p90>.20:rejected.append(dict(name=name,reason='Sparse depth holdout failed',median_absrel=median,p90_absrel=p90));continue
        depth=depth*ratio;depth[(depth<.05)|(depth>20)]=0;np.save(folder/f'{stem}_depth.npy',depth.astype(np.float32))
        rgb=OUT/f'fusion_inputs/{stem}_rgb.png';target=folder/f'{stem}_rgb.png'
        if not target.exists():target.symlink_to(rgb)
        accepted.append(dict(**{key:frame[key] for key in ['stem','frame_id','time','width','height']},source_name=name,
            camera_to_world=native[name]['camera_to_world'],scale_correction=ratio,training_anchors=int(consistent.sum()),heldout_anchors=int(held.sum()),
            heldout_median_absrel=median,heldout_p90_absrel=p90))
    record=dict(K=K.tolist(),frames=accepted,rejected=rejected,source='Existing RGB SfM camera/feature geometry and MASt3R depth; no depth sensor or IMU',
        acceptance=dict(min_training_anchors=40,min_heldout_anchors=10,max_median_absrel=.08,max_p90_absrel=.20),
        no_common_table_height_prior=True,no_surface_generated=True,metric_accuracy_validated=False)
    (folder/'manifest.json').write_text(json.dumps(record,indent=2))
    print('Accepted new RGB-registered depth views',len(accepted),'rejected',len(rejected),flush=True)
    if len(accepted)<6:raise ValueError('Too few independently registered depth views to expand')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=OUT);args=parser.parse_args();OUT=args.output.resolve();main()
