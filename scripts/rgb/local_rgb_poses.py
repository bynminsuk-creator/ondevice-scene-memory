"""Local extra RGB poses from fixed SfM points, excluding target desk region."""
import csv
import json
from pathlib import Path
import cv2
import numpy as np
import pycolmap

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'local_desk_alignment';IMAGES=OUT/'extra_rgb'


def main():
    cv2.setNumThreads(4);cv2.setRNGSeed(0);IMAGES.mkdir(exist_ok=True)
    model=pycolmap.Reconstruction(ROOT/'pose_full5fps/registered_model')
    f,cx,cy,radial=model.cameras[1].params
    K=np.array([[f,0,cx],[0,f,cy],[0,0,1.]]);dist=np.array([radial,0,0,0,0.])
    times={r['name']:float(r['timestamp_seconds']) for r in csv.DictReader((ROOT/'pose_full5fps/timestamps.csv').open())}
    references=[im for im in model.images.values() if im.has_pose and 27.5<times[im.name]<31]
    cache={}
    for im in references:
        obs=[p for p in im.points2D if p.has_point3D() and model.points3D[p.point3D_id].error<2.5
             and (p.xy[0]>850 or p.xy[1]<400)]
        gray=cv2.imread(str(ROOT/'pose_full5fps/images'/im.name),cv2.IMREAD_GRAYSCALE)
        cache[im.name]=(gray,np.array([p.xy for p in obs],np.float32)[:,None],np.array([p.point3D_id for p in obs],np.uint64))
    cap=cv2.VideoCapture(str(ROOT.parent/'영상/IMG_6077.mov'));cap.set(cv2.CAP_PROP_POS_FRAMES,840)
    results=[];rejected=[]
    for idx in range(840,914):
        ok,image=cap.read()
        if not ok:break
        stamp=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
        if idx%3:continue
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);candidates={}
        nearest=sorted(references,key=lambda im:abs(times[im.name]-stamp))[:3]
        for im in nearest:
            previous,points,ids=cache[im.name]
            next_points,status,_=cv2.calcOpticalFlowPyrLK(previous,gray,points,None,winSize=(31,31),maxLevel=4)
            back,back_status,_=cv2.calcOpticalFlowPyrLK(gray,previous,next_points,None,winSize=(31,31),maxLevel=4)
            valid=(status[:,0]>0)&(back_status[:,0]>0)&(np.linalg.norm(back[:,0]-points[:,0],axis=1)<.7)
            for pid,uv in zip(ids[valid],next_points[valid,0]):
                if uv[0]>850 or uv[1]<400:candidates.setdefault(int(pid),[]).append(uv)
        ids=[];uvs=[]
        for pid,uv in candidates.items():
            if len(uv)<2:continue
            uv=np.array(uv);center=np.median(uv,axis=0)
            if np.max(np.linalg.norm(uv-center,axis=1))>1.5:continue
            ids.append(pid);uvs.append(center)
        xyz=np.array([model.points3D[pid].xyz for pid in ids]);uv=np.array(uvs,dtype=float)
        if len(xyz)<80:
            rejected.append(dict(index=idx,time=stamp,reason='insufficient independently tracked points',count=len(xyz)));continue
        # The holdout split concerns camera localization, independent of desk corners.
        held=np.arange(len(xyz))%4==0;train=~held
        ok,rv,tv,inliers=cv2.solvePnPRansac(xyz[train],uv[train],K,dist,iterationsCount=500,reprojectionError=2.5,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
        if not ok or inliers is None or len(inliers)<60:
            rejected.append(dict(index=idx,time=stamp,reason='PnP failed'));continue
        fit_ids=np.flatnonzero(train)[inliers[:,0]]
        rv,tv=cv2.solvePnPRefineLM(xyz[fit_ids],uv[fit_ids],K,dist,rv,tv)
        projected=cv2.projectPoints(xyz[held],rv,tv,K,dist)[0][:,0]
        error=np.linalg.norm(projected-uv[held],axis=1)
        good=error<3.
        if good.mean()<.8 or np.median(error)>1.5:
            rejected.append(dict(index=idx,time=stamp,reason='camera feature holdout failed',median=float(np.median(error))));continue
        R=cv2.Rodrigues(rv)[0];center=(-R.T@tv).ravel()
        nearest_center=nearest[0].projection_center()
        if np.linalg.norm(center-nearest_center)>.12:
            rejected.append(dict(index=idx,time=stamp,reason='camera jump'));continue
        name=f'local_f{idx:06d}.jpg';cv2.imwrite(str(IMAGES/name),image,[cv2.IMWRITE_JPEG_QUALITY,95])
        results.append(dict(name=name,time=stamp,image_path=str(IMAGES/name),center_sfm=center.tolist(),rotation_camera_to_sfm=R.T.tolist(),
            matched_points=len(xyz),inliers=len(inliers),camera_holdout_points=int(held.sum()),camera_holdout_median_px=float(np.median(error)),
            camera_holdout_p90_px=float(np.percentile(error,90)),camera_holdout_inlier_ratio=float(good.mean()),
            reference_views=[im.name for im in nearest],target_region_excluded=True))
        print(name,round(stamp,3),len(inliers),round(float(np.median(error)),3),flush=True)
    cap.release()
    (OUT/'extra_poses.json').write_text(json.dumps(dict(frames=results,rejected=rejected,original_map_modified=False,
        camera_interpolation=False,depth_used=False,target_desk_used_for_camera_pose=False,excluded_region='x <= 850 and y >= 400'),indent=2))
    print('POSES',len(results),'REJECTED',len(rejected),flush=True)


if __name__=='__main__':main()
