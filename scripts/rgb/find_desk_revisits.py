"""Find independently visible revisits using fixed-world projection and SfM track IDs."""
import csv,json
from pathlib import Path
import cv2
import numpy as np
import pycolmap
from align_local_desk import edges
from single_desk import polygon_mask,project

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'local_desk_alignment'


def main():
    cv2.setNumThreads(4)
    r=json.loads((OUT/'alignment_result.json').read_text());source=np.array(r['source_anchor_corners']);K=np.array(r['camera_k'])
    model=pycolmap.Reconstruction(ROOT/'pose_full5fps/registered_model');f,cx,cy,k=model.cameras[1].params
    by_name={im.name:im for im in model.images.values() if im.has_pose}
    times={row['name']:float(row['timestamp_seconds']) for row in csv.DictReader((ROOT/'pose_full5fps/timestamps.csv').open())}
    seed=by_name['frame_0059.jpg'];tf=np.array(next(row['camera_to_world'] for row in r['camera_poses'] if row['name']==seed.name))
    scale=json.loads((ROOT/'rgb_adapter_5fps/adapter_result.json').read_text())['world_scale_from_sfm']
    level=tf[:,:3]@seed.cam_from_world().rotation.matrix();shift=tf[:,3]-level@(seed.projection_center()*scale)
    seed_quad=project(source,[{'camera_to_world':tf}],K)[0];mask=polygon_mask(seed_quad,(1080,1920));mask=cv2.dilate(mask,np.ones((11,11),np.uint8))
    selected=[]
    for p in seed.points2D:
        if not p.has_point3D():continue
        uv=cv2.undistortPoints(p.xy.reshape(1,1,2),K,np.array([k,0,0,0,0.]),P=K)[0,0];u,v=np.rint(uv).astype(int)
        if 0<=u<1920 and 0<=v<1080 and mask[v,u]:selected.append(p.point3D_id)
    identities=set(selected);rows=[]
    for im in by_name.values():
        if 27.5<=times[im.name]<=31:continue
        pose=np.column_stack((level@im.cam_from_world().rotation.matrix().T,level@(im.projection_center()*scale)+shift))
        camera=(source-pose[:,3])@pose[:,:3]
        if np.min(camera[:,2])<=.01:continue
        quad=project(source,[{'camera_to_world':pose}],K)[0]
        if np.min(quad)<6 or np.max(quad[:,0])>1914 or np.max(quad[:,1])>1074 or abs(cv2.contourArea(quad.astype(np.float32)))<3000:continue
        shared=[p for p in im.points2D if p.has_point3D() and p.point3D_id in identities]
        oldray=source.mean(0)-tf[:,3];newray=source.mean(0)-pose[:,3]
        angle=float(np.degrees(np.arccos(np.clip(oldray@newray/np.linalg.norm(oldray)/np.linalg.norm(newray),-1,1))))
        rows.append(dict(name=im.name,time=times[im.name],camera_to_world=pose.tolist(),quad=quad.tolist(),shared_seed_tracks=len(shared),angle=angle))
    rows.sort(key=lambda row:-row['shared_seed_tracks']);found=[]
    for row in rows:
        image=cv2.imread(str(ROOT/'pose_full5fps/images'/row['name']));image=cv2.undistort(image,K,np.array([k,0,0,0,0.]),None,K)
        detected=edges(image,np.array(row['quad']))
        row['RGB_contour_found']=detected is not None
        if detected is not None:
            row['observed_corners']=detected[0].tolist();row['iou']=detected[1]['tracking_iou']
            cv2.polylines(image,[np.rint(row['quad']).astype(int)],True,(0,0,255),3)
            cv2.polylines(image,[np.rint(detected[0]).astype(int)],True,(20,220,20),3)
            cv2.putText(image,f'{row["time"]:.2f}s {row["angle"]:.1f}deg shared={row["shared_seed_tracks"]}',(20,50),0,1,(0,220,255),2)
            (OUT/'revisits').mkdir(exist_ok=True);cv2.imwrite(str(OUT/'revisits'/row['name']),cv2.resize(image,(1280,720)))
            found.append(row)
    report=dict(seed_shared_track_candidates=len(identities),projected_candidates=rows,detected_revisits=found)
    (OUT/'revisits.json').write_text(json.dumps(report,indent=2))
    print('SEED_TRACKS',len(identities),'PROJECTION_CANDIDATES',len(rows),'DETECTED',len(found))
    for row in found:print(row['name'],round(row['time'],2),row['shared_seed_tracks'],round(row['angle'],2),round(row['iou'],2))


if __name__=='__main__':main()
