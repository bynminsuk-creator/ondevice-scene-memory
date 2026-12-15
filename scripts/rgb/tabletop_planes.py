"""Use RGB corner tracks to constrain observed, white horizontal tabletops.

Blank tabletop interiors have few SIFT anchors. A correction fitted mostly on
floor texture can degrade them. Track tabletop boundary/corner features in RGB,
triangulate with the refined camera poses, and estimate their common horizontal
height. The shared-height assumption is explicit and restricted to this room's
matching desks. Existing pixels alone are regularized; holes are never filled.
"""
import argparse
import json
import struct
from pathlib import Path

import cv2
import numpy as np

HEADER=struct.Struct('<4sIIIQd12d4dIIfI')


def rays(k,h,w):
    yy,xx=np.mgrid[:h,:w];fx,fy,cx,cy=k
    return np.stack(((xx-cx)/fx,(yy-cy)/fy,np.ones_like(xx)),axis=-1).astype(np.float32)


def tabletop_mask(depth,rgb,frame):
    tf=np.array(frame['camera_to_world'],np.float32)
    ray=rays(frame['k'],*depth.shape)
    points=(ray*depth[...,None])@tf[:,:3].T+tf[:,3]
    dx=np.zeros_like(points);dy=np.zeros_like(points)
    dx[:,1:-1]=points[:,2:]-points[:,:-2]
    dy[1:-1]=points[2:]-points[:-2]
    normals=np.cross(dx,dy);normal_z=np.abs(normals[:,:,2])/np.maximum(np.linalg.norm(normals,axis=2),1e-8)
    white=(rgb.min(2)>150)&(np.ptp(rgb.astype(float),axis=2)<45)
    seed=(white&(points[:,:,2]>.38)&(points[:,:,2]<1.1)&(depth>.3)&(normal_z>.75)).astype(np.uint8)
    seed=cv2.morphologyEx(seed,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    count,seed_labels,stats,_=cv2.connectedComponentsWithStats(seed,8)
    seed=np.isin(seed_labels,[i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>=160])
    # Classify an RGB region using its median geometry. Per-pixel normal gates
    # fragment a warped tabletop and leave a second copy of its rejected pixels.
    mask=cv2.morphologyEx(white.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    accepted=[]
    for label in range(1,count):
        if stats[label,cv2.CC_STAT_AREA]<160:continue
        region=(labels==label)&(depth>.3)
        if region.sum()<100:continue
        median_height=float(np.median(points[:,:,2][region]))
        if .38<median_height<1.1 and np.median(normal_z[region])>.75:
            accepted.append(label)
    return np.isin(labels,accepted),labels,points,seed


def projection(frame):
    fx,fy,cx,cy=frame['k'];k=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    tf=np.array(frame['camera_to_world']);r=tf[:,:3].T
    return k@np.column_stack((r,-r@tf[:,3]))


def regularize_tabletop(depth,prior,mask,frame,height):
    tf=np.array(frame['camera_to_world']);ray=rays(frame['k'],*depth.shape)
    denominator=ray@tf[2,:3]
    z=(height-tf[2,3])/np.where(abs(denominator)>1e-4,denominator,np.nan)
    prior_height=(ray*prior[...,None])@tf[2,:3]+tf[2,3]
    interior=cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    use=interior&(depth>.2)&np.isfinite(z)&(z>.3)&(z<6)&(np.abs(prior_height-height)<.28)
    corrected=np.where(use,z,depth).astype(np.float32)
    boundary=cv2.dilate(use.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)&~use
    corrected[boundary&(np.abs(prior_height-height)>.06)&mask]=0
    corrected[mask&(depth>.2)&~use&(np.abs(prior_height-height)>.28)]=0
    return corrected,use


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();out=args.out
    adapter=json.loads((out/'adapter_result.json').read_text());frames=adapter['frames_detail']
    cv2.setNumThreads(4)
    images=[cv2.imread(str(out/'rgb'/f['name'])) for f in frames]
    grays=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in images]
    depth=[np.load(out/'depth_consistent'/f'{Path(f["name"]).stem}.npy') for f in frames]
    # Detection uses the smooth spatial prior so free-space rejection cannot
    # fragment one physical tabletop into many tiny candidate components.
    priors=[np.load(out/'depth_spatial'/f'{Path(f["name"]).stem}.npy') for f in frames]
    masks=[];seed_masks=[]
    for d,im,f in zip(priors,images,frames):
        mask,_,_,seed=tabletop_mask(d,im,f)
        masks.append(mask);seed_masks.append(seed)
    times=np.array([f['time'] for f in frames]);poses=np.array([f['camera_to_world'] for f in frames])
    projections=[projection(f) for f in frames]
    anchors=[];pair_stats=[];cv2.setNumThreads(4)
    for i in range(0,len(frames),2):
        candidates=[]
        for delta in [.8,1.4]:
            j=int(np.argmin(abs(times-(times[i]+delta))))
            if j==i or j in candidates:continue
            baseline=np.linalg.norm(poses[i,:,3]-poses[j,:,3])
            if .12<baseline<1.5:candidates.append(j)
        seed_mask=cv2.dilate(seed_masks[i].astype(np.uint8),np.ones((5,5),np.uint8))*255
        corners=cv2.goodFeaturesToTrack(grays[i],maxCorners=500,qualityLevel=.008,minDistance=5,
                                       mask=seed_mask,blockSize=5)
        if corners is None:continue
        for j in candidates:
            follow,status,_=cv2.calcOpticalFlowPyrLK(grays[i],grays[j],corners,None,
                winSize=(31,31),maxLevel=4,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,40,.01))
            back,status_back,_=cv2.calcOpticalFlowPyrLK(grays[j],grays[i],follow,None,
                winSize=(31,31),maxLevel=4,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,40,.01))
            xy=corners[:,0];other=follow[:,0];fb=np.linalg.norm(back[:,0]-xy,axis=1)
            ok=(status[:,0]>0)&(status_back[:,0]>0)&(fb<.6)
            ui=np.rint(xy).astype(int);uj=np.rint(other).astype(int)
            ok&=(ui[:,0]>=0)&(ui[:,0]<640)&(ui[:,1]>=0)&(ui[:,1]<360)
            ok&=(uj[:,0]>=0)&(uj[:,0]<640)&(uj[:,1]>=0)&(uj[:,1]<360)
            valid=np.flatnonzero(ok)
            if len(valid)==0:continue
            white=images[i][ui[valid,1],ui[valid,0]]
            close_j=cv2.dilate(seed_masks[j].astype(np.uint8),np.ones((7,7),np.uint8))
            valid=valid[(white.min(1)>145)&(np.ptp(white.astype(float),axis=1)<50)&
                (close_j[uj[valid,1],uj[valid,0]]>0)]
            if len(valid)==0:continue
            world=cv2.triangulatePoints(projections[i],projections[j],xy[valid].T.astype(float),other[valid].T.astype(float))
            world=(world[:3]/world[3]).T
            camera_i=(world-poses[i,:,3])@poses[i,:,:3]
            camera_j=(world-poses[j,:,3])@poses[j,:,:3]
            vi=world-poses[i,:,3];vj=world-poses[j,:,3]
            cosine=np.sum(vi*vj,axis=1)/np.maximum(np.linalg.norm(vi,axis=1)*np.linalg.norm(vj,axis=1),1e-8)
            angle=np.degrees(np.arccos(np.clip(cosine,-1,1)))
            projected_i=np.column_stack((world,np.ones(len(world))))@projections[i].T
            projected_j=np.column_stack((world,np.ones(len(world))))@projections[j].T
            error=np.maximum(np.linalg.norm(projected_i[:,:2]/projected_i[:,2,None]-xy[valid],axis=1),
                np.linalg.norm(projected_j[:,:2]/projected_j[:,2,None]-other[valid],axis=1))
            good=(camera_i[:,2]>.3)&(camera_i[:,2]<6)&(camera_j[:,2]>.3)&(camera_j[:,2]<6)
            good&=(angle>1.5)&(error<.8)&(world[:,2]>.4)&(world[:,2]<1.15)
            for xyz,err in zip(world[good],error[good]):
                anchors.append(dict(xyz=xyz.tolist(),source=i,target=j,reprojection_error=float(err)))
            pair_stats.append(dict(source=i,target=j,anchors=int(good.sum())))
    if len(anchors)<40:raise RuntimeError('Insufficient RGB tabletop corner triangulations')
    xyz=np.array([a['xyz'] for a in anchors]);heights=xyz[:,2]
    hist,edges=np.histogram(heights,bins=np.arange(.4,1.16,.01))
    smoothed=np.convolve(hist,np.ones(5),mode='same');peak=int(np.argmax(smoothed))
    initial=(edges[peak]+edges[peak+1])/2
    inliers=np.abs(heights-initial)<.04
    height=float(np.median(heights[inliers]))
    if inliers.sum()<30:raise RuntimeError('No sufficiently supported common tabletop plane')
    independent=len(set(a['source'] for a,keep in zip(anchors,inliers) if keep))
    spatial_span=np.ptp(xyz[inliers,:2],axis=0)
    if independent<8 or max(spatial_span)<2:
        raise RuntimeError('Common-height prior lacks enough independent views or room coverage')
    directory=out/'depth_planar';directory.mkdir(exist_ok=True)
    pngs=out/'depth_planar_mm';pngs.mkdir(exist_ok=True)
    records=[]
    with (out/'iphone_rgb.mmf').open('rb') as original,(out/'iphone_rgb_planar.mmf').open('wb') as stream:
        for i,f in enumerate(frames):
            corrected,use=regularize_tabletop(depth[i],priors[i],masks[i],f,height)
            encoded=np.rint(np.clip(corrected,0,10)*1000).astype('<u2')
            stem=Path(f['name']).stem;np.save(directory/f'{stem}.npy',corrected)
            cv2.imwrite(str(pngs/f'{stem}.png'),encoded)
            header=original.read(176);values=HEADER.unpack(header);w,h=values[-4:-2]
            if values[4]!=i:raise ValueError('Frame order mismatch')
            rgb_bytes=original.read(w*h*3);old_depth=original.read(w*h*2)
            if len(old_depth)!=w*h*2:raise EOFError('Truncated RGB stream')
            stream.write(header);stream.write(rgb_bytes);stream.write(encoded.tobytes())
            records.append(dict(name=f['name'],changed_fraction=float(use.mean())))
    report=dict(method='Horizontal common-height desk prior fitted to RGB optical-flow corner triangulations',
        assumption='Matching classroom desk tops share a horizontal plane; this is a structural prior, not a measurement',
        height_estimated_units=height,triangulated_corner_observations=len(anchors),
        height_inliers=int(inliers.sum()),height_inlier_mad=float(np.median(abs(heights[inliers]-height))),
        independent_source_frames=independent,anchor_room_span=spatial_span.tolist(),
        anchors=anchors,frames=records,invalid_pixels_filled=False,metric_accuracy_validated=False)
    (out/'tabletop_result.json').write_text(json.dumps(report,indent=2))
    print('COMPLETE',json.dumps({k:v for k,v in report.items() if k not in ('frames','anchors')}),flush=True)


if __name__=='__main__':main()
