"""Reconstruct one individually tracked tabletop from RGB edges alone.

No predicted depth or shared desk-height prior is read. Image-space tracking
and straight-edge detection precede the 3D fit. Whole frames are withheld from
fitting and used for reprojection validation. Scale comes from the existing
RGB camera trajectory and is not independently measured.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'single_desk';OUT.mkdir(exist_ok=True)


def polygon_mask(quad,shape):
    mask=np.zeros(shape,np.uint8);cv2.fillConvexPoly(mask,np.rint(quad).astype(np.int32),1)
    return mask


def order_quad(quad,prediction):
    candidates=[np.roll(v,n,axis=0) for v in (quad,quad[::-1]) for n in range(4)]
    return min(candidates,key=lambda q:float(np.sum((q-prediction)**2)))


def intersect_lines(a,b):
    cross=np.cross(a,b)
    if abs(cross[2])<1e-8:raise ValueError('Parallel image edges')
    return cross[:2]/cross[2]


def detect_quad(image,prediction,contours=None):
    h,w=image.shape[:2]
    if contours is None:
        white=((image.min(2)>185)&(np.ptp(image.astype(np.int16),axis=2)<45)).astype(np.uint8)
        white=cv2.morphologyEx(white,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        white=cv2.morphologyEx(white,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        contours,_=cv2.findContours(white,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    expected=polygon_mask(prediction,(h,w));expected_area=expected.sum()
    candidates=[]
    for contour in contours:
        area=cv2.contourArea(contour)
        if area<3000 or not .35<area/max(expected_area,1)<2.5:continue
        x,y,bw,bh=cv2.boundingRect(contour)
        if x<5 or y<5 or x+bw>w-5 or y+bh>h-5:continue
        center=np.array([x+bw/2,y+bh/2])
        if np.linalg.norm(center-prediction.mean(0))>np.linalg.norm(np.ptp(prediction,axis=0))*.4:continue
        component=np.zeros((h,w),np.uint8);cv2.drawContours(component,[contour],-1,1,-1)
        overlap=(component&expected).sum()/max((component|expected).sum(),1)
        if overlap<.30:continue
        hull=cv2.convexHull(contour)
        rough=None
        for epsilon in [.015,.02,.025,.03,.04]:
            approximation=cv2.approxPolyDP(hull,epsilon*cv2.arcLength(hull,True),True)
            if len(approximation)==4:
                rough=order_quad(approximation[:,0].astype(float),prediction);break
        if rough is None:continue
        lines=[];errors=[]
        # The front edge is slightly concave, and the pen tray makes another
        # notch. A rectangle approximates the convex outer envelope; these are
        # virtual corners, not measurements of the rounded physical corners.
        hull_border=np.zeros((h,w),np.uint8)
        cv2.polylines(hull_border,[hull],True,1,1)
        yy,xx=np.where(hull_border>0);points=np.column_stack((xx,yy)).astype(float)
        for a,b in zip(rough,np.roll(rough,-1,axis=0)):
            direction=b-a;length=np.linalg.norm(direction);unit=direction/length
            along=(points-a)@unit
            distance=np.abs((points-a)@np.array([-unit[1],unit[0]]))
            select=(along>.13*length)&(along<.87*length)&(distance<min(30,max(12,.12*length)))
            if select.sum()<20:break
            vx,vy,cx,cy=cv2.fitLine(points[select].astype(np.float32),cv2.DIST_HUBER,0,.01,.01).ravel()
            line=np.array([-vy,vx,vy*cx-vx*cy]);lines.append(line)
            errors.append(float(np.median(abs(points[select]@line[:2]+line[2]))))
        if len(lines)!=4:continue
        try:quad=np.array([intersect_lines(lines[(i-1)%4],lines[i]) for i in range(4)])
        except ValueError:continue
        if np.max(np.linalg.norm(quad-rough,axis=1))>60:continue
        if not cv2.isContourConvex(quad.astype(np.float32)):continue
        candidates.append((overlap,quad,errors))
    if not candidates:return None
    overlap,quad,errors=max(candidates,key=lambda x:x[0])
    return quad,dict(tracking_iou=float(overlap),edge_median_error_px=errors)


def predict_quad(previous,current,quad):
    point=quad.astype(np.float32)[:,None]
    followed,status,_=cv2.calcOpticalFlowPyrLK(previous,current,point,None,
        winSize=(41,41),maxLevel=4,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,40,.01))
    back,back_status,_=cv2.calcOpticalFlowPyrLK(current,previous,followed,None,
        winSize=(41,41),maxLevel=4,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,40,.01))
    valid=(status[:,0]>0)&(back_status[:,0]>0)&(np.linalg.norm(back[:,0]-quad,axis=1)<1.)
    if valid.sum()>=2:
        shift=np.median(followed[valid,0]-quad[valid],axis=0)
        prediction=quad+shift
        prediction[valid]=followed[valid,0]
        return prediction,int(valid.sum())
    return quad.copy(),int(valid.sum())


def project(points,frames,k):
    result=[]
    for frame in frames:
        tf=np.array(frame['camera_to_world']);camera=(points-tf[:,3])@tf[:,:3]
        if np.any(camera[:,2]<=.01):
            # Keep least-squares residual finite even during a failed trial step.
            camera[:,2]=np.maximum(camera[:,2],.01)
        pixel=camera@k.T
        result.append(pixel[:,:2]/pixel[:,2,None])
    return np.array(result)


def triangulate(corners,frames,k):
    output=[]
    for corner in range(4):
        rows=[]
        for quad,frame in zip(corners,frames):
            tf=np.array(frame['camera_to_world']);rotation=tf[:,:3].T
            p=k@np.column_stack((rotation,-rotation@tf[:,3]))
            u,v=quad[corner];rows.extend((u*p[2]-p[0],v*p[2]-p[1]))
        _,_,vt=np.linalg.svd(np.array(rows));point=vt[-1];output.append(point[:3]/point[3])
    return np.array(output)


SIGNS=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])


def rectangle_points(parameters):
    center=parameters[:3];rotation=Rotation.from_rotvec(parameters[3:6]).as_matrix()
    sides=np.exp(parameters[6:8])
    return center+(SIGNS*sides/2)@rotation[:,:2].T


def rectangle_initial(points):
    center=points.mean(0)
    x=(points[1]-points[0]+points[2]-points[3])/2
    y=(points[3]-points[0]+points[2]-points[1])/2
    sx=np.linalg.norm(x);sy=np.linalg.norm(y)
    x/=sx;y-=x*(x@y);y/=np.linalg.norm(y);z=np.cross(x,y)
    rotation=np.column_stack((x,y,z))
    return np.r_[center,Rotation.from_matrix(rotation).as_rotvec(),np.log([sx,sy])]


def fit_rectangle(observations,frames,k):
    initial=triangulate(observations,frames,k)
    free=least_squares(lambda p:(project(p.reshape(4,3),frames,k)-observations).ravel(),
        initial.ravel(),loss='huber',f_scale=2.,max_nfev=300)
    parameters=rectangle_initial(free.x.reshape(4,3))
    fitted=least_squares(lambda p:(project(rectangle_points(p),frames,k)-observations).ravel(),
        parameters,loss='huber',f_scale=2.,max_nfev=300)
    return rectangle_points(fitted.x),free.x.reshape(4,3),fitted.x


def main():
    cv2.setNumThreads(4)
    model=pycolmap.Reconstruction(ROOT/'pose_refined/registered_model')
    camera=model.cameras[1];f,cx,cy,radial=camera.params
    k=np.array([[f,0,cx],[0,f,cy],[0,0,1.]])
    adapter=json.loads((ROOT/'rgb_adapter_refined/adapter_result.json').read_text())
    frames=[f for f in adapter['frames_detail'] if 12<=f['time']<=18]
    seed=next(i for i,f in enumerate(frames) if f['name']=='frame_0030.jpg')
    images=[]
    for frame in frames:
        image=cv2.imread(str(ROOT/'pose_full5fps/images'/frame['name']))
        if image is None:raise RuntimeError(f'Missing original RGB {frame["name"]}')
        images.append(cv2.undistort(image,k,np.array([radial,0,0,0,0.]),None,k))
    gray=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in images]
    # Chosen once in the displayed RGB seed. It is a search polygon, not a 3D
    # label or a set of corners reused as if they were independent measurements.
    seed_guess=np.array([[574,210],[828,208],[914,309],[600,311]],float)*2
    detected=detect_quad(images[seed],seed_guess)
    if detected is None:raise RuntimeError('Cannot independently detect the selected seed tabletop')
    observations={seed:dict(corners=detected[0],**detected[1],tracked_corners=4)}
    missing=[]
    for direction in (-1,1):
        previous=seed
        for i in range(seed+direction,-1 if direction<0 else len(frames),direction):
            predicted,tracked=predict_quad(gray[previous],gray[i],observations[previous]['corners'])
            detected=detect_quad(images[i],predicted)
            if detected is None:
                missing.append(dict(name=frames[i]['name'],time=frames[i]['time'],reason='RGB tabletop contour not fully visible or association failed'))
                # Never jump past an untracked frame to another similar desk.
                break
            observations[i]=dict(corners=detected[0],**detected[1],tracked_corners=tracked)
            previous=i
    selected=sorted(observations)
    if len(selected)<8:raise RuntimeError(f'Only {len(selected)} tracked views; cannot validate a tabletop')
    # Freeze the split by chronological ordinal before any 3D residual is known.
    held=[i for ordinal,i in enumerate(selected) if ordinal%3==1]
    train=[i for i in selected if i not in held]
    corners=np.array([observations[i]['corners'] for i in train])
    rectangle,free,parameters=fit_rectangle(corners,[frames[i] for i in train],k)
    predicted=project(rectangle,[frames[i] for i in selected],k)
    per_frame=[]
    (OUT/'overlays').mkdir(exist_ok=True)
    for i,projection in zip(selected,predicted):
        observed=observations[i]['corners'];error=np.linalg.norm(projection-observed,axis=1)
        image=images[i].copy()
        cv2.polylines(image,[np.rint(observed).astype(np.int32)],True,(40,220,40),3)
        cv2.polylines(image,[np.rint(projection).astype(np.int32)],True,(255,60,220),3)
        for n,(a,b) in enumerate(zip(observed,projection)):
            cv2.line(image,tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int)),(0,220,255),2)
            cv2.putText(image,str(n),tuple(np.rint(a+[5,-8]).astype(int)),cv2.FONT_HERSHEY_SIMPLEX,.8,(40,220,40),2)
        split='HELD OUT' if i in held else 'FIT'
        cv2.putText(image,f'{frames[i]["time"]:.3f}s  {split}  median {np.median(error):.2f}px',
            (30,55),cv2.FONT_HERSHEY_SIMPLEX,1.1,(30,220,255),2)
        cv2.imwrite(str(OUT/'overlays'/frames[i]['name']),cv2.resize(image,(1280,720)))
        per_frame.append(dict(name=frames[i]['name'],time=frames[i]['time'],held_out=i in held,
            observed_corners=observed.tolist(),projected_corners=projection.tolist(),corner_errors_px=error.tolist(),
            **{k:v for k,v in observations[i].items() if k!='corners'}))
    train_error=np.concatenate([r['corner_errors_px'] for r in per_frame if not r['held_out']])
    held_error=np.concatenate([r['corner_errors_px'] for r in per_frame if r['held_out']])
    centers=np.array([f['camera_to_world'] for f in frames])[:,:,3]
    baseline=float(max(np.linalg.norm(centers[a]-centers[b]) for a in selected for b in selected))
    rays=rectangle[None]-centers[selected,None]
    rays/=np.linalg.norm(rays,axis=2,keepdims=True)
    cosine=np.einsum('ikc,jkc->ijk',rays,rays)
    corner_parallax=np.max(np.degrees(np.arccos(np.clip(cosine,-1,1))),axis=(0,1))
    positive=all(np.all(((rectangle-np.array(frames[i]['camera_to_world'])[:,3])@
        np.array(frames[i]['camera_to_world'])[:,:3])[:,2]>.01) for i in selected)
    accepted=(len(train)>=8 and len(held)>=4 and baseline>=.3 and np.min(corner_parallax)>=2
        and positive and np.median(held_error)<=4 and np.percentile(held_error,95)<=10)
    report=dict(status='passed' if accepted else 'failed_validation',input='Original iPhone RGB, undistorted with fitted camera model',
        object='Rectangular outer-envelope approximation of one rounded/concave tabletop selected in frame_0030.jpg; no legs or hidden faces inferred',
        original_resolution=[1920,1080],seed_frame=frames[seed]['name'],tracked_views=len(selected),fit_views=len(train),held_out_views=len(held),
        fit_median_px=float(np.median(train_error)),fit_p95_px=float(np.percentile(train_error,95)),
        held_out_median_px=float(np.median(held_error)),held_out_p95_px=float(np.percentile(held_error,95)),
        accepted=bool(accepted),acceptance=dict(min_fit_frames=8,min_held_out_frames=4,min_baseline_estimated_units=.3,
            min_corner_parallax_degrees=2,max_held_out_median_px=4,max_held_out_p95_px=10),
        corner_max_parallax_degrees=corner_parallax.tolist(),all_corners_in_front_of_cameras=bool(positive),
        estimated_camera_baseline=baseline,dimensions_estimated_units=np.exp(parameters[6:8]).tolist(),
        rectangle_vertices=rectangle.tolist(),unconstrained_vertices=free.tolist(),camera_k=k.tolist(),
        camera_poses=[dict(name=frames[i]['name'],time=frames[i]['time'],camera_to_world=frames[i]['camera_to_world']) for i in selected],
        frames=per_frame,tracking_stops=missing,depth_prediction_used=False,depth_sensor=False,imu=False,
        camera_poses_jointly_refitted=False,common_table_height_prior=False,metric_scale_measured=False,
        note='Held-out RGB frame corners validate this one approximate rectangle only; not full-room accuracy or measured dimensions')
    (OUT/'result.json').write_text(json.dumps(report,indent=2))
    mesh_name='tabletop.obj' if accepted else 'candidate_tabletop.obj'
    mesh=''.join('v '+' '.join(f'{v:.9f}' for v in point)+'\n' for point in rectangle)
    face_normal=np.cross(rectangle[1]-rectangle[0],rectangle[2]-rectangle[0])
    toward_cameras=np.mean(centers[selected],axis=0)-rectangle.mean(0)
    if face_normal@toward_cameras<0:
        mesh+='f 1 3 2\nf 1 4 3\n'
    else:
        mesh+='f 1 2 3\nf 1 3 4\n'
    (OUT/mesh_name).write_text(mesh)
    print(json.dumps({k:v for k,v in report.items() if k not in ('frames','camera_poses')},indent=2),flush=True)


if __name__=='__main__':main()
