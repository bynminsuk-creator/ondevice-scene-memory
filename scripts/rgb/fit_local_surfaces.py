"""Fit two independent observed tabletop surfaces, retaining real RGB outlines."""
import json
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'local_surface_rebuild'


def project(points,pose,K):
    camera=(points-pose[:,3])@pose[:,:3]
    uv=camera@K.T
    return uv[:,:2]/np.maximum(uv[:,2,None],1e-8),camera[:,2]


def rays_to_plane(uv,pose,K,parameters,pivot):
    a,b,h=parameters;n=np.array([-a,-b,1.]);d=-h+a*pivot[0]+b*pivot[1]
    rays=np.column_stack(((uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(len(uv))))@pose[:,:3].T
    denominator=rays@n;distance=-(pose[:,3]@n+d)/np.where(abs(denominator)>1e-8,denominator,1e-8)
    return pose[:,3]+rays*distance[:,None]


def plane_fit(points):
    pivot=np.median(points[:,:2],axis=0);A=np.column_stack((points[:,:2]-pivot,np.ones(len(points))))
    result=least_squares(lambda x:(A@x-points[:,2])/.02,np.array([0,0,np.median(points[:,2])]),loss='soft_l1',f_scale=1.)
    return result.x,pivot


def components(rgb):
    white=((rgb.min(2)>165)&(np.ptp(rgb.astype(float),axis=2)<50)).astype(np.uint8)
    eroded=cv2.erode(white,np.ones((3,3),np.uint8));n,labels,stats,_=cv2.connectedComponentsWithStats(eroded)
    candidates=[]
    for label in range(1,n):
        if stats[label,cv2.CC_STAT_AREA]<150:continue
        mask=cv2.dilate((labels==label).astype(np.uint8),np.ones((3,3),np.uint8))&white
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);contour=max(contours,key=cv2.contourArea)
        x,y,w,h=cv2.boundingRect(contour)
        if x<2 or y<2 or x+w>510 or y+h>286:continue
        mask[:]=0;cv2.drawContours(mask,[contour],-1,1,-1);candidates.append(dict(label=label,mask=mask,contour=contour[:,0]))
    return candidates


def load_observations():
    observations={};K=None
    for directory,prefix in [(ROOT/'mast3r_full/registered_inputs','early'),(OUT/'registered_inputs','late')]:
        manifest=json.loads((directory/'manifest.json').read_text());K=np.array(manifest['K'])
        for row in manifest['frames']:
            name=row['source_name'];observations[name]=dict(name=name,time=row['time'],pose=np.array(row['camera_to_world']),
                rgb=np.array(Image.open(directory/f'{row["stem"]}_rgb.png')),depth=np.load(directory/f'{row["stem"]}_depth.npy'),key=prefix+'_'+row['stem'])
    refs=json.loads((ROOT/'mast3r_full/rgb_reference_poses.json').read_text())['poses']
    base=json.loads((ROOT/'rgb_adapter_5fps/inputs.json').read_text())['frames'];fx,fy,cx,cy=base[0]['k'];oldK=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    for index,row in enumerate(base):
        name=row['name']
        if name in observations:continue
        rgb=cv2.cvtColor(cv2.imread(str(ROOT/'rgb_adapter_5fps/rgb'/name)),cv2.COLOR_BGR2RGB)
        rgb=cv2.warpPerspective(rgb,K@np.linalg.inv(oldK),(512,288))
        observations[name]=dict(name=name,time=row['time'],pose=np.array(refs[name]['camera_to_world']),rgb=rgb,depth=None,key=f'rgb_{index:03d}')
    return sorted(observations.values(),key=lambda row:row['time']),K


def main():
    cv2.setNumThreads(4);(OUT/'masks').mkdir(exist_ok=True);(OUT/'overlays').mkdir(exist_ok=True)
    observations,K=load_observations();seed=next(row for row in observations if row['key']=='late_003')
    mask_sets={row['key']:components(row['rgb']) for row in observations};models=[]
    for table in [0,1]:
        mask=cv2.imread(str(OUT/f'seed_table_{table}.png'),0)>0
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);boundary=max(contours,key=cv2.contourArea)[:,0].astype(float)
        boundary=boundary[np.linspace(0,len(boundary)-1,min(len(boundary),220)).astype(int)]
        dense=np.load(OUT/f'seed_points_{table}.npz')['dense'];initial,pivot=plane_fit(dense)
        x,y,w,h=cv2.boundingRect(boundary.astype(np.int32));box=np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]],np.float32)
        world=rays_to_plane(box,seed['pose'],K,initial,pivot);matches=[];diagnostics=[]
        for row in observations:
            uv,z=project(world,row['pose'],K)
            if z.min()<=.05:continue
            H=cv2.getPerspectiveTransform(box,uv.astype(np.float32));pred=cv2.warpPerspective(mask.astype(np.uint8),H,(512,288))>0
            if pred.sum()<120:continue
            choices=[]
            best=0.
            for candidate in mask_sets[row['key']]:
                actual=candidate['mask']>0;iou=float((actual&pred).sum()/max((actual|pred).sum(),1))
                best=max(best,iou)
                if iou>=.40:choices.append((iou,candidate))
            diagnostics.append(dict(key=row['key'],time=row['time'],predicted_pixels=int(pred.sum()),candidates=len(mask_sets[row['key']]),best_iou=best))
            if 64.5<row['time']<66:
                debug=cv2.cvtColor(row['rgb'],cv2.COLOR_RGB2BGR);cv2.polylines(debug,[np.rint(uv).astype(int)],True,(0,220,255),1)
                cv2.imwrite(str(OUT/f'overlays/association_{table}_{row["key"]}.jpg'),cv2.resize(debug,(1024,576)))
            choices.sort(key=lambda item:-item[0])
            if not choices or (len(choices)>1 and choices[0][0]-choices[1][0]<.12):continue
            match=choices[0][1];actual=match['mask'];sdf=cv2.distanceTransform(1-actual,cv2.DIST_L2,3)-cv2.distanceTransform(actual,cv2.DIST_L2,3)
            matches.append(dict(row=row,mask=actual,association_iou=choices[0][0],sdf=sdf))
        # Whole RGB frames are withheld before fitting plane or mesh geometry.
        for index,match in enumerate(matches):match['held_out']=index%3==1 and match['row']['key']!=seed['key']
        train=[m for m in matches if not m['held_out']];held=[m for m in matches if m['held_out']]
        (OUT/f'association_{table}.json').write_text(json.dumps(dict(initial=initial.tolist(),pivot=pivot.tolist(),diagnostics=diagnostics,matches=[m['row']['key'] for m in matches]),indent=2))
        if len(train)<3 or len(held)<2:raise ValueError(f'Table {table}: insufficient RGB views {len(train)}/{len(held)}')
        depth_samples=[]
        for match in train:
            row=match['row'];depth=row['depth']
            if depth is None:continue
            selected=cv2.erode(match['mask'],np.ones((5,5),np.uint8))>0;v,u=np.where(selected&(depth>0));z=depth[v,u]
            p=np.column_stack(((u-K[0,2])*z/K[0,0],(v-K[1,2])*z/K[1,1],z))@row['pose'][:,:3].T+row['pose'][:,3]
            predicted=rays_to_plane(np.column_stack((u,v)),row['pose'],K,initial,pivot)
            good=np.linalg.norm(p-predicted,axis=1)<.18;p=p[good]
            if len(p):depth_samples.append(p[np.linspace(0,len(p)-1,min(600,len(p))).astype(int)])
        samples=np.concatenate(depth_samples);prior,_=plane_fit(samples)
        def residual(parameters):
            p=rays_to_plane(boundary,seed['pose'],K,parameters,pivot);values=[]
            for match in train:
                uv,z=project(p,match['row']['pose'],K)
                values.extend(map_coordinates(match['sdf'],[uv[:,1],uv[:,0]],order=1,mode='constant',cval=40.))
            # Small depth anchor preserves observed height when RGB parallax is weak.
            a,b,h=parameters;values.extend(((samples[:,2]-(samples[:,:2]-pivot)@np.array([a,b])-h)/.04)[::20])
            return np.array(values)
        lower=np.array([initial[0]-.2,initial[1]-.2,initial[2]-.08]);upper=np.array([initial[0]+.2,initial[1]+.2,initial[2]+.08])
        fitted=least_squares(residual,initial,bounds=(lower,upper),loss='huber',f_scale=1.,max_nfev=200)
        parameters=fitted.x;plane_boundary=rays_to_plane(boundary,seed['pose'],K,parameters,pivot)
        frame_records=[];errors=[]
        for match in matches:
            row=match['row'];uv,z=project(plane_boundary,row['pose'],K)
            error=abs(map_coordinates(match['sdf'],[uv[:,1],uv[:,0]],order=1,mode='constant',cval=40.))
            if match['held_out']:errors.extend(error.tolist())
            cv2.imwrite(str(OUT/f'masks/table_{table}_{row["key"]}.png'),match['mask']*255)
            overlay=cv2.cvtColor(row['rgb'],cv2.COLOR_RGB2BGR);cv2.polylines(overlay,[np.rint(uv).astype(int)],True,(255,40,220),1)
            contours,_=cv2.findContours(match['mask'],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(overlay,contours,-1,(20,220,20),1)
            cv2.putText(overlay,f'table {table} {row["time"]:.2f}s '+('HELD' if match['held_out'] else 'FIT'),(10,20),0,.5,(0,220,255),1)
            cv2.imwrite(str(OUT/f'overlays/table_{table}_{row["key"]}.jpg'),cv2.resize(overlay,(1024,576)))
            frame_records.append(dict(key=row['key'],name=row['name'],time=row['time'],held_out=match['held_out'],association_iou=match['association_iou'],
                                      boundary_median_px=float(np.median(error)),boundary_p95_px=float(np.percentile(error,95)),camera_to_world=row['pose'].tolist()))
        valid=cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8))[::2,::2]>0;v,u=np.where(valid);u=u*2;v=v*2
        vertices=rays_to_plane(np.column_stack((u,v)),seed['pose'],K,parameters,pivot);colors=seed['rgb'][v,u]
        support=np.zeros(len(vertices),np.int32)
        for match in train:
            uv,z=project(vertices,match['row']['pose'],K);pix=np.rint(uv).astype(int)
            inside=(z>.05)&(pix[:,0]>=0)&(pix[:,0]<512)&(pix[:,1]>=0)&(pix[:,1]<288);ids=np.flatnonzero(inside)
            support[ids]+=match['mask'][pix[ids,1],pix[ids,0]]
        keep=support>=2;lookup=np.full((144,256),-1,np.int32);lookup[v[keep]//2,u[keep]//2]=np.arange(keep.sum())
        vertices,colors=vertices[keep],colors[keep];faces=[]
        for a,b,c in [(lookup[:-1,:-1],lookup[:-1,1:],lookup[1:,:-1]),(lookup[1:,1:],lookup[1:,:-1],lookup[:-1,1:])]:
            good=(a>=0)&(b>=0)&(c>=0);tri=np.column_stack((a[good],b[good],c[good]));faces.extend(tri.tolist())
        faces=np.array(faces,np.int32);normal=np.array([-parameters[0],-parameters[1],1.]);normal/=np.linalg.norm(normal)
        cross=np.cross(vertices[faces[:,1]]-vertices[faces[:,0]],vertices[faces[:,2]]-vertices[faces[:,0]])
        flip=(cross@normal)<0;faces[flip]=faces[flip][:,[0,2,1]]
        lengths=np.max(np.linalg.norm(vertices[faces]-np.roll(vertices[faces],1,axis=1),axis=2),axis=1);faces=faces[lengths<.035]
        np.savez_compressed(OUT/f'table_{table}_mesh.npz',vertices=vertices,colors=colors,faces=faces,normal=normal)
        rays=plane_boundary.mean(0)-np.array([m['row']['pose'][:,3] for m in matches]);rays/=np.linalg.norm(rays,axis=1)[:,None]
        parallax=float(np.degrees(np.arccos(np.clip((rays@rays.T).min(),-1,1))))
        record=dict(table=table,seed_key=seed['key'],seed_source_name=seed['name'],seed_camera_to_world=seed['pose'].tolist(),K=K.tolist(),
            parameters=parameters.tolist(),initial_parameters=initial.tolist(),pivot_xy=pivot.tolist(),training_frames=len(train),heldout_frames=len(held),
            heldout_boundary_median_px=float(np.median(errors)),heldout_boundary_p95_px=float(np.percentile(errors,95)),
            maximum_camera_parallax_degrees=parallax,vertices=len(vertices),triangles=len(faces),
            accepted=bool(np.median(errors)<=2.5 and np.percentile(errors,95)<=6 and len(faces)>100),
            structural_prior='This individual observed tabletop is planar; no shared height, rectangular replacement, thickness, or hidden legs',frames=frame_records)
        models.append(record);print(json.dumps({k:v for k,v in record.items() if k not in ['frames','seed_camera_to_world','K']},indent=2),flush=True)
    result=dict(models=models,metric_accuracy_validated=False,source='RGB instance boundaries and multi-view predicted depth; conditional on fixed RGB SfM poses')
    (OUT/'models.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
