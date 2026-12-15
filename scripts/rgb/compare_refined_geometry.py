"""Compare actual native maps: surface thickness, source support and RGB tracks.

Manual source-image polygons identify a wall and two desk tops, not an entire
semantic segmentation. Thickness is measured normal to a robust fitted plane;
it is not distance accuracy. Display support guards against simply deleting a
surface. All source maps and unmodified counts are retained.
"""
import json
import struct
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image,ImageDraw

from native_cloud import read_cloud_arrays,native_shift

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'rgb_adapter_refined'
DEST=OUT/'comparison';DEST.mkdir(exist_ok=True)
VARIANTS={
    'before':ROOT/'rgb_adapter_full5fps/memory_temporal',
    'refined':OUT/'memory_consistent',
    'strict':OUT/'memory_supported',
    'planar':OUT/'memory_planar',
    'clean':OUT/'memory_clean',
}
REGIONS=[
    dict(name='wall',frame='frame_0110.jpg',polygon=[[135,35],[555,35],[555,205],[135,205]],color='neutral'),
    dict(name='desk_left',frame='frame_0030.jpg',polygon=[[12,135],[155,133],[160,165],[12,168]],color='white'),
    dict(name='desk_right',frame='frame_0030.jpg',polygon=[[416,149],[541,149],[579,186],[426,187]],color='white'),
]


def robust_plane(points):
    rng=np.random.default_rng(0)
    sample=points[rng.choice(len(points),min(4000,len(points)),replace=False)]
    center=np.median(sample,axis=0)
    for _ in range(6):
        covariance=(sample-center).T@(sample-center)/len(sample)
        _,vectors=np.linalg.eigh(covariance)
        normal=vectors[:,0]
        residual=(points-center)@normal
        mask=np.abs(residual)<np.percentile(np.abs(residual),80)
        sample=points[mask]
        if len(sample)>10000:sample=sample[rng.choice(len(sample),10000,replace=False)]
        center=np.mean(sample,axis=0)
    return normal,center,(points-center)@normal


def chunk_times(folder,adapter):
    view=json.loads((folder/'view.json').read_text());sub=view['scene_points']['submap']
    shift,_=native_shift(folder,adapter)
    poses=np.array([f['camera_to_world'] for f in adapter['frames_detail']])
    stamps=np.array([f['time'] for f in adapter['frames_detail']])
    times=[]
    for row in sub['list']:
        r=np.array(row[3:12]).reshape(3,3);t=np.array(row[12:15])-shift
        distance=np.linalg.norm(poses[:,:,:3]-r,axis=(1,2))+np.linalg.norm(poses[:,:,3]-t,axis=1)
        index=int(np.argmin(distance))
        if distance[index]>1e-4:raise ValueError('Cannot identify native chunk camera timestamp')
        times.append(np.full(row[2],stamps[index]))
    return np.concatenate(times)


def main():
    results=[];histograms={};cloud_stats={}
    for variant,folder in VARIANTS.items():
        adapter=json.loads((folder.parent/'adapter_result.json').read_text())
        frames={f['name']:f for f in adapter['frames_detail']}
        xyz,rgb=read_cloud_arrays(folder)
        shift,_=native_shift(folder,adapter);xyz-=shift
        # The clean export merges native chunks, so its single identity chunk
        # has no single originating camera time. Earlier variants retain times.
        times=chunk_times(folder,adapter) if variant!='clean' else np.full(len(xyz),np.nan)
        if len(times)!=len(xyz):raise ValueError('Chunk timestamp count differs from point cloud')
        cloud_stats[variant]=dict(points=len(xyz),frames=len(frames))
        for region in REGIONS:
            frame=frames[region['frame']];tf=np.array(frame['camera_to_world'])
            camera=(xyz-tf[:,3])@tf[:,:3]
            z=camera[:,2];fx,fy,cx,cy=frame['k']
            u=fx*camera[:,0]/np.maximum(z,1e-6)+cx
            v=fy*camera[:,1]/np.maximum(z,1e-6)+cy
            polygon=np.array(region['polygon'],np.int32)
            mask=np.zeros((360,640),np.uint8);cv2.fillPoly(mask,[polygon],1)
            inside=(z>.2)&(u>=0)&(u<639)&(v>=0)&(v<359)
            index=np.flatnonzero(inside)
            uv=np.rint(np.column_stack((u[index],v[index]))).astype(int)
            color=rgb[index].astype(float)
            okay=(mask[uv[:,1],uv[:,0]]>0)&(color.min(1)>(170 if region['color']=='white' else 100))&(np.ptp(color,axis=1)<50)
            # Include all layers near the observed physical surface; no z-buffer
            # hides a second layer. A broad 0.5-unit depth window excludes remote
            # objects projecting behind the source-image polygon.
            baseline='depth_temporal' if variant=='before' else 'depth_aligned'
            depth=np.load(folder.parent/baseline/f'{Path(region["frame"]).stem}.npy')
            prior=depth[uv[:,1],uv[:,0]]
            okay&=(prior>.2)&(np.abs(z[index]-prior)<.5)
            selected=index[okay]
            occupied=np.unique((uv[okay,1]//4)*160+uv[okay,0]//4)
            mask_y,mask_x=np.where(mask>0)
            denominator=len(np.unique((mask_y//4)*160+mask_x//4))
            row=dict(variant=variant,region=region['name'],frame=region['frame'],time=frame['time'],
                points=len(selected),image_cell_support=float(len(occupied)/max(denominator,1)))
            if len(selected)>=100:
                normal,center,residual=robust_plane(xyz[selected])
                centered=residual-np.median(residual)
                row.update(central_90_width=float(np.percentile(centered,95)-np.percentile(centered,5)),
                    p90_absolute_plane_residual=float(np.percentile(np.abs(centered),90)),
                    plane_normal=normal.tolist(),plane_center=center.tolist(),time_segments=[])
                for a,b in [(0,20),(20,40),(40,60),(60,81)]:
                    select=(times[selected]>=a)&(times[selected]<b)
                    if select.sum()>=20:
                        row['time_segments'].append(dict(start=a,end=b,points=int(select.sum()),
                            median_plane_offset=float(np.median(centered[select]))))
                histograms[(variant,region['name'])]=centered
            results.append(row)
            print(row,flush=True)
            source=cv2.imread(str(folder.parent/'rgb'/region['frame']))
            cv2.polylines(source,[polygon],True,(0,255,255),2)
            cv2.imwrite(str(DEST/f'roi_{variant}_{region["name"]}.jpg'),source)
    fig,axes=plt.subplots(1,len(REGIONS),figsize=(15,4),constrained_layout=True)
    for ax,region in zip(axes,REGIONS):
        for variant in VARIANTS:
            data=histograms.get((variant,region['name']))
            if data is not None:ax.hist(data,bins=np.linspace(-.25,.25,100),density=True,histtype='step',label=variant)
        ax.set(title=region['name'],xlabel='Signed plane residual (estimated units)',ylabel='Density');ax.legend()
    fig.savefig(DEST/'surface_thickness.png',dpi=160)
    report=dict(clouds=cloud_stats,regions=REGIONS,measurements=results,
        interpretation='Manual source-image surface ROIs. Robust plane thickness and image-cell support measure shape consistency, not true metric accuracy. Wider fields and invisible faces are not evaluated.')
    (DEST/'surface_comparison.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
