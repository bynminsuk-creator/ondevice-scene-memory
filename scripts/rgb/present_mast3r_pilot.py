"""Render old/new maps from identical reference cameras in the same viewer gauge."""
import argparse,json
from pathlib import Path
import numpy as np
import open3d as o3d
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
from native_cloud import read_cloud_arrays

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'mast3r_pilot';BASE=ROOT/'rgb_adapter_5fps'


def main(tsdf=False):
    result_path=OUT/('result_tsdf.json' if tsdf else 'result.json')
    prefix='tsdf_' if tsdf else ''
    result=json.loads(result_path.read_text())
    frames=json.loads((BASE/'inputs.json').read_text())['frames']
    poses=np.loadtxt(BASE/'memory_temporal/poses_map.txt')
    selected=[]
    for stamp in [64,66,68,70,72,74]:
        frame=min(frames,key=lambda row:abs(row['time']-stamp))
        if frame['name'] not in {row['name'] for row in selected}:selected.append(frame)
    renderer=o3d.visualization.rendering.OffscreenRenderer(1280,720)
    renderer.scene.set_background([.08,.09,.11,1.])
    material=o3d.visualization.rendering.MaterialRecord();material.shader='defaultUnlit';material.point_size=2.
    metrics=[]
    for variant,folder in [('baseline',BASE/'memory_temporal'),('mast3r',OUT/('memory_tsdf' if tsdf else 'memory'))]:
        xyz,rgb=read_cloud_arrays(folder)
        cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector(xyz);cloud.colors=o3d.utility.Vector3dVector(rgb/255.)
        renderer.scene.clear_geometry();renderer.scene.add_geometry(variant,cloud,material)
        for frame in selected:
            pose=poses[np.argmin(abs(poses[:,0]-frame['time']))];rotation=Rotation.from_quat(pose[4:8]).as_matrix()
            extrinsic=np.eye(4);extrinsic[:3,:3]=rotation.T;extrinsic[:3,3]=-rotation.T@pose[1:4]
            fx,fy,cx,cy=frame['k'];K=np.array([[2*fx,0,2*cx],[0,2*fy,2*cy],[0,0,1.]])
            renderer.setup_camera(K,extrinsic,1280,720)
            image=np.asarray(renderer.render_to_image())[:,:,:3].copy();z=np.asarray(renderer.render_to_depth_image(z_in_view_space=True))
            valid=np.isfinite(z)&(z>0)
            source=np.array(Image.open(BASE/'rgb'/frame['name']).resize((1280,720)))
            color=np.mean(abs(image.astype(float)-source.astype(float)),axis=2)<40
            stem=Path(frame['name']).stem;Image.fromarray(image).save(OUT/f'{prefix}{variant}_{stem}.png')
            metrics.append(dict(variant=variant,frame=frame['name'],time=frame['time'],rendered_support=float(valid.mean()),
                                color_consistent_support=float((valid&color).mean())))
    overview=Image.new('RGB',(1920,1230),'#17202b');draw_overview=ImageDraw.Draw(overview)
    for index,frame in enumerate(selected):
        stem=Path(frame['name']).stem;sheet=Image.new('RGB',(1920,410),'#17202b');draw=ImageDraw.Draw(sheet)
        for column,(variant,label) in enumerate([('source','Source RGB'),('baseline','Selected baseline'),('mast3r','MASt3R-SLAM candidate')]):
            image=Image.open(BASE/'rgb'/frame['name']) if variant=='source' else Image.open(OUT/f'{prefix}{variant}_{stem}.png')
            sheet.paste(image.resize((640,360)),(column*640,40));draw.text((column*640+12,12),f'{label} {frame["time"]:.2f}s',fill='white')
        sheet.save(OUT/f'{prefix}compare_{stem}.jpg',quality=94)
        if index in [0,2,4]:overview.paste(sheet,(0,(index//2)*410))
    overview.save(OUT/f'{prefix}comparison.jpg',quality=94)
    xyz,_=read_cloud_arrays(BASE/'memory_temporal');center=np.median(xyz,axis=0);eye=center+np.array([7.,-9.,7.])
    query=','.join(f'{value:.4f}' for value in [*eye,*center])
    result['comparison_viewer']=f'http://127.0.0.1:{8119 if tsdf else 8117}/?cam='+query
    result['baseline_comparison_viewer']='http://127.0.0.1:8096/?cam='+query
    result['fixed_camera_comparison']=dict(reference='Original baseline camera poses and intrinsics for both maps',
        includes_pose_difference=True,point_size_pixels=2,resolution=[1280,720],per_view=metrics,
        mean_by_variant={variant:{key:float(np.mean([row[key] for row in metrics if row['variant']==variant])) for key in ['rendered_support','color_consistent_support']}
                         for variant in ['baseline','mast3r']},
        interpretation='Projected point support and RGB color agreement only, not true geometry, completeness, or physical accuracy')
    result_path.write_text(json.dumps(result,indent=2))
    stats=result['fixed_camera_comparison']['mean_by_variant'];alignment=result['coordinate_alignment'];runtime=result['runtime']
    table=''.join(f'<tr><td>{label}</td><td>{stats[name]["rendered_support"]:.1%}</td><td>{stats[name]["color_consistent_support"]:.1%}</td></tr>' for name,label in [('baseline','기존 100장 기준'),('mast3r','MASt3R-SLAM 비교본')])
    links=' · '.join(f'<a href="{prefix}compare_{Path(frame["name"]).stem}.jpg">{frame["time"]:.1f}초</a>' for frame in selected)
    fusion_note='<p>이 비교본은 최적화된 MASt3R 깊이를 .015 voxel/.06 truncation TSDF로 융합하고, 최소 2시점의 깊이 지지가 있는 표면만 남겼다. <a href="report.html">융합 전 비교</a></p>' if tsdf else ''
    (OUT/('report_tsdf.html' if tsdf else 'report.html')).write_text(f'''<!doctype html><html lang="ko"><meta charset="utf-8"><link rel="icon" href="data:,"><title>MASt3R-SLAM RGB 비교</title>
<style>body{{max-width:1500px;margin:30px auto;padding:0 20px;background:#151d27;color:#e6edf7;font:18px/1.7 system-ui}}a{{color:#8bcaff}}img{{width:100%}}td,th{{padding:12px;border:1px solid #66788a}}table{{border-collapse:collapse}}.status{{padding:18px;background:#26394b}}</style>
<h1>같은 100장 · MASt3R-SLAM 실제 처리 결과</h1><p class="status">별도 비교본이다. 기존 기본 지도는 보존했고, 이번 실험의 좌표·표면·카메라 경로를 기존 Scene Memory 뷰어에 연결했다. 메시와 Gazebo 적용은 아직 하지 않았다.</p>
{fusion_note}
<p><a href="{result['comparison_viewer']}">새 MASt3R 3D 비교본 열기</a> · <a href="{result['baseline_comparison_viewer']}">기존 100장 지도</a> · <a href="result.json">설정·결과</a> · <a href="run.log">실행 로그</a></p>
<p>원본 RGB {result['input_frames']}장, 60.305~80.008302초를 처리했고 {result['keyframes']}개 키프레임을 저장했다. 기존 카메라 위치를 입력하지 않았고, RGB SfM으로 추정한 렌즈 정보만 제공했다. 깊이 센서·IMU는 사용하지 않았다. 의미 객체 검출은 다시 실행하지 않아 새 지도에는 기존 객체 상자를 붙이지 않았다.</p>
<p>처리 시간 {runtime['elapsed_seconds']:.1f}초 · 전체 GPU 최대 사용 {runtime['total_GPU_peak_MiB']:,}MiB · 신뢰도 필터를 통과한 원시 점 {result['raw_confident_points']:,}개 · .015 추정 단위 voxel 후 {result['native_voxel_points']:,}개이다. 두 방법의 필터가 다르므로 점 개수 증가만으로 품질 개선을 판단하면 안 된다.</p>
<a href="{prefix}comparison.jpg"><img src="{prefix}comparison.jpg" alt="원본 RGB, 기존 지도, 새 MASt3R 지도 동일 시점 비교"></a><p>개별 확대: {links}</p>
<table><tr><th>방법</th><th>화면 점 지지율</th><th>원본 색상도 유사한 지지율</th></tr>{table}</table>
<p>같은 기존 카메라 6곳, 1280×720, 점 크기2px로 렌더링했다. 지지율은 렌더링된 점의 화면 점유율이며 실제 거리·표면 정확도나 완전도가 아니다. 카메라 위치의 차이도 결과에 포함된다.</p>
<p>새 카메라 경로와 기존 경로 사이에 단일 회전·이동·배율만 적용해 비교 좌표계를 맞췄다. 위치 차이 중앙값 {alignment['camera_position_difference_median']:.4f}, p95 {alignment['camera_position_difference_p95']:.4f} 추정 단위이고, 방향 차이 중앙값 {alignment['camera_orientation_difference_median_degrees']:.2f}도다. 기존 경로도 정답은 아니므로 이 수치가 실제 위치 오차를 뜻하지 않는다.</p>
<p>카메라가 보지 못한 면과 가는 의자 다리는 누락될 수 있다. 실제 미터 단위 크기는 아직 측정하지 않았다. 기존 기준 파일 해시와 신규 native 청크의 좌표·색상 왕복 검사를 확인했다.</p></html>''')
    print(json.dumps(result['fixed_camera_comparison']['mean_by_variant'],indent=2),flush=True)
    print(result['comparison_viewer'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--tsdf',action='store_true');args=parser.parse_args();main(args.tsdf)
