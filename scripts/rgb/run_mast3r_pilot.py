"""Run isolated, headless RGB SLAM and record actual status and GPU usage."""
import argparse,json,os,signal,subprocess,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'mast3r_pilot';REPO=ROOT/'external/MASt3R-SLAM'


def main():
    manifest=json.loads((OUT/'source_manifest.json').read_text())
    env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    env['PATH']=str(ROOT/'.venv-mast3r/bin')+':'+env.get('PATH','')
    command=[str(ROOT/'.venv-mast3r/bin/python'),str(REPO/'main.py'),'--dataset',str(OUT/'rgb'),
             '--config',str(OUT/'config.yaml'),'--calib',str(OUT/'intrinsics.yaml'),
             '--save-as',str(OUT/'run'),'--no-viz']
    start=time.monotonic();peak=0;status=OUT/'run_status.json'
    with (OUT/'run.log').open('w') as log:
        process=subprocess.Popen(command,cwd=REPO,env=env,stdout=log,stderr=log,start_new_session=True)
        status.write_text(json.dumps(dict(status='running',pid=process.pid,command=command),indent=2))
        while process.poll() is None:
            try:
                memory=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,timeout=5)
                peak=max(peak,int(memory.strip().splitlines()[0]))
            except (subprocess.SubprocessError,ValueError):pass
            if time.monotonic()-start>900:
                os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=15);break
            time.sleep(2)
    result=dict(status='completed' if process.returncode==0 else 'failed',exit_code=process.returncode,
        elapsed_seconds=time.monotonic()-start,total_GPU_peak_MiB=peak,input_frames=manifest['count'],sensor_depth=False,imu=False,
        calibration_source='RGB SfM estimate only',camera_poses_given_to_SLAM=False,command=command)
    status.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
    if process.returncode:raise SystemExit(process.returncode)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=OUT);args=parser.parse_args();OUT=args.output.resolve();main()
