"""Start the original local viewer for the generated RGB pilot."""
import argparse
import json
import os
import socket
import subprocess
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
parser=argparse.ArgumentParser()
parser.add_argument('--memory',type=Path,default=ROOT/'rgb_adapter_5fps/memory_temporal')
parser.add_argument('--port',type=int,default=8096)
args=parser.parse_args()
with socket.socket() as sock:
    busy=sock.connect_ex(('127.0.0.1',args.port))==0
if busy:
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{args.port}/api/view',timeout=3) as response:
            live=json.load(response)['view']
        expected=json.loads((args.memory/'view.json').read_text())
        if live==expected:
            print(f'Already showing this result: http://127.0.0.1:{args.port}')
            raise SystemExit(0)
    except (OSError,ValueError,KeyError):
        pass
    print(f'Port {args.port} is already in use; inspect that server before restarting it.')
    raise SystemExit(1)
env=os.environ.copy()
env['ORT_DYLIB_PATH']=str(ROOT/'.venv/lib/python3.10/site-packages/onnxruntime/capi/libonnxruntime.so.1.23.2')
log=(ROOT/'rgb_viewer_current.log').open('ab')
cmd=[str(ROOT/'ondevice-rgb/target/dev-fast/ondevice'),'view',str(args.memory.resolve()),
     '--port',str(args.port),'--bind','127.0.0.1']
proc=subprocess.Popen(cmd,cwd=ROOT/'ondevice-rgb',env=env,stdin=subprocess.DEVNULL,
                      stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
info=dict(pid=proc.pid,url=f'http://127.0.0.1:{args.port}',memory=str(args.memory.resolve()))
(ROOT/'rgb_viewer_current.json').write_text(json.dumps(info,indent=2))
print(json.dumps(info))
