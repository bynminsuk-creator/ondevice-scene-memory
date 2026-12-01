"""Compile the actual Rust app's segmentation routines for evaluation only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/segmentation'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rustc', type=Path)
    args = parser.parse_args()
    local = DATA / 'rust-local/usr/bin/rustc'
    compiler = args.rustc or (Path(shutil.which('rustc')) if shutil.which('rustc') else local)
    env = os.environ.copy()
    if compiler == local:
        env['LD_LIBRARY_PATH'] = str(DATA / 'rust-local/usr/lib/x86_64-linux-gnu') + ':' + env.get('LD_LIBRARY_PATH', '')
    source = ROOT / 'scripts/segmentation/app_bridge.rs'
    output = DATA / 'libapp_seg.so'
    command = [str(compiler), '--edition=2021', '--crate-type', 'cdylib', '-O', str(source), '-o', str(output)]
    subprocess.run(command, check=True, env=env)
    version = subprocess.check_output([str(compiler), '--version'], text=True, env=env).strip()
    report = {'compiler': version, 'command': command,
              'seg_source_sha256': hashlib.sha256((ROOT / 'pipeline/src/seg.rs').read_bytes()).hexdigest(),
              'bridge_source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'library_sha256': hashlib.sha256(output.read_bytes()).hexdigest()}
    (DATA / 'app_bridge_build.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
