"""Download official MASt3R weights and a task-local CUDA 12.1 compiler."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,shutil,tarfile,urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
REPO=ROOT/'external/MASt3R-SLAM'


def fetch(url,dest,expected=None):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        print('Downloading',dest.name,flush=True)
        temporary=dest.with_suffix(dest.suffix+'.partial')
        with urllib.request.urlopen(url,timeout=120) as src,temporary.open('wb') as out:
            shutil.copyfileobj(src,out,1024*1024)
        temporary.replace(dest)
    h=hashlib.sha256()
    with dest.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    digest=h.hexdigest()
    if expected and digest!=expected:raise ValueError(f'Checksum mismatch: {dest}')
    print('Ready',dest.name,dest.stat().st_size,flush=True)
    return dict(file=str(dest),bytes=dest.stat().st_size,sha256=digest)


def main():
    weights=['MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth',
             'MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_trainingfree.pth',
             'MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_codebook.pkl']
    base='https://download.europe.naverlabs.com/ComputerVision/MASt3R/'
    redist='https://developer.download.nvidia.com/compute/cuda/redist/'
    meta=json.load(urllib.request.urlopen(redist+'redistrib_12.1.1.json'))
    tasks=[(base+name,REPO/'checkpoints'/name,None) for name in weights]
    packages=[]
    for name in ['cuda_nvcc','cuda_cudart','cuda_cccl']:
        info=meta[name]['linux-x86_64'];dest=ROOT/'toolchains/downloads'/Path(info['relative_path']).name
        tasks.append((redist+info['relative_path'],dest,info['sha256']));packages.append(dest)
    with ThreadPoolExecutor(max_workers=4) as executor:results=list(executor.map(lambda args:fetch(*args),tasks))
    toolkit=ROOT/'toolchains/cuda-12.1';toolkit.mkdir(parents=True,exist_ok=True)
    for archive in packages:
        with tarfile.open(archive) as package:
            for member in package.getmembers():
                tail=Path(*Path(member.name).parts[1:])
                if not tail.parts:continue
                if tail.is_absolute() or '..' in tail.parts:raise ValueError('Unsafe archive member')
                target=toolkit/tail
                if target.exists() and target.is_file() and not target.is_symlink():target.chmod(target.stat().st_mode|0o200)
                member.mode|=0o200
                member.name=str(tail);package.extract(member,toolkit)
    (ROOT/'mast3r_pilot').mkdir(exist_ok=True)
    (ROOT/'mast3r_pilot/downloads.json').write_text(json.dumps(results,indent=2))
    print('CUDA toolkit',toolkit,flush=True)


if __name__=='__main__':main()
