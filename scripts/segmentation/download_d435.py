"""Download the declared D435 release and verify per-part and whole-tar hashes."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/d435-training'


def main():
    manifest=json.loads((DATA/'release.json').read_text())
    out=DATA/'downloads'
    out.mkdir(parents=True,exist_ok=True)
    def download(asset):
        dest=out/asset['name']
        expected=asset['digest'].split(':',1)[1]
        if not dest.exists() or dest.stat().st_size!=asset['size']:
            partial=dest.with_name(dest.name+'.download')
            subprocess.run(['curl','--fail','--location','--silent','--show-error','--retry','4',
                            '--connect-timeout','20','--continue-at','-',asset['url'],'--output',str(partial)],check=True)
            assert partial.stat().st_size==asset['size'],asset['name']
            partial.replace(dest)
        h=hashlib.sha256()
        with dest.open('rb') as f:
            for b in iter(lambda:f.read(8*1024*1024),b''):
                h.update(b)
        assert h.hexdigest()==expected,asset['name']
        print('verified',asset['name'],asset['size'],flush=True)
        return dict(name=asset['name'],sha256=h.hexdigest(),bytes=dest.stat().st_size)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        verified=list(pool.map(download,manifest['assets']))
    archives={}
    for line in (out/'SHA256SUMS').read_text().splitlines():
        expected,filename=line.split()
        stem=filename.removesuffix('.tar')
        parts=sorted(out.glob(filename+'.part-*'))
        assert parts
        h=hashlib.sha256()
        for part in parts:
            with part.open('rb') as f:
                for b in iter(lambda:f.read(8*1024*1024),b''):
                    h.update(b)
        assert h.hexdigest()==expected,filename
        archives[stem]=dict(parts=[str(p.relative_to(ROOT)) for p in parts],sha256=h.hexdigest())
        print('whole archive verified',filename,flush=True)
    (DATA/'download_verified.json').write_text(json.dumps(dict(files=verified,archives=archives),indent=2))


if __name__=='__main__':
    main()
