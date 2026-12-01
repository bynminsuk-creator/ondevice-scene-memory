"""Extract only RGB and recording metadata; freeze temporal/session splits.

Never extracts links or arbitrary archive paths. The complete release tar hashes
must have been verified by download_d435.py before processing.
"""
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/d435-training'


class Parts(io.RawIOBase):
    def __init__(self, paths):
        self.paths=iter(paths)
        self.current=None
    def readable(self):
        return True
    def readinto(self,b):
        if self.current is None:
            try:
                self.current=next(self.paths).open('rb')
            except StopIteration:
                return 0
        n=self.current.readinto(b)
        if n:
            return n
        self.current.close()
        self.current=None
        return self.readinto(b)
    def close(self):
        if self.current is not None:
            self.current.close()
        super().close()


def extract():
    verified=json.loads((DATA/'download_verified.json').read_text())
    output=DATA/'recordings'
    output.mkdir(exist_ok=True)
    counts={}
    for recording,archive in verified['archives'].items():
        rgb=0
        parts=[ROOT/p for p in archive['parts']]
        with io.BufferedReader(Parts(parts),buffer_size=8*1024*1024) as stream:
            with tarfile.open(fileobj=stream,mode='r|') as tar:
                for member in tar:
                    path=PurePosixPath(member.name)
                    if path.is_absolute() or '..' in path.parts or not member.isfile():
                        continue
                    is_rgb='rgb' in path.parts and path.suffix.lower() in ['.png','.jpg','.jpeg']
                    is_meta=path.name in ['rgb.txt','depth.txt','calib.json','frames.tsv']
                    if not (is_rgb or is_meta):
                        continue
                    if member.size>20*1024*1024:
                        raise ValueError('Unexpected RGB/metadata file size')
                    destination=output/recording/path
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    contents=tar.extractfile(member).read()
                    if not destination.exists():
                        destination.write_bytes(contents)
                    else:
                        assert destination.read_bytes()==contents
                    rgb+=int(is_rgb)
        counts[recording]=rgb
        print('extracted RGB',recording,rgb,flush=True)
    (DATA/'extracted.json').write_text(json.dumps(counts,indent=2))


def prepare():
    dest=DATA/'selected'
    dest.mkdir(exist_ok=True)
    manifest_path=DATA/'manifest.json'
    if manifest_path.exists():
        raise FileExistsError('Preserve the frozen D435 split manifest')
    quality={}
    for recording in ['ds_1118_121652','walk1']:
        paths=sorted(p for p in (DATA/'recordings'/recording).rglob('*')
                     if p.suffix.lower() in ['.png','.jpg','.jpeg'] and 'rgb' in p.parts)
        assert paths,recording
        frames=[]
        for index,path in enumerate(paths):
            gray=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise ValueError(path)
            small=cv2.resize(gray,(160,120),interpolation=cv2.INTER_AREA)
            frames.append(dict(index=index,path=path,sharpness=float(cv2.Laplacian(small,cv2.CV_64F).var()),
                               mean=float(small.mean()),std=float(small.std())))
        quality[recording]=frames
    items=[]
    used_hashes=set()
    # 168 train + 32 val from separated time ranges, 40 from a different session as test.
    for split,recording,start,end,count in [('train','ds_1118_121652',0.,.7,168),
            ('val','ds_1118_121652',.82,1.,32),('test','walk1',0.,1.,40)]:
        frames=quality[recording]
        bounds=np.linspace(int(start*len(frames)),int(end*len(frames)),count+1).astype(int)
        for k,(a,b) in enumerate(zip(bounds[:-1],bounds[1:])):
            candidates=sorted(frames[a:b],key=lambda f:f['sharpness'],reverse=True)
            chosen=None
            for frame in candidates:
                blob=frame['path'].read_bytes()
                h=hashlib.sha256(blob).hexdigest()
                if h not in used_hashes:
                    chosen=frame
                    break
            if chosen is None:
                raise ValueError('No distinct frame in temporal bin')
            used_hashes.add(h)
            frame=chosen
            image_id=f'{recording}_{frame["index"]:05d}'
            path=dest/(image_id+frame['path'].suffix.lower())
            path.write_bytes(blob)
            with Image.open(path) as im:
                w,height=im.size
            items.append(dict(id=image_id,recording=recording,split=split,
                source_path=str(frame['path'].relative_to(ROOT)),image_path=str(path.relative_to(ROOT)),
                source_frame_index=frame['index'],temporal_bin=[int(a),int(b)],
                sha256=h,width=w,height=height,sharpness=frame['sharpness'],mean=frame['mean'],std=frame['std']))
    report=dict(source='GitHub recordings-v1 D435 RGB',seed=None,
        selection='Sharpest distinct image per disjoint temporal bin, fixed ranges before annotation/training.',
        train_recording_fraction=[0,.7],val_recording_fraction=[.82,1.],
        test_recording='walk1',exact_duplicate_count=0,images=items,
        limitations=['Sessions may show the same physical room; this is not unseen-room generalization.',
                     'Temporal gap does not remove all scene overlap. Adjacent frames are not randomly mixed.'])
    manifest_path.write_text(json.dumps(report,indent=2))
    sheets=DATA/'contact_sheets'
    sheets.mkdir(exist_ok=True)
    for split in ['train','val','test']:
        selected=[i for i in items if i['split']==split]
        # Train sheets show all selected images; test RGB is for annotation, never model selection.
        for page in range((len(selected)+11)//12):
            sheet=Image.new('RGB',(1280,3*270),'white')
            for j,item in enumerate(selected[page*12:(page+1)*12]):
                picture=Image.open(ROOT/item['image_path']).convert('RGB')
                picture.thumbnail((320,240))
                x,y=(j%4)*320,(j//4)*270
                sheet.paste(picture,(x,y+25))
                ImageDraw.Draw(sheet).text((x+3,y+5),item['id'],fill='black')
            sheet.save(sheets/f'{split}_{page:02d}.jpg')
    print('Frozen D435 splits:',{s:sum(i['split']==s for i in items) for s in ['train','val','test']},flush=True)


if __name__=='__main__':
    extract()
    prepare()
