"""Persistent, local-only execution of slide 11's classroom training pipeline."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/classroom-cropformer-siglip2'
PYTHON = ROOT / '.venv-gpu/bin/python'
TEACHER = Path('/home/aaron/ObjectSAM')
DESKTOP = Path('/home/aaron/Desktop/ondevice-scene-memory-reference')
JOURNAL = DESKTOP / '온디바이스_실제요청파이프라인_진행상황과_주의사항.txt'
PROGRESS = DESKTOP / '온디바이스_CropFormer_SigLIP2_실시간진행상황.txt'


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def complete_ids(path):
    """Read only complete original FTL1 records while the teacher appends output."""
    ids = []
    if not path.exists():
        return ids
    with path.open('rb') as f:
        size = os.fstat(f.fileno()).st_size
        while f.tell() + 16 <= size:
            header = f.read(16)
            assert header[:4] == b'FTL1', 'Invalid teacher record magic'
            iid, h, w, n, _ = struct.unpack_from('<IHHHH', header, 4)
            if f.tell() + 8 * n + 4 > size:
                break
            f.seek(8 * n, 1)
            nb = struct.unpack('<I', f.read(4))[0]
            if f.tell() + nb > size:
                break
            f.seek(nb, 1)
            assert (h, w) == (480, 640)
            ids.append(iid)
    assert len(ids) == len(set(ids)), 'Duplicate image IDs in teacher output'
    return ids


def state(phase, **extra):
    path = DATA / 'status.json'
    s = json.loads(path.read_text()) if path.exists() else {}
    s.update(phase=phase, updated_at=now(), runner_pid=os.getpid(), **extra)
    temporary = path.with_suffix('.new')
    temporary.write_text(json.dumps(s, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)
    descriptions = {'verifying_inputs': '원본 사진/기본 모델 해시 검증',
                    'cropformer_full_inference_running': 'CropFormer 전체 분할 실행 중',
                    'siglip2_labeling_running': 'SigLIP2로 이름 부여 및 벽·바닥·천장 제외 중',
                    'student_backward_check_running': '새 라벨의 학습 역전파 검사 중',
                    'student_training_running': 'ObjectSAM 후보 재학습 및 기준 모델 비교 중',
                    'completed': '전체 분할·라벨링·재학습·자동 라벨 일치율 비교 완료',
                    'failed': '작업 오류 발생: 아래 기록/로그 확인 필요'}
    lines = ['슬라이드 11 실제 요청 작업 진행 상태', now(),
             descriptions.get(phase, phase),
             f"CropFormer 분할: {s.get('teacher_labels_generated', 0)} / 3807장",
             f"SigLIP2 라벨링: {s.get('siglip_frames_labeled', 0)} / 3807장",
             f"학습 완료 epoch: {s.get('student_epochs_on_cropformer_labels', 0)}",
             '', '자동 라벨은 사람 정답이 아닙니다. 기존 앱/보드 모델은 보존합니다.',
             '코드/로그: ' + str(DATA), '실행 PID: ' + str(os.getpid())]
    if s.get('error'):
        lines.extend(['오류: ' + s['error']])
    PROGRESS.write_text('\n'.join(lines) + '\n')
    return s


def journal(message):
    with JOURNAL.open('a') as f:
        f.write('\n' + now() + '\n' + message + '\n')
    print(now(), message, flush=True)


def stage(command, logfile, phase, inspect=None):
    journal('단계 실행: ' + phase)
    with logfile.open('a') as log:
        p = subprocess.Popen([str(x) for x in command], cwd=ROOT, stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT)
        while p.poll() is None:
            detail = inspect() if inspect else {}
            state(phase, child_pid=p.pid, **detail)
            time.sleep(10)
        if p.returncode:
            raise RuntimeError(f'{phase}: exit {p.returncode}; 로그 {logfile}')
    if inspect:
        state(phase, **inspect())


def existing_teacher(pid):
    try:
        cmd = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        return bool(cmd and Path(os.fsdecode(cmd[0])).name == 'teacher_label')
    except FileNotFoundError:
        return False


def training_progress():
    import csv
    path = DATA / 'training/student/results.csv'
    if not path.exists():
        return {'student_epochs_on_cropformer_labels': 0}
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return {'student_epochs_on_cropformer_labels': len(rows)}


def label_progress():
    p = DATA / 'labeled-b32-gray/summary.json'
    try:
        s = json.loads(p.read_text())
        return {'siglip_frames_labeled': s['counts']['frames'], 'siglip_counts': s['counts']}
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--wait-teacher-pid', type=int, default=0)
    args = ap.parse_args()
    lock = (DATA / 'pipeline.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.write(str(os.getpid())); lock.flush()
    baseline = ROOT / 'models/release-v1/ObjectSAM-416.pt'
    try:
        state('verifying_inputs', error=None, pipeline_started_at=now())
        config = {'created_at': now(), 'teacher': 'CropFormer HorNet-L',
                  'siglip': 'google/siglip2-base-patch32-256', 'crop_mode': 'gray',
                  'background_names': ['wall', 'floor', 'ceiling'], 'teacher_score_threshold': .5,
                  'epochs': 10, 'student_batch': 8, 'student_architecture': 'existing YOLO26n ObjectSAM',
                  'automatic_labels_have_known_errors': True, 'candidate_only': True,
                  'code_sha256': {p.name: sha(p) for p in (ROOT / 'scripts/classroom').glob('*.py')}}
        (DATA / 'run-config.json').write_text(json.dumps(config, indent=2) + '\n')
        manifest = json.loads((DATA / 'manifest.json').read_text())['images']
        assert len(manifest) == 3807 and {x['id'] for x in manifest} == set(range(3807))
        for image in manifest:
            assert sha(ROOT / image['source_path']) == image['sha256'], image['source_path']
        baseline_hash = sha(baseline)
        journal('원본 RGB 3,807장 해시 일치 확인. 기존 배포 모델 SHA256: ' + baseline_hash)
        ftl = DATA / 'classroom.ftl'
        while args.wait_teacher_pid and existing_teacher(args.wait_teacher_pid):
            state('cropformer_full_inference_running', teacher_labels_generated=len(complete_ids(ftl)),
                  child_pid=args.wait_teacher_pid)
            time.sleep(20)
        if set(complete_ids(ftl)) != set(range(3807)):
            stage([TEACHER / 'classroom-build/teacher_label', '--weights',
                   TEACHER / 'weights/teacher/cropformer_hornet_l.fsow', '--list', DATA / 'teacher.list',
                   '--out', ftl, '--workers', '2', '--lowmem'], DATA / 'full-teacher.log',
                  'cropformer_full_inference_running', lambda: {'teacher_labels_generated': len(complete_ids(ftl))})
        assert set(complete_ids(ftl)) == set(range(3807)), 'Teacher did not cover all source frames'
        state('cropformer_full_inference_running', teacher_labels_generated=3807, teacher_ftl_sha256=sha(ftl))
        labels = DATA / 'labeled-b32-gray'
        if not (labels / 'samples.json').exists():
            if (labels / 'labels.jsonl').exists():
                raise RuntimeError('미완료 라벨 파일 보존: 재시작 전 별도 출력 폴더로 옮겨 검토 필요')
            stage([PYTHON, ROOT / 'scripts/classroom/label_siglip2.py', '--ftl', ftl, '--output', labels,
                   '--model', TEACHER / 'weights/siglip2-base-patch32-256', '--crop-mode', 'gray', '--batch', '32'],
                  DATA / 'full-siglip2.log', 'siglip2_labeling_running', label_progress)
        summary = json.loads((labels / 'summary.json').read_text())
        samples = json.loads((labels / 'samples.json').read_text())['images']
        assert summary['counts']['frames'] == len(samples) == 3807
        assert {s['id'] for s in samples} == set(range(3807))
        for row in (labels / 'labels.jsonl').read_text().splitlines():
            for lab in json.loads(row)['labels']:
                assert lab['excluded_background'] == (lab['name'] in {'wall', 'floor', 'ceiling'})
                assert lab['keep_for_training'] == (not lab['excluded_background'] and lab['teacher_score'] >= .5)
        journal('SigLIP2 전체 라벨링 완료: ' + json.dumps(summary['counts'], ensure_ascii=False))
        for image in sorted(labels.glob('preview-*.jpg')):
            shutil.copy2(image, DESKTOP / ('온디바이스_실제라벨_전후_' + image.stem.removeprefix('preview-') + '.jpg'))
        training = DATA / 'training'
        stage([PYTHON, ROOT / 'scripts/classroom/train_student.py', '--samples', labels / 'samples.json',
               '--output', training, '--smoke'], DATA / 'full-backward-smoke.log', 'student_backward_check_running')
        if not (training / 'comparison.json').exists():
            if (training / 'student/weights').exists():
                raise RuntimeError('미완료 학습 체크포인트 보존: 재개 설정/기록 검토 필요')
            stage([PYTHON, ROOT / 'scripts/classroom/train_student.py', '--samples', labels / 'samples.json',
                   '--output', training, '--epochs', '10', '--batch', '8'], DATA / 'full-training.log',
                  'student_training_running', training_progress)
        comparison = json.loads((training / 'comparison.json').read_text())
        assert not comparison['integration_smoke_only']
        assert sha(baseline) == baseline_hash == comparison['baseline_sha256']
        state('completed', teacher_labels_generated=3807, siglip_frames_labeled=3807,
              student_epochs_on_cropformer_labels=training_progress()['student_epochs_on_cropformer_labels'],
              comparison=str(training / 'comparison.json'), baseline_preserved=True, completed_at=now())
        journal('전체 실행 완료. 자동 선생 라벨 일치율 비교 파일: ' + str(training / 'comparison.json') +
                '\n사람 정답 평가/새 장소/온보드 검증은 미수행. 기존 모델 유지. 후보: ' + comparison['candidate'])
    except Exception as error:
        state('failed', error=str(error))
        failure = DATA / 'pipeline-error.txt'
        failure.write_text(traceback.format_exc())
        journal('오류로 중단: ' + str(error) + '\n상세: ' + str(failure))
        raise


if __name__ == '__main__':
    main()
