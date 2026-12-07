"""Durable local revision -> integrity -> training -> fair comparison runner."""
import csv
import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

from train_student import ROOT, BASELINE, sha

DATA = ROOT / 'data/classroom-cropformer-siglip2'
REV = DATA / 'label-revision-20261207-v1'
PYTHON = ROOT / '.venv-gpu/bin/python'
SCRIPTS = ROOT / 'scripts/classroom'
DESKTOP = Path('/home/aaron/Desktop/ondevice-scene-memory-reference')
JOURNAL = DESKTOP / '온디바이스_라벨개선과_재학습_진행상황.txt'
RESULT = DESKTOP / '온디바이스_라벨수정후_재학습_비교결과.txt'


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def write_json(path, data):
    temporary = path.with_suffix('.new')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def journal(message):
    with JOURNAL.open('a') as f:
        f.write('\n' + now() + '\n' + message + '\n')
    print(now(), message, flush=True)


def state(phase, **extra):
    target = REV / 'status.json'
    previous = json.loads(target.read_text()) if target.exists() else {}
    previous.update(phase=phase, runner_pid=os.getpid(), updated_at=now(), **extra)
    labels = REV / 'labeled-v2-fusion-supported/summary.json'
    if labels.exists():
        summary = json.loads(labels.read_text())
        previous['label_counts'] = summary['counts']
        previous['labels_complete'] = summary['completed']
    epochs = REV / 'training/student/results.csv'
    if epochs.exists():
        with epochs.open() as f:
            previous['epochs_completed'] = len(list(csv.DictReader(f)))
    write_json(target, previous)
    text = ['온디바이스 라벨 수정 후 재학습 — 실제 실행 상태', now(), '현재 단계: ' + phase,
            f"라벨 완료: {previous.get('label_counts', {}).get('frames', 0)} / 3807장",
            f"학습 완료: {previous.get('epochs_completed', 0)} / 10 epoch",
            '실행 PID: ' + str(os.getpid()), '로그 폴더: ' + str(REV), '',
            '소규모 AI 검수 통과는 전체 정확도/mAP 향상을 보장하지 않습니다.',
            '같은 고정 기준에서 기본 모델·수정 전(v1)·수정 후(v2)를 비교합니다.',
            '원본 사진/기존 라벨/배포 가중치 보존. 외부 업로드/보드 적용 없음.']
    if previous.get('error'):
        text.append('오류: ' + previous['error'])
    (DESKTOP / '온디바이스_라벨수정_실시간진행상황.txt').write_text('\n'.join(text) + '\n')


def stage(name, argv, expected):
    if expected.exists():
        journal('완료 산출물 확인 후 단계 건너뜀: ' + name)
        return
    journal('실행 시작: ' + name)
    logfile = REV / (name + '.log')
    with logfile.open('a') as log:
        process = subprocess.Popen([str(x) for x in argv], cwd=ROOT, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                state(name, child_pid=process.pid)
                time.sleep(10)
        except BaseException:
            process.terminate(); process.wait(timeout=30)
            raise
        if process.returncode:
            raise RuntimeError(f'{name} 종료 코드 {process.returncode}: {logfile}')
    assert expected.exists(), f'Missing result: {expected}'
    state(name, child_pid=None)


def frozen_policy():
    destination = REV / 'frozen-policy'
    files = ['final_candidate_policy.json', 'expanded_head.npz', 'interior-views-v2/head.npz',
             'full_vocabulary_text.npz', 'full_vocabulary_text.json', '확장보정_정책고정.json',
             'fresh-diagnostic-v4/candidate_evaluation.json', 'fresh-diagnostic-v4/고정참조판정.json']
    for filename in files:
        source = REV / filename; target = destination / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert sha(source) == sha(target), 'Frozen policy changed: ' + filename
        else:
            shutil.copy2(source, target)
    return destination


def final_report():
    report = json.loads((REV / 'evaluation/same-reference-metrics.json').read_text())
    roi = json.loads((REV / 'evaluation/reviewed-roi-diagnostics.json').read_text())
    lines = ['온디바이스 라벨 개선·재학습 실제 결과', now(), '',
             'CropFormer 원본 분할 보존 → SigLIP2 giant 영역/내부 조각 보정 → 벽·바닥·천장 제외 → 10 epoch 학습.',
             '보정 범위: 선생 점수 ≥ 0.5, 마스크 면적 ≥ 4487px. 작은 마스크는 기존 v1 라벨 유지.',
             'SigLIP2는 고정하고 학습 구간의 AI 검수 47마스크로 작은 판정기를 보정했습니다.',
             '수동 마스크를 그린 결과 또는 수정 없는 zero-shot 라벨링은 아닙니다.', '',
             '같은 686장, 같은 참조 라벨별 비교 (자동 라벨 일치율; 사람 정답 정확도 아님)']
    for ref, group in report['metrics'].items():
        lines.append('\n참조: ' + ref)
        for kind, values in group.items():
            lines.append(f"  {kind}: mask mAP50={values['metrics/mAP50(M)']:.6f}, mAP50-95={values['metrics/mAP50-95(M)']:.6f}")
    lines.extend(['', '고정 AI 검수 영역: 배경 칠해진 비율은 낮을수록 좋고 물체 IoU≥0.5 대응 수는 높을수록 좋음.'])
    for kind, values in roi['models'].items():
        lines.append(f"  {kind}: 배경 평균 피복 {100 * values['mean_background_coverage']:.2f}%, 물체 대응 {values['objects_matched_iou_50']}/{values['object_regions']}")
    old, new = roi['models']['v1'], roi['models']['v2']
    improved = new['mean_background_coverage'] < old['mean_background_coverage'] and new['objects_matched_iou_50'] >= old['objects_matched_iou_50']
    lines.extend(['', '검수 영역의 벽/물체 동시 개선 기준 통과: ' + ('예' if improved else '아니오 — 후보 보관, 추가 검토 필요'),
        '이 검수는 같은 녹화의 33개 영역이며 전체 오검출률/독립 촬영 평가가 아닙니다.',
        '40장 전후 비교: ' + str(REV / 'visual-comparison-v1-v2/비교보기.html'),
        '후보 가중치: ' + str(REV / 'training/student/weights/best.pt'),
        '기존 배포 모델을 교체하지 않았습니다. 별도 촬영 평가와 ONNX/보드/3D 등록 검증은 남았습니다.'])
    RESULT.write_text('\n'.join(lines) + '\n')
    journal('\n'.join(lines))


def main():
    lock = (REV / 'revision-pipeline.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.write(str(os.getpid())); lock.flush()
    try:
        state('verifying_revision_inputs', error=None, started_at=now(), epochs_completed=0,
              student_training_started=False, whole_revision_completed=False)
        assert json.loads((REV / 'fresh-diagnostic-v4/candidate_evaluation.json').read_text())['gate_passed']
        assert json.loads((REV / 'integration-labels/integrity.json').read_text())['passed']
        policy = frozen_policy()
        preserve = [BASELINE, DATA / 'training/student/weights/best.pt', DATA / 'labeled-b32-gray/labels.jsonl',
                    DATA / 'labeled-b32-gray/samples.json', DATA / 'classroom.ftl', DATA / 'manifest.json']
        protected = {str(p): sha(p) for p in preserve}
        config_path = REV / 'revision-run-config.json'
        config = dict(created_at=now(), protected_files_sha256=protected,
                      policy_dir=str(policy), epochs=10, small_mask_fallback='v1', uploads=False,
                      code_sha256={p.name: sha(p) for p in SCRIPTS.glob('*.py')})
        if config_path.exists():
            assert json.loads(config_path.read_text())['protected_files_sha256'] == protected
        else:
            write_json(config_path, config)
        journal('검증 통과한 수정안으로 전체 실행. 배경 11/11 제외·물체 22/22 보존은 같은 녹화의 AI 소규모 검수 결과입니다.\n'
                '보안/주의: 외부 전송 없이 로컬 처리. 기존 파일 보존. 중단 시 진행 TXT와 오류 로그 기록. 자동 배포 없음.')
        labels = REV / 'labeled-v2-fusion-supported'; training = REV / 'training'
        stage('siglip2_relabeling_running', [PYTHON, SCRIPTS / 'revise_labels.py', '--output', labels,
              '--policy-dir', policy, '--batch', '16'], labels / 'integrity.json')
        summary = json.loads((labels / 'summary.json').read_text())
        assert summary['completed'] and summary['counts']['frames'] == 3807 and not summary['integration_test_only']
        write_json(REV / 'training-reference-frozen.json', dict(frozen_at=now(),
                   samples_sha256=sha(labels / 'samples.json'), policy_sha256=sha(policy / 'final_candidate_policy.json')))
        stage('student_backward_check_running', [PYTHON, SCRIPTS / 'train_student.py', '--samples', labels / 'samples.json',
              '--output', training, '--smoke'], training / 'backward-smoke.json')
        state('student_training_running', student_training_started=True)
        stage('student_training_running', [PYTHON, SCRIPTS / 'train_student.py', '--samples', labels / 'samples.json',
              '--output', training, '--epochs', '10', '--batch', '8'], training / 'comparison.json')
        assert not json.loads((training / 'comparison.json').read_text())['integration_smoke_only']
        with (training / 'student/results.csv').open() as f:
            assert len(list(csv.DictReader(f))) == 10
        stage('same_reference_evaluation_running', [PYTHON, SCRIPTS / 'evaluate_revision.py', '--revision-dir', REV],
              REV / 'evaluation/visual-model-pair.json')
        stage('visual_comparison_running', [PYTHON, SCRIPTS / 'compare_visual.py', '--output', REV / 'visual-comparison-v1-v2',
              '--comparison', REV / 'evaluation/visual-model-pair.json', '--baseline-label', '수정 전 학습모델(v1)',
              '--candidate-label', '수정 후 학습모델(v2)'], REV / 'visual-comparison-v1-v2/진행상황.json')
        assert json.loads((REV / 'visual-comparison-v1-v2/진행상황.json').read_text())['phase'] == 'completed'
        for path, expected in protected.items():
            assert sha(path) == expected, 'Protected original changed: ' + path
        frozen = json.loads((REV / 'training-reference-frozen.json').read_text())
        assert sha(labels / 'samples.json') == frozen['samples_sha256']
        final_report()
        state('completed', whole_revision_completed=True, completed_at=now(),
              production_model_replaced=False, originals_preserved=True, final_report=str(RESULT))
    except BaseException as exc:
        (REV / 'revision-error.txt').write_text(traceback.format_exc())
        state('failed', error=str(exc), whole_revision_completed=False)
        journal('오류로 중단: ' + str(exc) + '\n' + str(REV / 'revision-error.txt'))
        raise


if __name__ == '__main__':
    main()
