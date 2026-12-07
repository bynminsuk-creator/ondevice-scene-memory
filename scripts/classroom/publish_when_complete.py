"""User-authorized completion watcher: isolated Git branch + candidate release.

Never includes original RGB, video, credentials, official teacher weights, or
unrelated workspace changes. No forced push, PR, main merge, or deployment.
"""
import argparse
import datetime
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/classroom-cropformer-siglip2'
REV = DATA / 'label-revision-20261207-v1'
DESKTOP = Path('/home/aaron/Desktop/ondevice-scene-memory-reference')
REPO = 'bynminsuk-creator/ondevice-scene-memory'
BRANCH = 'classroom-siglip2-v2-20261207'
STAGE = Path('/home/aaron/ondevice-publication') / BRANCH
NOTE = DESKTOP / '온디바이스_깃허브_자동업로드_진행상황.txt'


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def run(args, cwd=None):
    result = subprocess.run([str(a) for a in args], cwd=cwd, check=True, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=900)
    return result.stdout.strip()


def status(phase, **extra):
    path = REV / 'github-publication-status.json'
    data = json.loads(path.read_text()) if path.exists() else {}
    data.update(phase=phase, updated_at=now(), watcher_pid=os.getpid(), repository=REPO, branch=BRANCH, **extra)
    temp = path.with_suffix('.new'); temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n'); temp.replace(path)
    labels = {'waiting_for_training_and_comparison': '라벨 수정·학습·비교가 모두 끝날 때까지 대기 중',
              'preparing': '완료 산출물 확인 및 업로드 묶음 준비 중', 'pushing': '별도 브랜치에 코드·결과 업로드 중',
              'releasing': '후보 가중치·재현 자료를 프리릴리스에 업로드 중', 'completed': 'GitHub 업로드 완료',
              'failed': '오류로 업로드 중단 — 아래 오류/로그 확인'}
    text = ['온디바이스 GitHub 자동 업로드', now(), labels.get(phase, phase),
            '저장소: https://github.com/' + REPO, '브랜치: ' + BRANCH,
            '원본 교실 사진/영상, 인증정보, 공식 대용량 선생 가중치는 업로드하지 않습니다.',
            '이번 실행의 코드·수치 보고서와 후보 모델/인스턴스 라벨만 업로드합니다.',
            '관련 없는 기존 변경사항은 보존합니다. main 병합/보드 배포는 하지 않습니다.']
    for key in ['commit_url', 'release_url', 'error']:
        if data.get(key): text.append(key + ': ' + data[key])
    NOTE.write_text('\n'.join(text) + '\n')
    print(now(), phase, flush=True)


def scrub(value):
    if isinstance(value, dict): return {k: scrub(v) for k, v in value.items()}
    if isinstance(value, list): return [scrub(v) for v in value]
    if isinstance(value, str):
        return value.replace(str(ROOT), '${PROJECT_ROOT}').replace('/home/aaron/ObjectSAM', '${OBJECTSAM_ROOT}').replace('/home/aaron/Desktop/ondevice-scene-memory-reference', '${DESKTOP_ONDEVICE}')
    return value


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scrub(value), indent=2, ensure_ascii=False) + '\n')


def make_bundle(path):
    """Allowlisted geometry/metadata only; no original or review RGB imagery."""
    sources = [DATA / 'manifest.json', DATA / 'classroom.ftl']
    for folder in [DATA / 'labeled-b32-gray', REV / 'labeled-v2-fusion-supported']:
        sources += [folder / n for n in ['labels.jsonl', 'samples.json', 'summary.json']]
        sources += sorted((folder / 'object_masks').glob('*.png'))
    sources += sorted((REV / 'frozen-policy').rglob('*.json'))
    sources += sorted((REV / 'frozen-policy').rglob('*.npz'))
    sources += [REV / 'training/student/results.csv', REV / 'training/comparison.json',
                REV / 'training/backward-smoke.json', REV / 'training-reference-frozen.json',
                REV / 'labeled-v2-fusion-supported/integrity.json']
    sources += sorted((REV / 'evaluation').glob('*.json'))
    sources += [DATA / 'training/comparison.json']
    assert len(sources) == len(set(sources))
    with tarfile.open(path, 'w:gz', compresslevel=6) as tar:
        for src in sources:
            assert src.is_file() and src.suffix in {'.json', '.jsonl', '.png', '.npz', '.ftl', '.csv'}
            if src.suffix == '.png': assert src.parent.name == 'object_masks'
            name = src.relative_to(ROOT).as_posix()
            if src.suffix == '.json':
                content = (json.dumps(scrub(json.loads(src.read_text())), ensure_ascii=False, indent=2) + '\n').encode()
                member = tarfile.TarInfo(name); member.size = len(content); member.mode = 0o644
                tar.addfile(member, io.BytesIO(content))
            else: tar.add(src, arcname=name, recursive=False)
    return len(sources)


def publication():
    status('preparing', error=None)
    config = json.loads((REV / 'github-publication-config.json').read_text())
    assert config['authorized_by_user'] and config['repository'] == REPO and config['branch'] == BRANCH
    assert run(['git', 'branch', '--show-current'], STAGE) == BRANCH
    assert not run(['git', 'status', '--porcelain'], STAGE), 'Publication worktree unexpectedly edited'
    assert run(['git', 'rev-parse', 'HEAD'], STAGE) == config['base_sha256_git']
    summary = json.loads((REV / 'labeled-v2-fusion-supported/summary.json').read_text())
    assert summary['completed'] and summary['counts']['frames'] == 3807 and summary['integrity_passed']
    comparison = json.loads((REV / 'training/comparison.json').read_text())
    assert not comparison['integration_smoke_only']
    assert sha(comparison['candidate']) == comparison['candidate_sha256']
    assert json.loads((REV / 'visual-comparison-v1-v2/진행상황.json').read_text())['phase'] == 'completed'
    report = json.loads((REV / 'evaluation/same-reference-metrics.json').read_text())
    assert set(report['metrics']) == {'v1_auto', 'v2_auto'}
    assert all(set(values) == {'original', 'v1', 'v2'} for values in report['metrics'].values())
    # Snapshot only approved classroom scripts, never git-add the shared worktree.
    for name, digest in config['source_files_sha256'].items():
        source = REV / 'publication-code-snapshot' / name
        assert sha(source) == digest, name
        destination = STAGE / 'scripts/classroom' / name
        destination.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(source, destination)
    folder = STAGE / 'docs/experiments/classroom-siglip2-v2-20261207'
    folder.mkdir(parents=True, exist_ok=True)
    for name, source in [('same-reference-metrics.json', REV / 'evaluation/same-reference-metrics.json'),
                         ('reviewed-roi-diagnostics.json', REV / 'evaluation/reviewed-roi-diagnostics.json'),
                         ('label-summary.json', REV / 'labeled-v2-fusion-supported/summary.json'),
                         ('integrity.json', REV / 'labeled-v2-fusion-supported/integrity.json'),
                         ('training-comparison.json', REV / 'training/comparison.json'),
                         ('label-policy.json', REV / 'frozen-policy/final_candidate_policy.json'),
                         ('prospective-label-diagnostic.json', REV / 'fresh-diagnostic-v4/candidate_evaluation.json')]:
        write_json(folder / name, json.loads(source.read_text()))
    shutil.copy2(REV / 'training/student/results.csv', folder / 'training-results.csv')
    result_path = DESKTOP / '온디바이스_라벨수정후_재학습_비교결과.txt'
    report_text = scrub(result_path.read_text())
    (folder / '결과요약.txt').write_text(report_text)
    text = ['# CropFormer·SigLIP2 교실 라벨 개선 및 ObjectSAM 재학습', '',
        '원본 교실 RGB 3,807장 → 원본 CropFormer 분할 → SigLIP2 이름 → 벽·바닥·천장 제외 → 기존 YOLO26n ObjectSAM 재학습.', '',
        'v1에서 벽 잔존과 모니터/책상 오제외를 확인해 v2를 추가했다. SigLIP2 giant를 고정하고 학습 구간 13프레임의',
        'AI 검수 47마스크로 영역/내부 조각 판정기를 보정했다. 면적 ≥4487px·선생 점수 ≥0.5만 새 판정을 적용한다.',
        '작은 마스크는 v1 라벨을 유지한다. 원본 CropFormer 분할 픽셀은 바꾸지 않았다. 수정 없는 zero-shot이 아니다.', '',
        '별도 8프레임 33영역 사전 고정 AI 검수는 배경 11/11 제외·물체 22/22 보존. 같은 녹화의 작은 표본이고 사람 정답이 아니다.',
        '같은 686장과 같은 참조 라벨별로 세 모델을 비교한다. v1 참조의 수치와 v2 참조의 수치를 직접 증감으로 해석하지 않는다.', '',
        '| 자동 참조 | 모델 | mask mAP50 | mask mAP50–95 |', '|---|---|---:|---:|']
    for ref, models in report['metrics'].items():
        for model, values in models.items():
            text.append(f"| {ref} | {model} | {values['metrics/mAP50(M)']:.6f} | {values['metrics/mAP50-95(M)']:.6f} |")
    text += ['', '자세한 수치와 배경/물체 검수 결과는 이 폴더의 JSON 및 `결과요약.txt`에 있다.',
        '기존 배포 모델 보존. 새 촬영 일반화, ONNX/INT8, 보드 속도, 3D 물체 등록 검증은 남았다.', '',
        '## 실행 환경과 재현', '',
        'Python 3.10, Torch 2.14.1+cu130, Ultralytics 8.4.171, transformers 4.57.6, RTX 4060 8GB.',
        '실행 코드는 `scripts/classroom/`. `run_pipeline.py`는 v1, `run_revision_pipeline.py`는 v2 전체 실행이다.',
        'probe/check/select 이름의 스크립트는 채택하지 않은 실험도 포함하며 모두 통과한 정책으로 간주하지 않는다.',
        '실행 당시 경로 `/home/aaron/ondevice-scene-memory`, 원본 교사 저장소 `/home/aaron/ObjectSAM`을 사용한다.',
        '다른 위치에서는 해당 상수와 보고서의 `${PROJECT_ROOT}`/`${OBJECTSAM_ROOT}`를 실제 경로로 설정한다.',
        '원본 ObjectSAM 교사: commit `c576c7350a77c048a372c174de4e628ff1e236c4`. 공식 모델 다운로드는 별도 필요하다.',
        '원본 RGB는 기존 프로젝트 recordings-v1의 ds_1118_121652에서 준비하고 manifest의 SHA256을 검증한다.',
        '프리릴리스의 재현 묶음을 프로젝트 루트에 풀고 samples.json의 경로 변수를 실제 루트로 치환한다.',
        '재현 묶음에는 v1/v2 인스턴스 맵·이름·분할 목록, CF FTL, 판정기/텍스트 특징과 수치 참조가 있다.',
        '원본 교실 사진/영상과 공식 대용량 선생 가중치는 재배포하지 않는다.',
        '앱 마스크 해독 비교 전에 `scripts/segmentation/build_bridge.py`로 Rust 평가 라이브러리를 빌드한다.',
        '자동 업로드는 사용자가 명시적으로 요청한 이번 실행에만 적용된다. main 병합/배포는 수행하지 않는다.']
    (folder / 'README.md').write_text('\n'.join(text) + '\n')
    changed = run(['git', '-c', 'core.quotepath=false', 'status', '--porcelain', '--untracked-files=all'], STAGE).splitlines()
    assert changed
    for row in changed:
        name = row[3:]
        assert name.startswith(('scripts/classroom/', 'docs/experiments/classroom-siglip2-v2-20261207/')), name
    secret = re.compile(rb'(?:gh[pousr]_[A-Za-z0-9]{24,}|github_pat_[A-Za-z0-9_]{24,}|sk-[A-Za-z0-9]{30,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----)')
    for src in list((STAGE / 'scripts/classroom').glob('*')) + list(folder.glob('*')):
        if src.is_file():
            assert src.stat().st_size < 5 * 1024 * 1024, src
            assert not secret.search(src.read_bytes()), 'Credential pattern: ' + src.name
    run(['git', 'add', '--', 'scripts/classroom', 'docs/experiments/classroom-siglip2-v2-20261207'], STAGE)
    run(['git', 'diff', '--cached', '--check'], STAGE)
    run(['git', '-c', 'user.name=Codex', '-c', 'user.email=codex@localhost', 'commit', '-m',
         '교실 CropFormer·SigLIP2 라벨 개선과 ObjectSAM 재학습 결과'], STAGE)
    commit = run(['git', 'rev-parse', 'HEAD'], STAGE)
    artifacts = REV / 'github-release-assets'; artifacts.mkdir(exist_ok=True)
    weight = artifacts / 'ObjectSAM-classroom-v2-best.pt'; shutil.copy2(comparison['candidate'], weight)
    bundle = artifacts / 'classroom-v1-v2-reproduction.tar.gz'; count = make_bundle(bundle)
    hashes = artifacts / 'SHA256SUMS'
    hashes.write_text(''.join(f'{sha(p)}  {p.name}\n' for p in [weight, bundle]))
    tag = 'classroom-siglip2-v2-20261207-' + commit[:8]
    notes = artifacts / 'release-notes.md'
    notes.write_text('교실 라벨 개선 후 10 epoch 재학습한 후보입니다. 배포 모델 교체가 아닙니다.\n\n' +
        '수치·제한사항: https://github.com/' + REPO + '/tree/' + BRANCH + '/docs/experiments/classroom-siglip2-v2-20261207\n\n' +
        '가중치와 v1/v2 자동 라벨·CropFormer 분할·보정 판정기·참조 지표 재현 묶음 및 SHA256을 포함합니다.\n' +
        '원본 교실 사진/영상과 공식 선생 가중치는 포함하지 않습니다. 사람 정답/새 촬영/보드 검증은 미완료입니다.\n')
    status('pushing', commit=commit, artifact_files=count)
    run(['git', 'push', 'origin', 'HEAD:refs/heads/' + BRANCH], STAGE)
    remote = run(['git', 'ls-remote', '--heads', 'origin', BRANCH], STAGE).split()[0]
    assert remote == commit
    commit_url = f'https://github.com/{REPO}/commit/{commit}'
    status('releasing', commit_url=commit_url)
    run(['gh', 'release', 'create', tag, '--repo', REPO, '--target', commit, '--prerelease',
         '--title', '교실 SigLIP2 라벨 개선·ObjectSAM 재학습 v2 후보', '--notes-file', notes,
         weight, bundle, hashes], STAGE)
    release = json.loads(run(['gh', 'api', f'repos/{REPO}/releases/tags/{tag}']))
    uploaded = {asset['name']: asset for asset in release['assets']}
    for local in [weight, bundle, hashes]:
        assert uploaded[local.name]['size'] == local.stat().st_size
    status('completed', commit_url=commit_url, release_url=release['html_url'],
           uploaded_assets=[p.name for p in [weight, bundle, hashes]], completed_at=now())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-config', action='store_true')
    args = parser.parse_args()
    if args.check_config:
        config = json.loads((REV / 'github-publication-config.json').read_text())
        assert config['authorized_by_user'] and run(['git', 'branch', '--show-current'], STAGE) == BRANCH
        assert not run(['git', 'status', '--porcelain'], STAGE)
        assert run(['git', 'rev-parse', 'HEAD'], STAGE) == config['base_sha256_git']
        for name, digest in config['source_files_sha256'].items(): assert sha(REV / 'publication-code-snapshot' / name) == digest
        assert json.loads(run(['gh', 'api', f'repos/{REPO}']))['permissions']['push']
        print('configuration, frozen source, clean isolated branch, GitHub push permission: passed')
        return
    lock = (REV / 'github-publication.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        while True:
            task = json.loads((REV / 'status.json').read_text())
            if task.get('phase') == 'completed' and task.get('whole_revision_completed'): break
            assert task.get('phase') != 'failed', '학습/비교 실패: ' + str(task.get('error'))
            pid = task.get('runner_pid'); cmd = Path(f'/proc/{pid}/cmdline')
            assert cmd.exists() and b'run_revision_pipeline.py' in cmd.read_bytes(), '작업 프로세스가 완료 전에 종료됨'
            status('waiting_for_training_and_comparison', training_phase=task.get('phase'))
            time.sleep(30)
        publication()
    except BaseException as exc:
        (REV / 'github-publication-error.txt').write_text(traceback.format_exc())
        status('failed', error=str(exc))
        raise


if __name__ == '__main__': main()
