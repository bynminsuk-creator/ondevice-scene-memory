# 2026년 12월 1일 실험 근거

[5가지 진행 현황](../../five_tasks_status.md)의 수치를 확인하기 위한 작은 JSON 사본이다.
`evidence_index.json`에 원래 작업 경로와 SHA256이 있다.

| 파일 | 내용 |
|---|---|
| `model_comparison.json` | 같은 dev 사진의 YOLO CPU 비교와 실제 추론 모드 |
| `mobileone_probe.json` | 임의 가중치 backbone 연결·fusion·ONNX·CPU 검사 |
| `coco_partial_finetune.json` | D435 이전 마스크 전용 파일럿 비교 |
| `coco_label_audit.json` | 이전 20장·239개 마스크 구조 검사 |
| `npu_head_parity.json` | 기존 모델과 이전 후보의 raw head ONNX·Rust 해독 일치 |
| `d435_summary.json` | 컴퓨터실 학습 규모·선택 후보·부분 평가 요약 |
| `d435_history.json` | 보강 설정의 8 epoch별 손실·검증·기존 dev 지표 |
| `d435_selection.json` | 검증 기준으로 고정한 6 epoch 후보와 해시 |
| `d435_export.json` | 후보 ONNX와 Torch·앱 검사 |
| `d435_physical_test.json` | 사후 검토한 실제 물체 10개의 진단 |
| `d435_label_audit.json` | 240장 자동 부분 라벨의 파일·좌표 검사 |
| `partial_loss_smoke.json` | GPU gradient와 미라벨 영상의 hard-background 억제 검사 |

수치 해석은 [D435 보고서](../../d435_finetuning.md)를 따른다.
특히 화면 속 사람을 포함한 원래 자동 평가 결과와 사후 물리적 물체 진단을 구분한다.
원본 영상, 가중치와 전체 주석·실험 이력은
[실험용 릴리스](https://github.com/bynminsuk-creator/ondevice-scene-memory/releases/tag/ai-progress-2026-12-01) 및
[데이터 원본 릴리스](https://github.com/juyoung020/ondevice-scene-memory/releases/tag/recordings-v1)에 연결되어 있다.
