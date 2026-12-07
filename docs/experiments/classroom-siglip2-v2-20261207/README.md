# CropFormer·SigLIP2 교실 라벨 개선 및 ObjectSAM 재학습

원본 교실 RGB 3,807장 → 원본 CropFormer 분할 → SigLIP2 이름 → 벽·바닥·천장 제외 → 기존 YOLO26n ObjectSAM 재학습.

v1에서 벽 잔존과 모니터/책상 오제외를 확인해 v2를 추가했다. SigLIP2 giant를 고정하고 학습 구간 13프레임의
AI 검수 47마스크로 영역/내부 조각 판정기를 보정했다. 면적 ≥4487px·선생 점수 ≥0.5만 새 판정을 적용한다.
작은 마스크는 v1 라벨을 유지한다. 원본 CropFormer 분할 픽셀은 바꾸지 않았다. 수정 없는 zero-shot이 아니다.

별도 8프레임 33영역 사전 고정 AI 검수는 배경 11/11 제외·물체 22/22 보존. 같은 녹화의 작은 표본이고 사람 정답이 아니다.
같은 686장과 같은 참조 라벨별로 세 모델을 비교한다. v1 참조의 수치와 v2 참조의 수치를 직접 증감으로 해석하지 않는다.

| 자동 참조 | 모델 | mask mAP50 | mask mAP50–95 |
|---|---|---:|---:|
| v1_auto | original | 0.358746 | 0.176913 |
| v1_auto | v1 | 0.579755 | 0.357798 |
| v1_auto | v2 | 0.578041 | 0.361802 |
| v2_auto | original | 0.362419 | 0.178298 |
| v2_auto | v1 | 0.585769 | 0.360890 |
| v2_auto | v2 | 0.594443 | 0.371560 |

자세한 수치와 배경/물체 검수 결과는 이 폴더의 JSON 및 `결과요약.txt`에 있다.
기존 배포 모델 보존. 새 촬영 일반화, ONNX/INT8, 보드 속도, 3D 물체 등록 검증은 남았다.

## 실행 환경과 재현

Python 3.10, Torch 2.14.1+cu130, Ultralytics 8.4.171, transformers 4.57.6, RTX 4060 8GB.
실행 코드는 `scripts/classroom/`. `run_pipeline.py`는 v1, `run_revision_pipeline.py`는 v2 전체 실행이다.
probe/check/select 이름의 스크립트는 채택하지 않은 실험도 포함하며 모두 통과한 정책으로 간주하지 않는다.
실행 당시 경로 `/home/aaron/ondevice-scene-memory`, 원본 교사 저장소 `/home/aaron/ObjectSAM`을 사용한다.
다른 위치에서는 해당 상수와 보고서의 `${PROJECT_ROOT}`/`${OBJECTSAM_ROOT}`를 실제 경로로 설정한다.
원본 ObjectSAM 교사: commit `c576c7350a77c048a372c174de4e628ff1e236c4`. 공식 모델 다운로드는 별도 필요하다.
원본 RGB는 기존 프로젝트 recordings-v1의 ds_1118_121652에서 준비하고 manifest의 SHA256을 검증한다.
프리릴리스의 재현 묶음을 프로젝트 루트에 풀고 samples.json의 경로 변수를 실제 루트로 치환한다.
재현 묶음에는 v1/v2 인스턴스 맵·이름·분할 목록, CF FTL, 판정기/텍스트 특징과 수치 참조가 있다.
원본 영상·개별 RGB 프레임 폴더 전체와 공식 대용량 선생 가중치는 재배포하지 않는다. 사용자 요청으로 RGB가 포함된 결과 사진은 아래에 공개했다.
앱 마스크 해독 비교 전에 `scripts/segmentation/build_bridge.py`로 Rust 평가 라이브러리를 빌드한다.
자동 업로드는 사용자가 명시적으로 요청한 이번 실행에만 적용된다. main 병합/배포는 수행하지 않는다.

## 실제 사진 결과 (2026-12-08 추가)

![배경 오검출 전후](visuals/background/background-summary.jpg)

![원본 RGB 위의 물체 인식](visuals/objects/objects-summary.jpg)

[전체 사진 보기](visuals/README.md) · [배경 11영역 전부](visuals/background/README.md) · [물체 인식 6장](visuals/objects/README.md).
사용자 요청으로 RGB가 포함된 결과 패널과 물체 예측 PNG를 추가 공개했다. 원본 영상/프레임 폴더 전체는 포함하지 않는다.
사진 원본 바이트와 모델 예측은 바꾸지 않았다. 모델 결과의 분리/병합 오류도 그대로 보인다.
