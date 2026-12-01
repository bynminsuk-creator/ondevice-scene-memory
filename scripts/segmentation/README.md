# ObjectSAM 분할 진단 (CPU)

D435 컴퓨터실 녹화로 실행한 GPU 학습과 결과는 [D435 파인튜닝](../../docs/d435_finetuning.md)에 있다.
관련 스크립트는 `download_d435.py`, `prepare_d435.py`, `annotate_d435.py`, `train_d435.py`,
`finalize_d435.py`, `export_d435.py`와 `*d435_physical*` 주석 감사 도구다.

2026년 12월 1일 추가 실험은 [모델 비교와 라벨 검증](../../docs/ondevice_model_comparison.md)에 있다.
MobileOne 구조 검증, YOLOv8s/YOLO26s CPU 비교, partial-label 마스크 학습과 최종 test,
SAM 자동 마스크 비교, NPU용 raw head 준비 결과를 포함한다.
최종 test는 이 추가 실험에서 사용했으므로 이후 개발에서 미개봉 test로 취급하지 않는다.

목적은 작은 물체 누락과 마스크 불일치를 확인하고, 이후 분할 개선의 효과를 비교하는 것이다.
보드, SLAM, 이름 검색, 양자화는 실행하지 않는다.

## 재현

프로젝트 루트에서 Python 가상환경을 만든 뒤 실행한다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r scripts/segmentation/requirements.txt
mkdir -p models/original-v1 data/segmentation/raw
gh release download v1.0 --repo juyoung020/ObjectSAM --pattern ObjectSAM-416.onnx --dir models/original-v1 --skip-existing
curl --fail --location https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip --output data/segmentation/raw/annotations_trainval2017.zip
.venv/bin/python scripts/segmentation/evaluate.py prepare
.venv/bin/python scripts/segmentation/evaluate.py run --split dev
```

40장 선택(seed 2026), dev 20장 / test 20장. 선택은 가구·가전 9개 범주 중 하나가
표시된 COCO val2017 사진에서 무작위로 한다. 실제 실내인지 검수한 집합은 아니다.
`data/segmentation/manifest.json`에 이미지·정답·분할을 기록한다.
동일한 분할을 계속 사용하고 수정 후 확인할 test는 개발 중 열어보지 않는다.

결과는 `data/segmentation/results/report_dev.json`, 그림은 이미지 ID별 JPG다.
그림 왼쪽은 COCO 정답, 오른쪽은 conf=0.25 예측이다. 같은 색이 같은 물체를 뜻하지 않는다.

## 측정과 한계

- 주 지표는 전체 해상도 마스크의 일대일 IoU 매칭 기반 recall@0.5 / recall@0.75.
- 작은 물체는 COCO annotation 면적 32² 미만. 작은 물체 보조 지표는 각 GT의
  최선 마스크 IoU 기준으로, 전체의 일대일 매칭 지표와 정의가 다르다.
- crowd GT는 제외한다. 비어 있는 예측은 누락으로 계산한다.
- COCO의 80개 범주 밖 물체에는 정답이 없으므로 전체 예측을 오검출로 채점하지 않는다.
  따라서 open-world precision, F1, mAP를 보고하지 않는다.
- 벽·바닥·천장 GT가 없어 구조물 오검출은 이 도구로 정량 평가할 수 없다.
- conf 0.1 / 0.25 / 0.35 / 0.5는 선택되는 마스크의 변화를 본다.
  낮은 문턱에서 얻은 예측을 점수로 거른다. 추가된 낮은 점수 예측은 upstream의
  점수 내림차순 NMS·중복 제거에서 높은 점수 예측을 제거하지 않는다.
  재현율만으로 최적 문턱을 고르지 않는다.
- 공개 v1.0은 416 입력, raw 출력+NMS다. 프로젝트는 640 입력 end-to-end 출력이라
  이 결과를 현재 배포 파이프라인의 정확도로 해석할 수 없다.
- 기존 모델 개발에서도 COCO val을 평가·보정에 사용했다. 새 독립 벤치마크가 아니다.
- 이미지 출처·이용 조건: https://cocodataset.org/#termsofuse

## 외부 코드

`ref_detect.py`는 https://github.com/juyoung020/ObjectSAM 의
`archive/tools/ref_detect.py`를 수정 없이 가져온 AGPL-3.0 코드다.
커밋은 `UPSTREAM_COMMIT`, 라이선스는 이 폴더의 `LICENSE`에 보관했다.

## 같은 가중치로 416 / 640 비교

추가 내보내기 환경은 `requirements-export.txt`에 기록했다. CPU PyTorch를 먼저 설치한다.

```bash
.venv/bin/python -m pip install torch==2.14.1+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r scripts/segmentation/requirements-export.txt
gh release download v1.0 --repo juyoung020/ObjectSAM --pattern ObjectSAM-416.pt --dir models/original-v1 --skip-existing
.venv/bin/python scripts/segmentation/export_sizes.py
.venv/bin/python scripts/segmentation/evaluate.py run --split dev --model models/original-v1/exported-416/ObjectSAM.onnx --tag reexport416
.venv/bin/python scripts/segmentation/evaluate.py run --split dev --model models/original-v1/exported-640/ObjectSAM.onnx --tag resolution640
```

`export_sizes.py`는 공식 릴리스 체크포인트 SHA256을 확인하고, 두 크기 모두 raw 출력으로
내보낸 뒤 출력 크기를 검증한다. 재학습하지 않는다. 내보내기 기록은
`data/segmentation/export_sizes.json`이다.

기본 필터인 원형 격자 24칸은 입력 크기에 따라 원본 영상의 다른 크기를 의미한다.
면적은 입력 한 변의 제곱에 비례하므로, 다음 비교를 함께 수행한다.

```bash
# 416의 24칸과 거의 같은 상대 면적: 24 * (640/416)^2 ≈ 57
.venv/bin/python scripts/segmentation/evaluate.py run --split dev --model models/original-v1/exported-640/ObjectSAM.onnx --tag resolution640_area57 --area-min 57
# 640의 24칸과 거의 같은 상대 면적: 24 * (416/640)^2 ≈ 10
.venv/bin/python scripts/segmentation/evaluate.py run --split dev --model models/original-v1/exported-416/ObjectSAM.onnx --tag resolution416_area10 --area-min 10
```

이산 격자와 반올림으로 면적 기준이 완전히 같지는 않다. 태그별 결과를 별도 폴더에 보관한다.
실제 프로젝트의 `pipeline/src/seg.rs`는 다른 마스크 복원 방식을 쓰고 이 24칸 필터가
없다. 이 비교를 보드나 앱에 그대로 적용할 설정으로 해석하지 않는다.

## 실제 배포 모델 / 앱 코드 / GPU 학습

최신 기준과 첫 학습 실험의 결과는 `docs/segmentation_round1.md`에 있다.
배포 파일은 온디바이스 저장소의 `models-v1` 릴리스에 있다.

```bash
mkdir -p data/segmentation/release-models-v1
gh release download models-v1 --repo juyoung020/ondevice-scene-memory --pattern objectsam-onnx.tar.gz --pattern train-weights.tar.gz --pattern SHA256SUMS --dir data/segmentation/release-models-v1 --skip-existing
```

받은 묶음의 SHA256을 `SHA256SUMS`와 대조한다. ONNX 묶음을 `models/`, 학습 가중치
묶음을 `models/release-v1/`에 푼다. 실제 ONNX 파일 SHA256은
`ec242882ddea4f19fccb919960b1279d3120387b336f9b23192243a08139518a`다.

`app_bridge.rs`는 앱의 `pipeline/src/seg.rs`를 직접 포함한다. `build_bridge.py`는
시스템 rustc를 사용하거나, 현재 작업 공간에서는 아래 방식으로 확보한 로컬 rustc를 사용한다.
이 예는 시스템에 패키지를 설치하지 않는다.

```bash
mkdir -p data/segmentation/rust-packages
cd data/segmentation/rust-packages
apt download rustc libstd-rust-dev libstd-rust-1.75
cd ../../..
mkdir -p data/segmentation/rust-local
# 위 deb 파일들을 dpkg-deb -x <파일> data/segmentation/rust-local 로 풀기
.venv/bin/python scripts/segmentation/build_bridge.py
.venv/bin/python scripts/segmentation/evaluate.py run --split dev --decoder app --backend onnx --model models/ObjectSAM-416_640.onnx --tag app640_release
.venv-gpu/bin/python scripts/segmentation/evaluate.py run --split dev --decoder app --backend torch --model models/release-v1/ObjectSAM-416.pt --tag app640_gpu
.venv/bin/python scripts/segmentation/review_errors.py
```

앱 decoder의 비교 그림은 기본값 conf=0.35를 사용한다. `--backend torch`는 CUDA가
필요하고, end-to-end head를 선택한다. `data/segmentation/app_bridge_build.json`에
앱 소스·연결부·라이브러리 해시를 기록하고 실행 전 일치 여부를 검사한다.
`app_bridge.rs`가 포함하는 앱 코드는 루트 `LICENSE.md`를 따른다.

첫 합성 보조학습은 아래와 같이 재현한다. 실제 장면 미세조정용 데이터로 혼동하지 않는다.
같은 실험 폴더가 있으면 덮어쓰지 않도록 중단한다.

```bash
.venv-gpu/bin/python scripts/segmentation/prepare_pilot.py
.venv-gpu/bin/python scripts/segmentation/train_pilot.py
.venv-gpu/bin/python scripts/segmentation/evaluate.py run --split dev --decoder app --backend torch --model runs/segmentation-pilot/small-cutouts-v1/weights/last.pt --tag pilot_small_cutouts
```

이 후보는 실제 사진 dev 성능이 낮아 **채택하지 않았다**. 원본 모델을 바꾸지 않았으며,
같은 합성 학습을 반복하면 좋아질 것이라고 가정하지 않는다.

## 실제 배경 사진의 라벨 검토

`prepare_real_review.py`는 64장 중 시각 검토로 고른 20장에 대해 기존 주석과
모델 후보를 분리한다. `propose_missing_masks.py`는 명시된 박스 prompt로 SAM
마스크 후보만 만든다. `finalize_real_review.py`는 기록된 검토 결정을 적용한다.
결과와 한계는 `docs/real_scene_annotation_review.md`를 본다.

이 결과는 partial labels이며 stock YOLO 학습용 데이터가 아니다.
미라벨 부분을 배경으로 처리하지 않도록 ignore mask를 별도로 저장한다.
이번 단계에서는 추가 학습을 실행하지 않는다.
