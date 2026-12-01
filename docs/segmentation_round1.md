# 실제 배포 모델 기준과 첫 보조학습 실험 (2026-11-17)

## 결과

실제 배포 모델을 확보하고 앱의 Rust 전처리·마스크 복원 코드를 직접 호출하는
평가 경로를 만들었다. RTX 4060에서 짧은 보조학습 5 epoch를 실행했으나,
실제 사진 dev 성능이 떨어져 **후보를 채택하지 않았다**. 기존 가중치·기본 설정은 보존했다.

## 배포 파일과 GPU 기준 확인

원본 온디바이스 저장소의 [models-v1 릴리스](https://github.com/juyoung020/ondevice-scene-memory/releases/tag/models-v1)에
PC용 모델과 학습용 가중치가 배포되어 있었다. 초기에 ObjectSAM 저장소의 v1.0 릴리스만
확인하면서 이 묶음을 놓쳤다. 이번에 다음을 받았고 `SHA256SUMS`를 대조했다.

- `objectsam-onnx.tar.gz` → `models/ObjectSAM-416_640.onnx`.
- `train-weights.tar.gz` → `models/release-v1/`의 학습용 가중치들.
- ONNX SHA256: `ec242882ddea4f19fccb919960b1279d3120387b336f9b23192243a08139518a`.
- 학습 체크포인트 `ObjectSAM-416.pt` SHA256:
  `2917144d060151f6ac0a7b7dcfeb55e4ee98148c51befb09bb8438ba028a5dd4`.
  ObjectSAM v1.0 공개 체크포인트와 동일했다.
- 실제 ONNX 메타데이터: Ultralytics 8.4.197, 640, end2end=True,
  opset 18. 출력 `[1,300,38]` + `[1,32,160,160]`.

`app_bridge.rs`가 `pipeline/src/seg.rs`를 직접 포함한다. Rust `letterbox`와 `decode`를
평가용 공유 라이브러리로 빌드하여 Python에서 호출한다. 별도 Python 마스크 복제 구현을
사용하지 않으며, 마스크 최소 면적·NMS를 추가하지 않는다. 이후 3D 조각 제거와
물체 기억은 이번 프레임 분할 평가에 포함하지 않았다.

배포 ONNX(CPU)와 공개 체크포인트의 end-to-end GPU 추론을 같은 20장에 적용했다.
conf 0.1/0.25/0.35/0.5의 집계가 모두 일치했다. conf 0.35의 GT별 best IoU 차이는
최대 약 9.6e-6이었다. 소스·라이브러리 해시를 확인하므로 앱 코드가 바뀌면 다시 빌드해야 한다.
이 확인은 해당 표본에서의 일치이며 모든 입력의 비트 동일성을 보증하지 않는다.

Rust 컴파일러가 없어서 Ubuntu의 rustc/libstd 패키지를 내려받아 `data/segmentation/rust-local/`
아래에만 풀어 사용했다. 시스템 Rust·커널·드라이버는 변경하지 않았다.

## 오류 검토 목록

dev 20장/정답 물체 145개에서 자동 분류한 검토 대상은 105개다.

| 자동 분류 | 물체 수 | 의미 |
|---|---|---|
| 낮은 점수에서 마스크 발견 | 32 | conf 0.35에서는 IoU<0.5, conf 0.1에서는 IoU>=0.5 |
| 후보 마스크 불일치 | 26 | conf 0.1에서도 best IoU가 0.1~0.5 |
| 대응 마스크 없음 | 33 | conf 0.1 이상 예측 중 best IoU<0.1 |
| 경계·범위 검토 | 14 | conf 0.35의 best IoU가 0.5~0.75 |

이 분류는 GT별 best match라 일대일 매칭 recall과 수가 다르다. `대응 마스크 없음`은
검사한 최소 점수 0.1 이상에서의 결과일 뿐, 모델의 모든 후보가 없다는 뜻은 아니다.
자동 분류를 사람이 검수한 라벨 오류 판정으로 간주하지 않는다.

- CSV: `data/segmentation/review/errors.csv`.
- 작은 물체 확대 그림: `data/segmentation/review/small_objects.jpg`.
- 원본 사진과 예측 비교: `data/segmentation/results/app640_gpu/<이미지ID>.jpg`.

## 학습 실험

COCO에는 80개 범주 밖 물체의 정답이 없으므로, 원본 실내 사진의 COCO 정답만으로
학습하면 라벨 없는 진짜 물체를 배경으로 가르칠 위험이 있다. 첫 실험은 그 문제를
피하려고 COCO train2017 정답 물체만 잘라 단색 배경에 배치한 **합성 보조학습**으로 한정했다.
실제 방 영상의 미세조정이라고 주장하지 않는다.

- 원본 후보 64장: 학습 소스 48장, 합성 검증 소스 16장. 서로 이미지 ID가 겹치지 않는다.
- 사용할 수 있는 물체 조각: 학습 331개, 합성 검증 106개.
- 합성 사진: 학습 192장, 검증 32장. 물체 여러 개를 작은 크기·중간 크기로 배치.
- 평가용 COCO val2017 dev/test 40장과 ID 중복 없음. dev/test는 학습에 사용하지 않았다.
- 물체가 닿거나 겹치는 경우는 이 첫 실험에 포함하지 않았다.
- 기존 YOLO26n, 입력 640, RTX 4060, batch 4, FP32, SGD lr 0.0003,
  backbone 0~10 고정, 5 epoch. 학습기 표시 VRAM 약 1.3 GB.
- seed 20261117. 학습 인수와 소스 해시는 `data/segmentation/pilot_training.json`.
- 결과 가중치: `runs/segmentation-pilot/small-cutouts-v1/weights/last.pt`.

## 실제 사진 dev 비교와 판정

같은 앱 Rust decoder, 같은 GPU 경로, 같은 dev 20장/145개 정답, conf 0.35:

| 항목 | 기존 배포 가중치 | 보조학습 후보 |
|---|---|---|
| 일대일 IoU>=0.5 매칭 | 51/145 (35.2%) | 39/145 (26.9%) |
| 일대일 IoU>=0.75 매칭 | 38/145 (26.2%) | 23/145 (15.9%) |
| 작은 물체 best-match IoU>=0.5 | 2/49 | 0/49 |
| 예측 마스크/장 | 8.6 | 9.9 |

0.1/0.25/0.35/0.5 모두에서 후보의 recall50/recall75가 기존보다 낮았다.
합성 검증 결과가 실제 사진 개선을 보장하지 않았다. 실패 후보를 배포하지 않고,
미사용 test 20장도 열어 보지 않았다.

이 표는 COCO 80개 범주의 정답에 대한 제한된 진단이다. open-world precision/F1/mAP,
벽·바닥 오검출은 측정하지 못했다. 앞선 raw-output/NMS 416·640 결과와 처리 경로가
다르므로 직접 전후 비교하거나 현재 배포 정확도로 혼용하지 않는다.

## 다음 개선 방향

1. 합성 자료만 추가하는 방향은 이번 후보에서는 채택하지 않는다.
2. 실제 배경을 유지한 실내 자료와 물체 단위 정답을 확보·검수한다.
   후보 원본 사진은 `data/segmentation/pilot/source_images/`에 64장 있지만,
   COCO 정답만으로 open-world 학습용 라벨이 완성된 것은 아니다.
3. 32개의 점수 제한 사례와 59개의 마스크 불일치/누락 사례를 분리해 검토한다.
   점수 제한 사례를 마스크 학습 실패로 오인하지 않는다.
4. 기존의 다양한 장면 데이터를 함께 쓰거나 보존 손실을 검토해, 특정 자료에
   미세조정하면서 기존 물체 검출이 나빠지는지 확인한다.
5. 선택된 후보만 마지막 test 집합과 실제 카메라 장면에서 확인한다.

소스 해시, dev 분리, 합성 라벨 좌표·형식, Rust 레터박스·전체 마스크 복원 검사를 통과했다.
보드 실행·양자화·전력 검증은 이번에 수행하지 않았다.

## 추가 원인 조사: 왜 보조학습 후 낮아졌나

확정된 단일 원인은 없다. 합성 자료가 실제 장면과 다르고 원래 학습 장면을 함께
보지 않은 점, 원래의 under-segmentation penalty를 이번 표준 Ultralytics 학습에서
재현하지 않은 점이 조사 대상이다. 서로 다른 조건을 한 번에 바꾼 첫 pilot이라
실패를 특정 요인 하나에 귀속할 수 없다.

기록에서 확인한 사항:

- 합성 학습의 seg loss는 1.515→0.595로 낮아졌지만 실제 dev 성능은 하락했다.
  합성 검증 사진에서도 mask mAP50-95가 0.771→0.746이어서 검증 마스크 품질이
  계속 좋아진 실험도 아니다. 그 수치를 실제 사진 정확도로 사용하지 않는다.
- 동결한 backbone의 가중치 80개와 BN running_mean 40개 텐서는 그대로였다.
- 학습한 neck/head의 BN running_mean 94개 텐서는 바뀌었다. backbone 동결만으로
  나머지 표현·점수·마스크가 유지되는 것은 아니다.
- 의도한 lr0=0.0003에 비해 `warmup_bias_lr` 기본값 0.1을 남겨 둔 설정상 한계가
  있었다. 이를 데이터 문제와 구분하기 위해 아래 재학습 대조를 수행했다.

같은 20장, 실제 앱 decoder, conf 0.35:

| 조건 | 일대일 IoU>=0.5 | 일대일 IoU>=0.75 |
|---|---|---|
| 원본 | 51/145 | 38/145 |
| 첫 pilot | 39/145 | 23/145 |
| pilot의 BN 통계만 원본으로 복원한 사본 | 26/145 | 20/145 |
| pilot의 최종 one-to-one 점수 편향 3개만 원본으로 복원한 사본 | 39/145 | 23/145 |
| warmup_bias_lr만 0.1→0.0003으로 낮춰 처음부터 재학습 | 38/145 | 23/145 |

마지막 대조는 실험명·결과 경로 이외에 warmup_bias_lr만 바뀌었음을 args.yaml로
검사했다. 데이터, 초기 가중치, seed, epoch와 나머지 학습 조건은 유지했다.
낮은 문턱 0.1에서도 새 후보가 원본으로 회복하지 않았으므로, conf=0.35 한 점에서
발생한 현상만은 아니다. 다만 점수 변화와 마스크 변화의 기여를 완전히 분리한 것은 아니다.

BN 복원은 학습한 가중치와 예전 통계를 섞는 진단이므로, 회복하지 않았다는 결과로
BN의 영향을 완전히 배제할 수 없다. 최종 점수 편향 3개 복원 역시 모든 점수
calibration 변화를 되돌리는 검사는 아니다.

**현재 판정:** 첫 합성-only 보조학습은 이 실제 사진 표본에서 실패했고,
warmup 편향 학습률 하나를 고치는 것만으로 해결되지 않았다. 도메인 차이와
원래 학습 능력 보존 실패가 유력한 설명이지만 아직 원인이 증명된 것은 아니다.
실제 장면의 문맥을 유지한 자료와 기존 장면을 함께 학습하는 다음 실험이 필요하다.

재현 가능한 대조:

```bash
.venv-gpu/bin/python scripts/segmentation/train_pilot.py --name small-cutouts-low-bias-lr --warmup-bias-lr 0.0003
.venv-gpu/bin/python scripts/segmentation/evaluate.py run --split dev --decoder app --backend torch --model runs/segmentation-pilot/small-cutouts-low-bias-lr/weights/last.pt --tag diagnostic_low_bias_lr
```

진단 원시 기록은 `data/segmentation/pilot_diagnosis.json`.
어떤 진단 후보도 기본 모델로 바꾸지 않았고 최종 test는 계속 미사용이다.
