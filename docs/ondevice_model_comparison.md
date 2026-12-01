# 온디바이스 AI 모델 비교와 라벨 검증

GPU 접근 복구 후 실행한 D435 컴퓨터실 학습 결과는 [D435 파인튜닝](d435_finetuning.md)에 있다.
아래 GPU 사용 불가 기록은 접근 복구 전 CPU 실험 당시 상태다.

2026년 12월 1일. 기준 장치는 기존 저장소에 기록된 Raspberry Pi 5와 DEEPX DX-M1이다.
현재 환경에서 CPU 실험과 소규모 파인튜닝을 실행했다. 기본 배포 모델은 유지한다.
파인튜닝 후보는 최종 test에서 지표가 엇갈려 채택하지 않았다.

| 요청 | 확인한 결과 | 남은 작업 |
|---|---|---|
| MobileOne backbone 사용 가능성 | S0/S1과 기존 YOLO26 neck의 연결, 역전파, feature ONNX 변환 통과 | 사전학습 가중치를 사용한 정확도와 DX-M1 컴파일·실측 |
| CropFormer 대안 | 공개 EntitySeg 수치 비교, SAM 2.1 tiny 자동 마스크 실험 | CropFormer와 대안의 같은 사진·같은 GPU 직접 비교 |
| ObjectSAM 파인튜닝 | 실제 사진 16장 학습, 별도 4장·dev 20장·최종 test 20장 비교 완료 | 전체 모델 학습 및 실내 카메라 데이터 확장 |
| YOLOv8s와 YOLO26n/s | v8s·26s 직접 CPU 비교, n 공식 수치와 기존 ObjectSAM n 진단, NPU 입력 모델 준비 | 같은 라벨로 n/s를 학습한 비교와 INT8 보드 실측 |
| 라벨 검증 | 기존 20장·239개 마스크 무결성 검사와 비교 그림 재검토 | 누락 물체·애매한 경계의 완전 주석 |

GPU는 `nvidia-smi`와 PyTorch CUDA 검사에서 사용할 수 없었다. SSH는 소켓 생성 단계에서
차단됐고 DX-COM은 설치되어 있지 않다. 이 문서의 신규 측정은 Ryzen 5 5600 CPU,
PyTorch 2.14.1+cpu, Ultralytics 8.4.171, 4개 스레드 기준이다.

## 기준 모델과 비교 범위

`train/ObjectSAM/README.md`의 최신 학습 설명은 YOLOv8s-seg 기반이지만,
실제 배포 파일 `models/ObjectSAM-416_640.onnx`의 학습 체크포인트는 **YOLO26n-seg, object 1클래스**다.
체크포인트 YAML과 실제 네트워크를 확인했다. 배포 ONNX SHA256은
`ec242882ddea4f19fccb919960b1279d3120387b336f9b23192243a08139518a`다.

COCO의 80종 밖 물체에는 평가 정답이 없다. 아래 직접 측정한 정확도는
정답이 있는 물체에 대한 클래스 무관 마스크 일대일 매칭 재현율이다.
open-world precision, F1, mAP나 벽·바닥 오검출률로 해석하지 않는다.
원래 모델 개발에서도 COCO val을 사용했으므로 독립적인 외부 벤치마크도 아니다.

## MobileOne 연결 검증

공개 MobileOne S0/S1 구조를 따르는 feature 전용 구현을 작성했다.
MobileOne 사전학습 가중치는 로컬에 없어 임의 가중치로 구조를 검사했다.
Apple의 1 ms 수치는 iPhone 12 Pro 분류 모델 측정이며 이 프로젝트 속도를 뜻하지 않는다.
출처: [MobileOne 공식 구현](https://github.com/apple-aiml-research/ml-mobileone).

입력은 `[1,3,640,640]`이고, stride 8·16·32의 feature를 1×1 adapter로
기존 YOLO26n neck의 채널 `[128,128,256]`에 연결했다.
최종 검출 `[1,300,38]`, prototype `[1,32,160,160]` 출력과 adapter·backbone 역전파를 확인했다.
학습 분기 통합 전후와 ONNX Runtime 출력의 최대 절대 오차는 모두 1e-7 미만이었다.
feature ONNX의 연산은 Conv와 ReLU다. NPU 지원 여부는 컴파일 결과로 추가 확인해야 한다.

| 구성 | feature 파라미터 | adapter 파라미터 | backbone CPU 중앙값 | 연결한 전체 모델 CPU 중앙값 |
|---|---:|---:|---:|---:|
| 기존 YOLO26n | 1,361,288 | 0 | 21.7 ms | 51.2 ms |
| MobileOne S0 | 1,053,504 | 311,808 | 33.9 ms | 67.7 ms |
| MobileOne S1 | 3,483,840 | 418,304 | 64.6 ms | 100.0 ms |

동일한 fused neck, 고정 임의 입력, warmup 3회 후 15회 측정한 구조 비교다.
기존 YOLO26n도 fusion을 적용했다. S0는 adapter를 합치면 기존 backbone과
파라미터가 비슷하고 CPU 지연도 증가했다. **연결은 가능하지만 현재 채택할 근거는 부족하다.**
이 실험은 학생 YOLO backbone 연결 검증이다. CropFormer의 HorNet-L을 바로 바꾸는 구현은 아니다.

기록: `data/segmentation/round2/mobileone/report.json`.

## CropFormer 대안

현재 CropFormer는 오프라인 라벨 생성용 선생 모델이며 backbone은 HorNet-L이다.
선생 전체를 바꾸는 것과 그 안의 backbone을 바꾸는 것을 구분한다.

| 선생 모델 | Backbone | 공개 EntitySeg 저해상도 APᵉ | 고해상도 APᵉ |
|---|---|---:|---:|
| CropFormer | HorNet-L | 49.1 | 51.5 |
| Mask2Former | HorNet-L | 47.1 | 49.2 |
| CropFormer | Swin-L | 45.8 | 48.2 |
| CropFormer | Swin-T | 40.6 | 43.0 |
| Mask2Former | Swin-T | 38.8 | 40.7 |

공개 수치와 가중치 목록은 [CropFormer 공식 저자 저장소](https://github.com/qqlu/Entity/tree/main/Entityv2)에 있다.
Mask2Former HorNet-L은 같은 backbone으로 crop 결합 경로를 바꾸는 후보이고,
Swin-T는 모델 크기를 줄이는 후보지만 두 경우 모두 공개 정확도는 낮다. 속도 이득은 별도 측정 대상이다.

E-SAM ViT-H는 논문의 EntitySeg-LR에서 APᵉ 48.9를 보고한다.
논문의 다른 표에 나오는 50.2를 LR 49.1과 비교하면 안 된다.
확인한 [저자 저장소](https://github.com/weimingz996/E-SAM)는 웹페이지·그림 중심이며
실행 가능한 추론 구현을 확인하지 못했다.
출처: [E-SAM ICCV 2025 논문 표 2](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_E-SAM_Training-Free_Segment_Every_Entity_Model_ICCV_2025_paper.pdf).

로컬에 있는 SAM 2.1 tiny도 GT prompt 없이 16×16 균일 격자로 실행했다.
학습 원본에서 분리한 4장, 알려진 정답 33개에 대한 결과다.

| 모델 | 생성 마스크 합계 | IoU 0.5 매칭 | IoU 0.75 매칭 | 사진당 CPU 시간 |
|---|---:|---:|---:|---:|
| SAM 2.1 tiny 자동 생성 | 36 | 2/33 | 2/33 | 약 15~19초 |
| 기존 ObjectSAM conf 0.35 | 51 | 8/33 | 3/33 | 약 0.04~0.06초 |

SAM은 1024 입력, quality 0.88, stability 0.95, crop 추가 없음이다.
16×16은 기본 32×32보다 성긴 설정이며 이 결과로 SAM 전체 성능을 판단하지 않는다.
구조물·부품 마스크를 물체 단위로 고르는 정책도 필요하다.
CropFormer 가중치와 실행 GPU가 없어 CropFormer와의 현지 직접 비교는 완료하지 못했다.
**선생은 CropFormer HorNet-L을 유지하고, SAM은 주석 보조로 활용한다.**
SAM 사용 근거: [공식 SAM 2 구현](https://github.com/facebookresearch/sam2).
원시 기록과 비교 그림: `data/segmentation/round2/sam_teacher/`.

## ObjectSAM 파인튜닝

기존 합성 데이터 실험과 달리 실제 배경을 유지한 검토 사진을 사용했다.
20장을 seed 20261201로 학습 16장·holdout 4장으로 고정했고 COCO dev/test와 ID 중복이 없다.
전체 가중치 중 마스크 prototype과 계수의 마지막 투영 5,280개 파라미터만
Adam, lr 1e-4, 3 epoch로 조정했다. 실제 supervision은 매칭된 119개 인스턴스다.

확인된 물체 픽셀만 hard-label 손실에 넣고 unknown·crowd·padding은 제외했다.
다른 확정 인스턴스의 픽셀은 해당 마스크의 음성 supervision으로만 사용했다.
unknown 영역에는 원래 모델과의 출력 일관성 손실을 사용했다.
그 외 가중치와 모든 BN running 통계는 보존했다. 박스와 점수도 그대로다.
따라서 이 실험은 **이미 있는 후보 마스크를 조정**하며 누락 검출 복구는 다루지 않는다.

실제 앱의 Rust 전처리·마스크 복원과 ONNX Runtime으로 평가했다.
conf 0.35에서 결과는 다음과 같다.

| 평가 집합 | 기존 IoU 0.5 매칭 | 후보 IoU 0.5 매칭 | 기존 IoU 0.75 매칭 | 후보 IoU 0.75 매칭 |
|---|---:|---:|---:|---:|
| 학습 원본 holdout 4장 | 8/33 | 9/33 | 3/33 | 4/33 |
| dev 20장 | 51/145 | 52/145 | 38/145 | 40/145 |
| 최종 test 20장 | 66/169 | 67/169 | 53/169 | 52/169 |

작은 물체 best-match IoU 0.5는 dev 2/49, test 8/68로 전후 동일했다.
후보를 dev 결과로 먼저 고정하고 test를 열었다. test를 보고 다시 조정하지 않았다.
이번 test는 이제 개발에 사용하지 않은 미개봉 집합이 아니므로 이후 모델 선택에는 새 test가 필요하다.
이미지 단위 bootstrap에서 test 개선의 95% 구간은 두 지표 모두 0을 포함했다.
**이번 후보는 채택하지 않는다.**

후보는 `runs/segmentation-round2/partial-mask-retention-v1/last.pt`와 `last.onnx`에 보관했다.
학습 당시 소스 사본과 설정은 같은 폴더의 `training_source.py`, `experiment.json`에 있다.
결과는 `data/segmentation/round2/finetune_comparison.json`, test 전 선택 기록은
`data/segmentation/round2/final_selection.json`에 있다.

## YOLOv8s와 YOLO26n 및 YOLO26s

이 프로젝트는 인스턴스 분할이 필요하므로 모두 `-seg` 모델을 비교한다.
공식 COCO 수치는 아래와 같다. GPU 종류가 서로 다른 문서의 TensorRT 속도는 비교하지 않았다.

| 모델 | 공식 COCO mask AP | 파라미터 | FLOPs |
|---|---:|---:|---:|
| YOLOv8s-seg | 36.8 | 11.8M | 40.1B |
| YOLO26n-seg e2e | 33.9 | 2.7M | 9.3B |
| YOLO26s-seg e2e | 40.0 | 10.4M | 34.5B |

출처: [YOLOv8 공식 표](https://docs.ultralytics.com/models/yolov8/),
[YOLO26 공식 표](https://docs.ultralytics.com/models/yolo26/).

로컬 dev 20장·145개 정답, 640 정사각 입력, conf 0.35, max_det 300,
Ultralytics의 원본 크기 마스크 복원으로 직접 비교했다.

| 가중치와 추론 방식 | IoU 0.5 매칭 | IoU 0.75 매칭 | 작은 물체 best-match | CPU 추론 중앙값 |
|---|---:|---:|---:|---:|
| YOLOv8s COCO NMS | 69/145 | 55/145 | 8/49 | 103.7 ms |
| YOLO26s COCO NMS | 73/145 | 57/145 | 9/49 | 99.5 ms |
| YOLO26s COCO e2e | 67/145 | 53/145 | 6/49 | 98.7 ms |
| 기존 ObjectSAM YOLO26n e2e | 50/145 | 38/145 | 1/49 | 36.5 ms |

이 표의 ObjectSAM은 증류된 1클래스 모델이고 나머지는 COCO 80클래스 사전학습 모델이다.
따라서 마지막 행으로 n/s 구조의 정확도 차이를 추정할 수 없다.
COCO 사전학습 YOLO26n 가중치는 로컬에 없고 셸 네트워크로 받지 못했다.
또한 이 표는 Ultralytics decoder이므로 앞의 앱 decoder 표와 수치가 다르다.
**26s는 다음 학습 후보로 유효하지만, 현재 ObjectSAM을 대체할지는 같은 라벨로 학습해 판단해야 한다.**

DEEPX는 YOLO26 segmentation 경로를 제공한다.
최신 Ultralytics DEEPX export의 DX-COM 2.5 파일 형식 v9에는 DXRT 3.5 이상이 필요하다.
저장소의 기존 DXRT 3.4 경로는 DX-COM 2.4.1과 raw head 출력 방식을 기준으로 한다.
보드 버전 확인 없이 최신 export 파일을 넣지 않는다.
출처: [Ultralytics DEEPX 문서](https://docs.ultralytics.com/integrations/deepx/),
[DEEPX 버전 표](https://github.com/DEEPX-AI/dx-all-suite/blob/main/docs/source/04_Version_Compatibility.md),
[DEEPX 모델 지원](https://developer.deepx.ai/tech-docs/2.4.0/DX-AllSuite/DX-AllSuite_Architecture_Overview/).

기존 모델과 파인튜닝 후보에서 3단계의 box·score·mask coefficient head 9개와 prototype을
추출했다. TopK를 제거한 ONNX를 앱의 실제 Rust `heads_to_det`로 해독해,
dev 5장씩 원래 ONNX 출력과 대조했다. 최대 절대 오차는 1.2e-7 이하였다.
ONNX를 준비한 상태이며 `.dxnn` 컴파일·INT8 정확도·NPU 지연·전력·SLAM 동시 실행은 남아 있다.
COCO 80클래스 모델을 앱에 바로 넣으면 단일 object 클래스 계약에 맞지 않는다.

준비 파일은 `data/segmentation/round2/npu/`에 있다.
`calibration-smoke.json`의 16장은 학습 사진만 쓰는 컴파일 점검용이며,
실제 보정에는 배포 카메라 장면을 추가해야 한다. test 사진은 보정에 사용하지 않았다.

## 라벨 검증

기존 검토 결과 20장·239개 마스크를 다시 검사했다.
원본 이미지 해시, 크기, RLE, 면적, bbox, 이미지·주석 ID, 평가 집합과의 분리,
known/ignore의 전체 분할을 확인했다. IoU 0.95 이상 중복 마스크 쌍은 없었다.
서로 다른 인스턴스가 겹친 픽셀은 총 27,997개로, 기존 COCO의 겹침 정책이 남아 있다.

known positive 1,421,743픽셀, unknown 3,880,277픽셀로 **73.2%가 미확정**이다.
5개 비교 그림에 담긴 20장도 재검토했다. 문·창·수납장·작은 소품 등 누락 물체와
램프·반사·가구 부품의 정책 문제는 기존 검토 기록대로 남아 있다.
파일 검사를 통과했다는 것이 모든 경계나 인스턴스 정책을 인증한다는 뜻은 아니다.
새 라벨을 자동 채택하거나 기존 주석을 덮어쓰지 않았다.

검사 결과: `data/segmentation/round2/label_audit.json`.
비교 그림: `data/segmentation/annotation-review/reviewed/comparison_0.jpg`부터 `comparison_4.jpg`.
미확정 픽셀이 hard-label 손실·gradient에 영향을 주지 않는 검사도 통과했다.

## 재현과 남은 실행

저장소 루트에서 기존 CPU 환경을 사용한다. 원본 모델·사진·라벨은 유지한다.
비교·학습 스크립트는 기존 결과 덮어쓰기를 막으므로 재실행에는 새 출력 경로나 실험명을 사용한다.

```bash
.venv/bin/python scripts/segmentation/audit_partial_labels.py
.venv/bin/python scripts/segmentation/mobileone_probe.py
.venv/bin/python scripts/segmentation/compare_models.py --output data/segmentation/round2/recheck_models.json
.venv/bin/python scripts/segmentation/train_partial.py --name partial-mask-retention-reproduction
.venv/bin/python scripts/segmentation/prepare_npu_heads.py
```

새 학습을 test 결과로 조정하지 않는다. 모델 선택에는 새로 고정한 test가 필요하다.
SAM 자동 생성 비교는 `compare_sam_teacher.py`이고 완료된 결과를 보존한다.
NPU 준비 절차는 기본 실험명을 읽으므로 다른 실험의 NPU 준비에는 해당 경로를 명시적으로 맞춰야 한다.

보드와 컴파일 환경에서 이어갈 순서는 다음과 같다.

1. 현재 DXRT·펌웨어·DX-COM 버전을 확인하고 호환되는 묶음을 고정한다.
2. 기존 기준 모델의 heads ONNX와 배포 카메라 보정 자료로 `.dxnn`을 만든다.
3. `parse_model`로 NPU/CPU 작업 배치를 확인하고 같은 평가 사진에서 FP32/INT8 마스크를 비교한다.
4. 보드에서 전처리·추론·후처리·전체 지연 p50/p95, 메모리·전력과 SLAM 동시 실행을 측정한다.
5. MobileOne과 YOLO26n/s는 같은 검증 라벨과 학습 조건을 확보한 뒤 비교한다.

이 단계들이 남아 있으므로 다섯 항목 전체를 완료로 표시하지 않는다.
