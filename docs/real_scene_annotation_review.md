# 실제 실내 사진 20장: 라벨 1차 검토 (2026-11-18)

## 완료한 작업

COCO train2017 후보 64장을 네 장의 contact sheet로 직접 확인하고,
실내 가구·주방·욕실·침실·업무 공간을 중심으로 20장을 골랐다.
야외 카페, 해변, 운동장, 음식만 크게 찍은 장면 등은 제외했다.
`211586`은 작은 좌석/숙박용 실내처럼 보이나 장소가 불확실하므로
침실이라고 확정하지 않고 검토 메모에 남겼다.

선택·검토는 assistant가 수행한 1차 시각 검토다. 전문가가 완전한 정답을
인증했다거나 모든 경계 픽셀을 사람이 검수했다는 뜻은 아니다.
기존 평가용 dev/test 40장과 이미지 ID 중복은 없다.

| 항목 | 결과 |
|---|---|
| 선택한 원본 사진 | 20장, 실제 배경 유지 |
| 기존 non-crowd COCO 마스크 | 231개 |
| 원본 그대로 유지 | 230개 |
| 명확한 범위 침범을 보수적으로 수정 | 테이블 1개 |
| 추가 마스크 후보 생성 | 11개 |
| 시각 검토 후 추가 | 8개 |
| 제외 | 2개 |
| 보류 | 1개 |
| 결과의 positive 마스크 | 239개 |
| 새롭게 확정한 배경 픽셀 | 0개 |
| 이번 작업에서 모델 학습/교체 | 없음 |

## 기존 라벨 수정: 169262 테이블

원본 annotation `118080`(dining table)의 polygon이 테이블 위쪽의 꽃과 벽까지
포함하고 있었다. 원본 영상의 테이블 상단 윤곽에 맞춘 보수적인 ROI를 적용하고,
기존 꽃병·의자 마스크와 겹친 부분도 제거했다.

- 원본 segmentation은 `original_segmentation`에 보존했다.
- ROI 좌표와 제거한 픽셀 수를 기록했다.
- 제거한 영역은 배경으로 확정하지 않고 unknown으로 돌렸다.
- 식탁 매트와 꽃다발을 어떤 별도 인스턴스로 다룰지는 보류했다.
- 따라서 이 수정은 배경으로 샌 부분을 줄인 것이며 테이블의 완전한 픽셀 정답을
  보증하는 재라벨링은 아니다.

비교 그림: `data/segmentation/annotation-review/reviewed/panels/000000169262.jpg`.

## 누락 물체 마스크 보완

원본 사진에서 대상을 확인하고 박스를 지정한 뒤 SAM 2.1 tiny로 마스크 후보를
만들었다. 후보의 원본 crop·색칠·윤곽을 각각 확인하고 아래 결정을 적용했다.
SAM은 주석 보조용으로만 사용했다. 앱의 ObjectSAM 모델은 바꾸지 않았다.

| 사진 ID | 대상 | 결정 |
|---|---|---|
| 113058 | 서로 다른 액자 2개 | 추가 |
| 113097 | 큰 액자 1개 | 추가 |
| 178785 | 직접 보이는 수건 2개 | 추가. 거울 속 반사 물체는 추가 인스턴스로 세지 않음 |
| 270956 | 블렌더 1개·흰 주전자 2개 | 추가. 기존 사람 마스크와의 겹침은 제거 |
| 211586 | 옷걸이 | 제외. 뒤쪽 검은 판과 배경이 마스크에 섞임 |
| 251315 | 작은 침대 옆 램프 | 제외. 갓과 장식품이 섞이고 스탠드가 빠짐 |
| 297181 | 밝은 스탠드 | 보류. 발광 경계와 기존 정답의 겹침이 애매함 |

추가 마스크 8개는 assistant의 1차 시각 검토를 통과한 **모델 보조 주석**이다.
일반적인 수작업 전문가 GT와 동등하다고 주장하지 않는다. 모든 자동 detector
후보를 정답으로 채택하지 않았고, 나머지 액자·조명·가구 등은 unknown으로 남겼다.

SAM 사용법: https://docs.ultralytics.com/models/sam-2/
가중치 출처: https://github.com/ultralytics/assets/releases/download/v8.4.0/sam2.1_t.pt
가중치 hash와 박스 prompt, 원시 마스크, 채택·제외 이유는 결과 JSON에 있다.

## 학습 시 반드시 지킬 것

이 묶음은 **partial labels**다. 아직 전체 물체와 배경의 완전한 라벨링이 아니다.
사진마다 아래를 따로 저장했다.

- `known_positive`: 현재 supervision으로 남긴 물체 픽셀.
- `ignore`: 미라벨·애매한 부분·crowd 픽셀. 모델에 배경 정답으로 주면 안 된다.
- 기존 공식 마스크, 수정 내역, 새 주석의 출처와 검토 상태.

두 픽셀 집합은 겹치지 않고 전체 영상을 덮도록 검사한다. 기존 마스크끼리
중첩될 수 있으므로 해당 인스턴스 정책까지 자동으로 해결했다고 보지 않는다.

이 사진들과 현재 마스크를 stock YOLO 데이터셋으로 바로 넣으면 미라벨 물체를
배경으로 학습할 수 있다. 이를 방지하기 위해 결과에
`training_ready_for_stock_yolo: false`를 명시했고, 일반 학습용 YAML/labels 폴더는
내보내지 않았다. 이는 사용자 승인을 요구한다는 뜻이 아니라 **학습 코드가
unknown을 무시하거나 전체 라벨을 보완해야 한다는 기술적 조건**이다.

다음 작업은 실제 장면을 유지한 채 이 partial-label supervision을 학습 손실에
연결하고, 기존 모델 능력을 보존하는 학습 구성을 검증하는 것이다.
현재 단계를 완료했다고 분할 정확도가 향상됐다고 주장하지 않는다.

## 결과 파일

- 전체 원본과 처음 라벨 비교 5장: `data/segmentation/annotation-review/labels_0.jpg` ~ `labels_4.jpg`.
- 수정 전후와 unknown 표시 5장: `data/segmentation/annotation-review/reviewed/comparison_0.jpg` ~ `comparison_4.jpg`.
- 사진별 비교: `data/segmentation/annotation-review/reviewed/panels/<ID>.jpg`.
- 결과 positive 마스크와 ignore mask: `data/segmentation/annotation-review/reviewed/partial_labels.json`, `reviewed/masks/`.
- 합계: `data/segmentation/annotation-review/reviewed/summary.json`.
- 새 주석의 생성 전후 crop: `data/segmentation/annotation-review/sam_candidates/`.

## 재현

64장 원본과 `source64.json`은 앞서 받은 COCO train2017 annotation과 후보 manifest에서 추렸다.
원본 이미지와 원본 COCO 주석은 수정하지 않는다.

```bash
.venv-gpu/bin/python scripts/segmentation/prepare_real_review.py
.venv-gpu/bin/python scripts/segmentation/propose_missing_masks.py
.venv/bin/python scripts/segmentation/finalize_real_review.py
```

검토 판단은 마지막 스크립트의 `NOTES`/`ACCEPT`/`DEFER`에 명시돼 있다.
후보 자동 생성과 검토 결정을 분리했고, 실행만으로 새로운 후보를 자동 채택하지 않는다.
