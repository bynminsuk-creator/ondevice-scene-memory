# 아이폰 RGB 전용 강의실 3D 매핑

2026-12-15 작업 보관본. 아이폰 영상의 **RGB만** 사용해 강의실을 복원하고 기존 Scene Memory의 지도·물체 기억·원래 3D 뷰어에 연결했다. 센서 깊이와 IMU는 사용하지 않는다. 최종 목표는 Gazebo에 넣을 강의실이지만 **최신 확장 지도의 표면 보정과 Gazebo 적용은 아직 완료되지 않았다.**

기존 온디바이스 프로젝트의 완료된 `main`을 보존하기 위해 연구 도구·결과 기록을 별도 브랜치에 추가했다. 이 보관본의 기존 Rust 앱을 바로 실행하면 RGB 실험 경로로 바뀌는 것은 아니다. 실험에서 사용한 별도 원본 버전과 변경 패치는 아래에 명시했다.

## 현재 결과

| 결과 | 확인한 내용 | 현재 판단 |
|---|---|---|
| 선택된 기준 지도 | 약 60–80초, 5fps·100장, DA-V2 깊이 예측과 시간순 정합, **375,910점** | 사용자가 선택한 기본 결과. 원본 파일·뷰어를 보존 |
| 독립 MASt3R-SLAM 20초 비교 | 100장 처리, 15 키프레임, **566,733점**, 48.62초·GPU 전체 사용량 최고 6,170MiB | 겹친 표면이 남아 기본 결과로 채택하지 않음 |
| 보수적 TSDF 비교 | 위 20초 지도에서 다중 시점 지지를 요구해 **162,765점** | 잡음과 함께 책상·의자 표면도 많이 사라짐. 미채택 |
| 관측 영역 확장 | 앞 구간의 RGB SfM 위치에 정합한 47개 깊이 영상에서 **204,304점 추가**, 합계 **771,037점** | 옆 책상·벽 관측을 추가한 비교용 지도. 기존 566,733점·색·카메라 경로 보존 |
| 두 책상 국소 표면 재구성 | 실제 상판 윤곽 두 개 선택, 후기 15개 깊이 영상 정합 | 다른 시점의 동일 책상 연결 검증에서 중단. 보정 메시 생성·뷰어 적용 전 |

점 수는 형상 정확도가 아니다. 좌표는 모델로 정한 추정 단위이며 실측 미터 정확도는 검증하지 않았다. SfM 위치도 정답 위치가 아니다. 관측하지 못한 면·얇은 의자 다리·가려진 책상은 여전히 비어 있다.

### 실제 관측을 추가한 비교

![동일 RGB 카메라에서 본 20초 지도와 관측 확장 지도 비교](results/observed-gap-expansion.jpg)

같은 카메라의 27.90초 장면에서 렌더링이 차지하는 비율은 32.81% → 45.30%, RGB 색 일치 비율은 8.81% → 12.95%였다. 화면 지지율이며 실제 표면 완성도나 거리 정확도가 아니다. 비교의 왼쪽은 MASt3R 20초 지도이며, 선택된 DA-V2 기준 지도와 구분한다.

전체 약 80초·430장 입력은 처리했지만 MASt3R 추적은 칠판 부근 약 56초에 끊겼고 재연결되지 않았다. 48개 키프레임의 초기 부분 지도를 통째로 합치지 않았다. 대신 독립 RGB SfM 특징점 깊이로 시점별 크기를 맞추고, 검증을 통과한 47개 초기 시점만 사용했다. 깊이와 RGB가 두 시점 이상에서 지지하는 관측을 추가했다. 새 점의 시차 중앙값은 3.88도이며 작은 시차의 점은 불확실성이 더 크다.

### 20초 방법 비교와 남은 겹침

![기존 DA-V2 기준과 MASt3R 20초 비교](results/mast3r-pilot-comparison.jpg)

고정 여섯 시점의 화면 지지율은 기준 27.36%, MASt3R 원시 점 32.85%, 보수적 TSDF 11.77%였다. MASt3R에서 보이는 점은 늘었지만 층진 표면이 남았고 TSDF는 너무 많은 표면을 지웠다. 두 비교를 기본 지도 개선으로 판정하지 않았다.

![EDL 음영·점 크기 변경을 비교한 동일 형상](results/display-diagnostic.jpg)

위 진단은 같은 771,037점·카메라에서 표시만 바꿨다. 음영을 끄거나 점을 키워도 줄무늬가 남아, 표시 설정만으로 해결되지 않았다. 프레임별 예측 깊이의 불일치, 위치 오차, 얇은 구조·가림을 함께 점검해야 한다.

### 진행 중인 두 책상 시험

![국소 시험용으로 선택한 실제 책상 상판 윤곽 두 개](results/local-table-seeds-wip.jpg)

단일 높이로 강의실을 펴거나 직사각형 책상을 새로 만드는 대신, 관측된 각 상판의 윤곽과 독립 평면을 검증하는 소규모 시험이다. 현재 첫 책상은 동일 물체로 연결된 시점이 씨앗 영상 한 장뿐이다. 최소 학습 3시점·별도 검증 2시점 조건을 만족하지 못해 프로그램이 중단했다. **완성 메시나 보정된 새 3D 결과는 없다.** 다음은 시점 연결을 점검한 뒤 보류한 RGB 경계 검증을 통과시키는 작업이다. 의자·다리·주변 바닥을 연결해 메우지 않아야 한다.

## 이전 실험의 보관 범위

- 2fps → 5fps 시간순 정합에서 화면 지지율 약 17% → 27%, 같은 특징점의 시점 간 깊이 흩어짐 약 35% 감소를 확인했다. 실제 거리 정확도 개선 수치는 아니다.
- 기존 RGB SfM 모델에서 전체 선택 영상 430장 중 421개 위치를 등록했다. 원래 100개 기준 위치는 유지했다.
- 초기 전체 장면 메시 시험은 시각화 250,000삼각형, 충돌용 50,386삼각형을 만들었고 Gazebo에서 로봇의 짧은 전진·회전을 확인했다. 이는 이전 실험이며 최신 확장 지도 배포나 Nav2 자율주행 성공을 뜻하지 않는다.
- 상자·단순 책상 형태로 치환한 메시, 새 전용 뷰어, 전역 표면 평탄화는 최종 선택에 포함하지 않았다. 관련 스크립트는 과거 시험 보관용이다.
- 후기 단일 책상 추가·위치 보정도 정합 검증이 부족해 채택하지 않았다.

자세한 누적 기록은 [RGB 어댑터 실험 이력](../RGB_ADAPTER.ko.md), 현재 수치는 [metrics.json](results/metrics.json), 이미지·지표 해시는 [SHA256SUMS](results/SHA256SUMS)에 있다.

## 코드와 원본 버전

| 단계 | 주요 도구 (`scripts/rgb/`) |
|---|---|
| RGB 선택·위치·입력 연결 | `prepare_pilot.py`, `densify_poses.py`, `extend_full_poses.py`, `predict_depth.py`, `export_stream.py`, `temporal_depth.py`, `run_5fps.sh` |
| 비교·검증 | `evaluate_depth_consistency.py`, `compare_native_views.py`, `native_cloud.py`, `test_*.py` |
| MASt3R 독립 파일럿 | `download_mast3r_dependencies.py`, `install_mast3r_components.sh`, `prepare_mast3r_pilot.py`, `run_mast3r_pilot.py`, `prepare_mast3r_fusion.py`, `publish_mast3r_pilot.py`, `fuse_mast3r_pilot.py` |
| 관측 영역 확장 | `export_rgb_reference_poses.py`, `calibrate_mast3r_fill.py`, `expand_mast3r_observed.py`, `present_mast3r_full.py` |
| 두 책상 시험·미완료 | `prepare_surface_rebuild.py`, `fit_local_surfaces.py` |
| 이전 메시·Gazebo 시험 | `build_dense_scene_mesh.py`, `prepare_dense_robot.py`, `check_dense_robot.py`, `gazebo_mesh_check.cc` |

실험용 Scene Memory는 [juyoung020/ondevice-scene-memory](https://github.com/juyoung020/ondevice-scene-memory)의 `8bc4011224868aed43e314a99fe083e69c08ecf2`를 사용했다. 앱 변경은 [native-runtime-8bc4011.patch](patches/native-runtime-8bc4011.patch)에 보관했다. ONNX Runtime API 23 동적 로딩, 명시적 점 지도 거리 제한, 기존 뷰어의 선택적 GLB 표시·수동 카메라, 실제 Rust 입력 호환 검사를 포함한다. 이 저장소 기존 `main`의 다른 Rust 버전에 직접 적용하지 않는다.

MASt3R-SLAM은 [upstream](https://github.com/rmurai0610/MASt3R-SLAM) `e6f4e3d474fad0e11f561482012be864ba8c3f17`이다. [파일럿 변경](patches/mast3r-e6f4e3d.patch)과 [lietorch 빌드 변경](patches/lietorch-cuda-build.patch)을 보관했다. RTX 4060의 sm89 빌드, 키프레임 메모리 상한, 타임스탬프 보존, 백엔드 종료 대기·오류 확인, 키프레임 내보내기를 위한 로컬 변경이다. 받아 사용한 모델·CUDA 파일의 출처와 해시는 [dependency-manifest.json](results/dependency-manifest.json)에 기록했다. 외부 코드와 모델은 각 원본 라이선스·배포 조건을 따른다.

## 재현 환경과 실행 순서

**현재는 기존 로컬 자료를 이어받는 연구 스크립트 묶음**이다. 원본 아이폰 MOV·추출 프레임·COLMAP 모델·예측 깊이·전체 점 지도·모델 가중치는 이 커밋에 포함하지 않는다. 새 컴퓨터에서 복제만으로 바로 같은 3D 지도를 여는 패키지는 아니다. `scripts/rgb/`의 일부 경로는 기존 작업 폴더와 모델 환경을 가정하므로 설정을 확인해야 한다.

로컬 폴더 배치는 다음과 같다. 스크립트의 `ROOT`는 스크립트가 들어 있는 저장소의 상위 작업 폴더다.

```text
WORK_ROOT/
  rgb-publication/             # 이 보관본
  ondevice-rgb/                # 위에 고정한 실험용 Scene Memory + native patch
  external/MASt3R-SLAM/        # 고정한 upstream + MASt3R/lietorch patch
  .venv/                      # RGB/COLMAP 입력 도구
  .venv-mast3r/               # CUDA/PyTorch/MASt3R 실행 환경
  rgb_adapter_5fps/           # 원본 100프레임, 깊이, MMF1, memory_temporal
  pose_full5fps/              # 선택 영상·기존 RGB SfM 모델
  mast3r_pilot/               # 독립 20초 결과
  mast3r_full/                # 확장 결과: memory_expanded
```

실험용 Scene Memory 체크아웃에는 다음과 같이 고정 패치를 적용하고 이 보관본의 `scripts/rgb/`를 복사한다. 기존 프로젝트 체크아웃에 덮어쓰지 않는다.

```bash
git clone https://github.com/juyoung020/ondevice-scene-memory.git ondevice-rgb
git -C ondevice-rgb checkout 8bc4011224868aed43e314a99fe083e69c08ecf2
git -C ondevice-rgb apply ../rgb-publication/docs/rgb/patches/native-runtime-8bc4011.patch
cp -R rgb-publication/scripts/rgb ondevice-rgb/scripts/
```

측정 환경: Ubuntu·Python 3.10, RTX 4060 8GB, PyTorch 2.5.1+CUDA 12.1, pycolmap-cuda12 4.2.1, NumPy 1.26.4, Open3D 0.19.0, ONNX Runtime 1.23.2. RGB 입력 도구, CUDA 추론, Open3D 렌더링은 별도 Python 환경을 사용했다. 새 환경 구성 시 NumPy·SciPy·OpenCV 버전을 함께 맞춘다. 현재 구형 입력 환경의 SciPy 버전 경고는 검증 기록에 남긴다.

기존 RGB SfM·모델·선행 2fps 어댑터 자료가 준비된 상태에서 `bash scripts/rgb/run_5fps.sh`가 100프레임 경로를 수행한다. 이 명령은 기존 출력 폴더를 다시 쓰므로 선택된 결과를 먼저 별도 보존해야 한다. 해당 로컬 원본은 `checkpoints/5fps_20s_temporal/`에 고정했다.

관측 확장은 다음 순서로 실행했다. 첫 단계들도 기존 RGB 선택·보정 자료가 필요하다. 깊이 정합에는 pycolmap 환경, TSDF 융합에는 Open3D 환경이 필요하다.

```bash
.venv-mast3r/bin/python rgb-publication/scripts/rgb/prepare_mast3r_pilot.py --full --output mast3r_full
.venv-mast3r/bin/python rgb-publication/scripts/rgb/run_mast3r_pilot.py --output mast3r_full
.venv/bin/python rgb-publication/scripts/rgb/export_rgb_reference_poses.py
.venv-mast3r/bin/python rgb-publication/scripts/rgb/publish_mast3r_pilot.py --output mast3r_full
.venv-mast3r/bin/python rgb-publication/scripts/rgb/prepare_mast3r_fusion.py --output mast3r_full
.venv/bin/python rgb-publication/scripts/rgb/calibrate_mast3r_fill.py --output mast3r_full
/path/to/open3d-python rgb-publication/scripts/rgb/expand_mast3r_observed.py
```

`publish_mast3r_pilot.py --output mast3r_full`는 후속 변환에 필요한 부분 지도 좌표 정합 기록을 만든다. 이 단계의 `memory/`는 추적이 끊긴 초기 부분 지도이며 최종 비교에 사용한 폴더는 `expand_mast3r_observed.py`가 만드는 **`memory_expanded/`**다. 보고서와 서버 준비는 `present_mast3r_full.py`가 담당한다. 실행 전 해당 포트의 사용 여부를 확인한다.

기존 로컬 서버가 실행 중일 때 기본 지도는 `http://127.0.0.1:8096/`, 확장 비교는 `http://127.0.0.1:8122/?cam=18,0,16,3.8,-0.3,0.5`, 비교 보고서는 `http://127.0.0.1:8121/report.html`이다. **이 주소는 작업 PC에서만 열리며 GitHub가 3D 뷰어를 호스팅하지 않는다.** GitHub에서는 위 비교 이미지를 확인한다. 선택 지도 메타데이터를 바꾸는 `start_viewer.py`는 비교 서버 시작에 사용하지 않았다.

## 검증 기록

이번 게시 직전 검사 결과와 범위는 [validation.md](validation.md)에 기록한다. 원본 기준 파일과 기존 MASt3R 20초 지도 보존 검사는 모두 통과했다. 단위 검사·입력 호환 성공과 아직 실패 중인 책상 표면 검증은 별개다.
