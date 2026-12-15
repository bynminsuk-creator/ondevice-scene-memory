# RGB 작업 보관본 검증

검사일: 2026-12-15. Python 검사는 게시용 체크아웃의 `scripts/rgb/`에서 수행했다. Rust 검사는 고정한 upstream `8bc4011`에 게시용 native 패치와 같은 변경을 적용한 별도 로컬 작업본에서 수행했다. 이 저장소 기존 `main`의 다른 Rust 구현을 RGB 경로로 변경하거나 새로 검증한 결과가 아니다.

| 검사 | 결과 | 범위 |
|---|---|---|
| 시간순 깊이·국소 책상 정합·개별/여러 책상 도구 | 19개 통과 | `test_temporal_depth`, `test_local_desk_fill`, `test_local_desk_alignment`, `test_single_desk`, `test_multi_desk` |
| 영상 깊이·재투영·희소 깊이 보정·카메라 좌표 정합 | 11개 통과 | `test_video_pilot`, `test_refined_depth`, `test_mast3r_gauge` |
| 이전 메시 도구 수학·GLB 입출력 | 4개 통과 | `test_mesh_pilot`. 단순 메시를 최종 결과로 채택했다는 의미가 아님 |
| Rust ondevice 단위 검사 | 60개 통과·3개 ignored | 동적 ONNX Runtime 경로. 시간 측정 등 기존 ignored 3개는 실행하지 않음 |
| 실제 MMF1 입력 호환 | 1개 통과·100프레임 확인 | 생성된 RGB·깊이 값·시각 순서·회전을 실제 Rust stream reader로 확인 |
| Python·shell 구문 | Python 68개·shell 7개 통과 | AST 구문 검사와 `bash -n`; 전체 스크립트의 실데이터 실행 완료를 뜻하지 않음 |
| Native 패치 적용 | 통과 | 임시 git index에서 upstream `8bc4011224868aed43e314a99fe083e69c08ecf2`에 `git apply --cached --check` |
| 선택 기준 지도 보존 | 통과 | 주요 4개 파일 SHA256과 고정 체크포인트의 native 파일 전체 비교 |
| MASt3R 20초 결과 보존 | 통과 | 기록된 전체 native 파일 SHA256 비교 |
| 기본 뷰어 설정 보존 | 통과 | 원래 `memory_temporal`·포트 8096 유지 |

PyTorch 환경의 첫 검사에서는 OpenCV에 `ximgproc`가 없어 희소 깊이 보정 1개가 실패했다. 다른 10개는 통과했다. 실험에서 사용하던 OpenCV contrib 4.5.4 모듈을 같은 검사 프로세스에 명시해 11개를 다시 실행했고 모두 통과했다. OpenCV 일반 패키지만 설치한 환경에서는 해당 도구를 실행할 수 없으므로 contrib 모듈이 필요하다. 입력용 구형 Python 환경은 SciPy 1.8과 NumPy 1.26 조합에 대해 버전 경고를 출력했다. 이번 검사는 통과했지만 새 환경에서는 호환되는 버전을 함께 설치한다.

## 검사 명령

`scripts/rgb/`에서 환경별로 실행:

```bash
/path/to/rgb-python -m unittest test_temporal_depth test_local_desk_fill test_local_desk_alignment test_single_desk test_multi_desk
/path/to/torch-and-opencv-contrib-python -m unittest test_video_pilot test_refined_depth test_mast3r_gauge
/path/to/open3d-python -m unittest test_mesh_pilot
```

패치 적용한 실험용 Scene Memory에서 Rust 검사:

```bash
cargo test --profile dev-fast -j4 -p ondevice --features runtime-dynamic
RGB_BRIDGE_DIR=/path/to/WORK_ROOT/rgb_adapter_5fps \
RGB_BRIDGE_STREAM_FILE=iphone_rgb_temporal.mmf \
RGB_BRIDGE_DEPTH_DIR=depth_temporal_mm \
RGB_BRIDGE_FIRST_FRAME=frame_0120.jpg \
cargo test --profile dev-fast -j4 -p slam --test rgb_bridge -- --ignored --nocapture
```

## 아직 통과하지 않은 실제 장면 검증

`fit_local_surfaces.py`는 첫 책상의 동일 시점 연결이 씨앗 한 장에 그쳐 `Table 0: insufficient RGB views 1/0` 검증에서 중단했다. 학습 3시점·보류 검증 2시점 조건을 완화해 결과를 만들지 않았다. 보정 메시·보정 후 3D 비교는 없다. 전체 영상의 MASt3R 재연결, 실측 축척, 강의실 전체 표면 완성도, 최신 지도 Gazebo 적용·자율주행도 미검증이다.
