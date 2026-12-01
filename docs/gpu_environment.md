# RTX 4060 개발 환경 (2026-11-17)

2026-12-01 추가 확인: 실행 환경의 GPU 장치 접근이 열린 뒤 `nvidia-smi`, CUDA 역전파,
GPU NMS와 ObjectSAM 추론을 다시 통과했다. GPU를 재설치하지 않았다.
이 환경에서 [D435 컴퓨터실 파인튜닝](d435_finetuning.md)을 실행했다.

## 확인 결과

- RTX 4060, `nvidia-smi` 기준 8188 MiB, 드라이버 580.178.04.
- 실행 커널 6.8.0-149-generic, NVIDIA 모듈의 vermagic도 일치.
- `.venv-gpu`: PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, Ultralytics 8.4.171.
- CUDA 사용 가능, 작은 합성곱의 forward/backward와 CUDA NMS 검사 통과.
- 공식 ObjectSAM v1.0 체크포인트로 실제 dev 사진 한 장의 640 GPU 추론 통과.
- 모델 가중치는 변경하지 않았다. 장시간 학습 안정성·분할 정확도를 검증한 것은 아니다.

기존 CPU 환경 `.venv`는 보존했다. GPU 환경은 다음과 같이 사용한다.

```bash
cd /home/aaron/ondevice-scene-memory
source .venv-gpu/bin/activate
python scripts/segmentation/check_gpu.py
```

검사 결과는 `data/segmentation/gpu-check.json`, 설치 패키지 목록은
`data/segmentation/requirements-gpu-installed.txt`다.
이 가상환경에 pip를 추가로 설치하지 않았으므로, 패키지 관리는 기존 pip에서 대상
인터프리터를 지정할 수 있다.

```bash
.venv/bin/python -m pip --python .venv-gpu/bin/python list
```

## 복구 경위와 보안 확인 범위

기존에는 현재 커널용 NVIDIA 모듈이 없어서 `nvidia-smi`가 실패했다.
사용자가 Ubuntu 공식 저장소의 nvidia-driver-580, nvidia-dkms-580을 설치한 뒤
모듈을 로드했고, 현재는 정상 인식된다. 화면이 꺼졌다 켜진 시점에도 시스템 uptime은
유지됐고 GNOME 세션 프로세스는 새로 시작됐다. 전체 OS 재부팅보다 화면 세션 재시작에
부합하는 정황이나, 그 원인에 대한 완전한 사고 분석을 수행한 것은 아니다.

Secure Boot는 작업 전부터 disabled였고 변경하지 않았다. 이번 작업에서 방화벽이나
원격 접속 설정을 변경하지 않았다. 이 확인은 이번 설치·실행 범위이며 전체 시스템
보안 감사나 무침해 보증이 아니다.
