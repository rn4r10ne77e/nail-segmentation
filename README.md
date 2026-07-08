# Nail Segmentation

DeepLab v3+ 기반 손톱 Binary Segmentation 모델 개발을 위한 Python 프로젝트입니다.
최종 목표는 TensorFlow SavedModel을 TensorFlow Lite로 변환해 Android에서 실행하는 것입니다.

현재 단계에서는 프로젝트 구조, 의존성, 기본 코드 템플릿만 준비되어 있습니다.
DeepLab v3+ 실제 구현, 데이터 전처리, 학습 루프 연결은 다음 단계에서 진행합니다.

## 개발 환경

- Python 3.11 권장
- TensorFlow 2.x
- TensorFlow Lite 변환 지원
- OpenCV
- NumPy
- Matplotlib

macOS Apple Silicon(M1/M2/M3)에서는 기본적으로 `tensorflow`를 설치하고, GPU 가속이 필요하면 `tensorflow-metal`을 선택 설치합니다.

```bash
cd nail-segmentation
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Apple Silicon GPU 가속이 필요한 경우:

```bash
xcode-select --install
pip install tensorflow-metal
```

## 프로젝트 구조

```text
nail-segmentation/
├── dataset/
│   ├── train/
│   │   ├── images/
│   │   └── masks/
│   ├── val/
│   │   ├── images/
│   │   └── masks/
│   └── test/
│       ├── images/
│       └── masks/
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── losses.py
│   ├── metrics.py
│   ├── train.py
│   ├── predict.py
│   ├── export_tflite.py
│   └── utils.py
├── outputs/
│   ├── checkpoints/
│   ├── saved_model/
│   ├── predictions/
│   └── tflite/
├── requirements.txt
├── README.md
└── .gitignore
```

## 데이터셋 규칙

입력 이미지는 RGB 이미지이며, 출력 마스크는 Binary Segmentation Mask입니다.

- 배경: `0`
- 손톱: `1`
- 이미지와 마스크는 같은 stem을 사용합니다.

예:

```text
dataset/train/images/001.jpg
dataset/train/masks/001.png
```

## 모델 계획

- 기본 모델: DeepLab v3+
- 기본 backbone: MobileNetV2
- `src/model.py`의 `ModelConfig`와 `build_model()`을 기준으로 backbone 교체가 가능하도록 확장합니다.

## 학습 계획

`src/train.py`는 다음 기능을 연결할 수 있도록 템플릿을 구성했습니다.

- Train / Validation 분리
- Checkpoint 저장
- Best Model 저장
- Early Stopping
- TensorBoard
- Learning Rate Scheduler
- Resume Training

현재는 callback 구성과 데이터 pair 검증까지만 준비되어 있으며, 실제 `fit()` 연결은 다음 단계에서 구현합니다.

```bash
python src/train.py --help
```

## 추론 계획

`src/predict.py`는 이미지 한 장에 대해 다음 파일을 저장하도록 확장될 예정입니다.

- 원본 이미지
- Segmentation Mask
- Overlay 이미지

```bash
python src/predict.py \
  --image dataset/test/images/001.jpg \
  --model outputs/saved_model \
  --output-dir outputs/predictions
```

## TensorFlow Lite 변환

`src/export_tflite.py`는 SavedModel을 `.tflite`로 변환하는 기본 구조를 포함합니다.
INT8 Quantization은 representative dataset 구성이 필요하므로 다음 단계에서 쉽게 추가할 수 있도록 분기만 준비해 두었습니다.

```bash
python src/export_tflite.py \
  --saved-model-dir outputs/saved_model \
  --output-file outputs/tflite/nail_segmentation.tflite
```

## 참고

- [TensorFlow pip install guide](https://www.tensorflow.org/install/pip)
- [Apple tensorflow-metal plugin](https://developer.apple.com/metal/tensorflow-plugin/)
