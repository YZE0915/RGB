#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ "${CONDA_DEFAULT_ENV:-}" != "color_detector" ]; then
  echo "[ERROR] 请先执行: conda activate color_detector"
  exit 1
fi

python -m pip install --upgrade pip
# PyTorch wheel 来自官方 CUDA 12.1 索引；其普通依赖仍从 PyPI 获取。
# 固定互相兼容的版本，避免 pip 回溯并重复下载大型 wheel。
python -m pip install \
  "torch==2.5.1+cu121" \
  "torchvision==0.20.1+cu121" \
  --extra-index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements_linux.txt
python - <<'PY'
import cv2, numpy, torch, yaml, ultralytics, zmq
import paho.mqtt.client
from PIL import Image
print("[OK] Python dependencies imported")
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("pyzmq:", zmq.__version__)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
