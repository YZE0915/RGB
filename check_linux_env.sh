#!/usr/bin/env bash
set -u

cd "$(dirname "$0")"

echo "[INFO] Python:"
python3 --version
python3 - <<'PY'
import struct, sys
print("Python executable:", sys.executable)
print("Python bits:", struct.calcsize("P") * 8)
PY

echo
echo "[INFO] Project files:"
for file in color_linux_ubuntu22.py 0824_color_three_config.yaml weights/best_14000_0730.pt MvImport/MvCameraControl_class.py; do
  if [ -e "$file" ]; then
    echo "[OK] $file"
  else
    echo "[MISSING] $file"
  fi
done

echo
echo "[INFO] MVS SDK:"
for file in /opt/MVS/lib/64/libMvCameraControl.so /opt/MVS/lib/libMvCameraControl.so /usr/local/MVS/lib/64/libMvCameraControl.so; do
  if [ -e "$file" ]; then
    echo "[OK] $file"
  fi
done

echo
echo "[INFO] Python packages:"
python3 - <<'PY'
mods = ["cv2", "numpy", "yaml", "paho.mqtt.client", "zmq", "torch", "ultralytics", "PIL"]
for name in mods:
    try:
        __import__(name)
        print("[OK]", name)
    except Exception as exc:
        print("[MISSING]", name, exc)
try:
    import torch
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
except Exception as exc:
    print("Torch check failed:", exc)
PY

echo
echo "[INFO] ffmpeg:"
if command -v ffmpeg >/dev/null 2>&1; then
  ffmpeg -version | head -n 1
else
  echo "[MISSING] ffmpeg"
fi
