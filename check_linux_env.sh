#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for script in RGB.sh run_color_linux.sh; do bash -n "$script"; done
command -v conda >/dev/null || { echo 'Missing conda'; exit 1; }
command -v ffmpeg >/dev/null || { echo 'Missing ffmpeg'; exit 1; }
export MVS_ROOT="${MVS_ROOT:-/opt/MVS}"
export MVCAM_COMMON_RUNENV="$MVS_ROOT/lib"
export LD_LIBRARY_PATH="$MVS_ROOT/lib/64:$MVS_ROOT/lib:$MVS_ROOT/lib/64/genicam/bin/Linux64_x64:${LD_LIBRARY_PATH:-}"
conda run --no-capture-output -n color_detector python -c '
import platform, sys, os
print(platform.platform(), sys.version)
import tkinter, cv2, torch, torchvision, paho.mqtt.client, zmq, PIL
from ultralytics import YOLO
from web_ui_server import load_config, validate_config
data = validate_config(load_config(), allow_missing_rtk_locations=True)
model = data["model"]
print("Configured model:", model["path"])
print("CUDA available:", torch.cuda.is_available())
if str(model.get("device","cuda:0")).startswith("cuda"):
    torch.empty(1, device=model.get("device","cuda:0"))
from color_linux_ubuntu22 import Color3YoloSaveApp
YOLO(model["path"])
print("[OK] Dependencies, camera SDK, configuration and model load. Camera capture not tested.")
'
