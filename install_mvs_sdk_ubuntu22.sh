#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")" && pwd)"

SDK_DEB="${1:-$project_dir/Installers/MVS_Linux_x86_64/MVS-5.0.2_x86_64_20260728.deb}"

if [ "$(uname -m)" != "x86_64" ]; then
  echo "[ERROR] 当前机器架构是 $(uname -m)，这个安装脚本只适用于 Ubuntu x86_64。"
  exit 1
fi

if [ ! -f "$SDK_DEB" ]; then
  echo "[ERROR] 找不到 $SDK_DEB"
  exit 1
fi

echo "[INFO] 安装 Hikrobot MVS SDK: $SDK_DEB"
sudo dpkg -i "$SDK_DEB" || {
  echo "[INFO] dpkg 依赖未完全满足，尝试修复依赖..."
  sudo apt-get update
  sudo apt-get install -f -y
  sudo dpkg -i "$SDK_DEB"
}

echo
if [ -e /opt/MVS/lib/64/libMvCameraControl.so ]; then
  echo "[OK] MVS SDK 已安装: /opt/MVS/lib/64/libMvCameraControl.so"
else
  echo "[WARN] 未找到 /opt/MVS/lib/64/libMvCameraControl.so，请检查 MVS 是否安装成功。"
  exit 1
fi
