#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
# 启动本机 HTML 控制中心，并自动打开浏览器。
export PYTHONUNBUFFERED=1
unset GTK_MODULES
if command -v conda >/dev/null 2>&1; then
  exec conda run --no-capture-output -n color_detector python web_ui_server.py
fi
echo "[ERROR] conda was not found; activate color_detector and retry." >&2
exit 1
