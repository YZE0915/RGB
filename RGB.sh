#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
# GTK 3/4 already provides ATK accessibility natively. Inherited legacy
# GTK_MODULES=atk-bridge only produces a harmless startup warning.
unset GTK_MODULES

# Unified entry: always use the project's fixed Conda environment, regardless
# of which environment the terminal currently has activated.
if command -v conda >/dev/null 2>&1; then
  exec conda run --no-capture-output -n color_detector python web_ui_server.py
fi

echo "[ERROR] conda was not found; activate color_detector and retry." >&2
exit 1
