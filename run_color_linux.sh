#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

MVS_ROOT="${MVS_ROOT:-/opt/MVS}"
MVS_LIBS=(
  "$MVS_ROOT/lib/64"
  "$MVS_ROOT/lib"
  "$MVS_ROOT/lib/aarch64"
  "$MVS_ROOT/lib/64/genicam/bin/Linux64_x64"
  "$MVS_ROOT/lib/aarch64/genicam/bin/Linux64_ARM"
)

LD_JOINED=""
for path in "${MVS_LIBS[@]}"; do
  if [ -d "$path" ]; then
    if [ -z "$LD_JOINED" ]; then
      LD_JOINED="$path"
    else
      LD_JOINED="$LD_JOINED:$path"
    fi
  fi
done

# MVS Python wrapper 会根据系统架构自行追加 /64、/32 或 /aarch64。
# 这里必须传 lib 根目录，不能传 lib/64，否则会形成 lib/64/64。
export MVCAM_COMMON_RUNENV="$MVS_ROOT/lib"
export LD_LIBRARY_PATH="$LD_JOINED:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1

if command -v conda >/dev/null 2>&1; then
  exec conda run --no-capture-output -n color_detector python -u RGB.py
fi
echo "[ERROR] conda was not found; activate color_detector and retry." >&2
exit 1
