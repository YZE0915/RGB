#!/usr/bin/env bash
set -e
CONTAINER_NAME=${CONTAINER_NAME:-zhoushi_clean}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-8893}
MQTT_HOST=${MQTT_HOST:-106.52.252.194}
MQTT_PORT=${MQTT_PORT:-1883}
MQTT_TOPIC=${MQTT_TOPIC:-detection/rtk}
STREAM_HOST=${STREAM_HOST:-192.168.137.149}
STREAM_PATH=${STREAM_PATH:-zhoushi}
HOST_DIR=/home/bit/zhoushi_clean/tools/click_calib
CONTAINER_DIR=/workspace/tools/click_calib

echo 123456 | sudo -S docker start "$CONTAINER_NAME" >/dev/null
echo 123456 | sudo -S docker exec "$CONTAINER_NAME" mkdir -p "$CONTAINER_DIR" >/dev/null
echo 123456 | sudo -S docker cp "$HOST_DIR/click_calib_server.py" "$CONTAINER_NAME:$CONTAINER_DIR/click_calib_server.py" >/dev/null
echo "Click calibration UI: http://${STREAM_HOST}:${PORT}/"
echo 123456 | sudo -S docker exec -i -w "$CONTAINER_DIR" "$CONTAINER_NAME" python3 click_calib_server.py --host "$HOST" --port "$PORT" --mqtt-host "$MQTT_HOST" --mqtt-port "$MQTT_PORT" --mqtt-topic "$MQTT_TOPIC" --stream-host "$STREAM_HOST" --stream-path "$STREAM_PATH"
