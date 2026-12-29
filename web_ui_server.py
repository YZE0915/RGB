#!/usr/bin/env python3
"""Local browser control center for the color detector (stdlib only)."""
import json
import math
import os
import signal
import subprocess
import threading
import time
import webbrowser
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import yaml

APP_DIR = Path(__file__).resolve().parent
WEB_DIR = APP_DIR / 'web'
CONFIG_PATH = APP_DIR / '0824_color_three_config.yaml'
RUN_SCRIPT = APP_DIR / 'run_color_linux.sh'
HOST, PORT = '127.0.0.1', 8765
process = None
log_lines = []
lock = threading.Lock()

LENS_PRESETS = {
    '12mm': {'model': 'MVL-KF1228M-12MPE', 'hfov_deg': 60.98, 'vfov_deg': 46.66,
             'dfov_deg': 72.26},
    '16mm': {'model': '16mm', 'hfov_deg': 46.3, 'vfov_deg': 35.6,
             'dfov_deg': 56.266242},
    '50mm': {'model': 'MVL-KF5024M-25MP', 'hfov_deg': 16.09, 'vfov_deg': 11.82,
             'dfov_deg': 19.87},
}


from tiled_inference import native_config


def normalize_lens_presets(data):
    """Make the selected lens type authoritative for FOV and focal pixels."""
    roles = data.get('camera_identity', {}).get('roles', [])
    capture = data.get('camera_settings', {})
    detection = data.get('detection', {})
    source_w = float(capture.get('width', 2048))
    source_h = float(capture.get('height', 1500))
    canvas_w = float(detection.get('width', 2048))
    canvas_h = float(detection.get('height', 1500))
    if str(detection.get('resize_mode', 'letterbox')).lower() == 'stretch':
        active_w, active_h = canvas_w, canvas_h
    else:
        scale = min(canvas_w / source_w, canvas_h / source_h)
        active_w, active_h = round(source_w * scale), round(source_h * scale)
    for role in roles:
        lens = role.setdefault('lens', {})
        lens_type = str(lens.get('type', '')).strip()
        preset = LENS_PRESETS.get(lens_type)
        if not preset:
            continue
        lens.update(preset)
        intrinsics = role.setdefault('intrinsics', {})
        intrinsics['fx'] = round(active_w / (2 * math.tan(math.radians(preset['hfov_deg']) / 2)), 6)
        intrinsics['fy'] = round(active_h / (2 * math.tan(math.radians(preset['vfov_deg']) / 2)), 6)
    return data


def load_config():
    with CONFIG_PATH.open(encoding='utf-8') as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError('配置文件根节点必须是对象')
    return normalize_lens_presets(native_config(data))


def validate_config(data, allow_missing_rtk_locations=False, skip_rtk_validation=False):
    normalize_lens_presets(native_config(data))
    required = ('model', 'detection', 'camera_settings', 'camera_identity', 'communication')
    missing = [key for key in required if not isinstance(data.get(key), dict)]
    if missing:
        raise ValueError('缺少配置区块：' + ', '.join(missing))
    identity = data['camera_identity']
    count = int(identity.get('camera_count', 0))
    roles = identity.get('roles', [])
    if count not in (1, 2, 3, 4) or len(roles) < 4:
        raise ValueError('相机数量必须为 1～4，且配置必须保留四个相机槽位')
    active = roles[:count]
    ids = [str(x.get('camera_id', '')).strip() for x in active]
    ips = [str(x.get('ip', '')).strip() for x in active]
    if any(not x for x in ids) or len(set(ids)) != count:
        raise ValueError('启用相机的编号不能为空或重复')
    if any(not x for x in ips) or len(set(ips)) != count:
        raise ValueError('启用相机的 IP 不能为空或重复')
    mode = str(data['communication'].get('mode', '')).lower()
    if mode not in ('mqtt', 'zmq'):
        raise ValueError('通信方式必须为 MQTT 或 ZMQ')
    mqtt_config = data.get('mqtt', {})
    mqtt_config.setdefault('log_enabled', True)
    mqtt_config.setdefault('log_dir', 'mqtt_logs')
    mqtt_config.setdefault('log_filename_prefix', 'mqtt_reports')
    if bool(mqtt_config.get('log_enabled', True)):
        if not str(mqtt_config.get('log_dir', '')).strip():
            raise ValueError('启用 MQTT TXT 日志时，保存目录不能为空')
    image_save = data.setdefault('image_save', {})
    image_save.setdefault('base_dir', 'image_captures')
    image_save.setdefault('fps', 1)
    image_save.pop('jpeg_quality', None)
    if not str(image_save.get('base_dir', '')).strip():
        raise ValueError('图片总文件夹不能为空')
    if float(image_save.get('fps', 1)) <= 0:
        raise ValueError('图片保存帧率必须大于 0')
    fp_config = data.get('false_positive_suppression', {})
    if isinstance(fp_config, dict):
        nonnegative = (
            ('match_radius_px', '固定位置半径'),
            ('min_duration_sec', '固定持续时间'),
            ('hold_time_sec', '抑制保持时间'),
            ('forget_time_sec', '位置遗忘时间'),
        )
        for key, label in nonnegative:
            if float(fp_config.get(key, 0.0)) < 0.0:
                raise ValueError(f'{label}不能小于 0')
        if int(fp_config.get('min_hits', 1)) < 1:
            raise ValueError('固定背景最少命中次数不能小于 1')
        confidence = float(fp_config.get('suppress_confidence_below', 0.9))
        if not 0.0 <= confidence <= 1.0:
            raise ValueError('固定背景抑制置信度上限必须在 0～1 之间')
    model_path = Path(os.path.expanduser(str(data['model'].get('path', ''))))
    if not model_path.is_absolute():
        model_path = APP_DIR / model_path
    if model_path.suffix.lower() != '.pt' or not model_path.is_file():
        raise ValueError('模型文件不存在或不是 .pt 文件')
    calibration = data.get('calibration', {})
    rtk_mqtt = calibration.get('rtk_mqtt', {}) if isinstance(calibration, dict) else {}
    if bool(rtk_mqtt.get('enabled', False)) and not skip_rtk_validation:
        location = data.get('device_location', {})
        lat = float(location.get('latitude_deg', 0.0))
        lon = float(location.get('longitude_deg', 0.0))
        invalid = not (-90 <= lat <= 90 and -180 <= lon <= 180)
        missing = lat == 0 and lon == 0
        if invalid or (missing and not allow_missing_rtk_locations):
            raise ValueError('启用 RTK 标定前，必须填写整体设备经纬度')
        if not str(rtk_mqtt.get('host', '')).strip() or not str(rtk_mqtt.get('topic', '')).strip():
            raise ValueError('RTK MQTT 地址和主题不能为空')
    for index, role in enumerate(active, 1):
        lens = role.get('lens', {})
        if lens.get('type') not in ('12mm', '16mm', '50mm'):
            raise ValueError(f'相机 {index} 必须选择有效镜头')
    return data


def save_config(data):
    # Saving general camera/runtime settings must not require RTK calibration
    # to be ready. The explicit "validate" action still performs the full check.
    validate_config(data, skip_rtk_validation=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    backup = CONFIG_PATH.with_name(CONFIG_PATH.name + f'.{stamp}.bak')
    backup.write_bytes(CONFIG_PATH.read_bytes())
    temp = CONFIG_PATH.with_suffix('.yaml.tmp')
    with temp.open('w', encoding='utf-8', newline='\n') as stream:
        yaml.safe_dump(data, stream, allow_unicode=True, sort_keys=False)
    os.replace(temp, CONFIG_PATH)
    return backup.name


def capture_output(proc):
    for line in iter(proc.stdout.readline, ''):
        with lock:
            log_lines.append(line.rstrip())
            del log_lines[:-800]
    proc.stdout.close()


def start_detector(start_mode=None):
    global process
    if process and process.poll() is None:
        return process.pid
    env = os.environ.copy()
    if start_mode:
        env['LIGHT_START_MODE'] = str(start_mode)
    else:
        env.pop('LIGHT_START_MODE', None)
    process = subprocess.Popen(
        [str(RUN_SCRIPT)], cwd=APP_DIR, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True,
        env=env)
    threading.Thread(target=capture_output, args=(process,), daemon=True).start()
    return process.pid


def stop_detector():
    global process
    if not process or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def log_message(self, fmt, *args):
        pass

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate')
        super().end_headers()

    def reply(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def reply_bytes(self, body, content_type, status=200):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @staticmethod
    def runtime_request(path, method='GET', timeout=1.5):
        request = Request(f'http://127.0.0.1:8766{path}', method=method)
        with urlopen(request, timeout=timeout) as response:
            return response.read(), response.headers.get_content_type()

    def body(self):
        length = int(self.headers.get('Content-Length', 0))
        return json.loads(self.rfile.read(length).decode('utf-8'))

    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path == '/api/config':
                return self.reply(load_config())
            if path == '/api/status':
                running = bool(process and process.poll() is None)
                return self.reply({'running': running, 'pid': process.pid if running else None,
                                   'monitor_url': 'http://127.0.0.1:8766'})
            if path == '/api/logs':
                with lock:
                    lines = list(log_lines)
                return self.reply({'lines': lines})
            if path == '/api/runtime-status':
                try:
                    body, _content_type = self.runtime_request('/api/status')
                    return self.reply_bytes(body, 'application/json; charset=utf-8')
                except Exception:
                    config = load_config()
                    mode = str(config.get('communication', {}).get('mode', 'mqtt')).lower()
                    return self.reply({'running': False, 'detection_enabled': False, 'cameras': [],
                                       'communication': {'mode': mode, 'state': 'offline',
                                                         'reporting': False, 'endpoint': '',
                                                         'failures': 0, 'total_reported': 0,
                                                         'messages': []}})
            if path == '/api/runtime-frame':
                query = urlparse(self.path).query
                try:
                    body, content_type = self.runtime_request('/api/frame?' + query)
                    return self.reply_bytes(body, content_type)
                except Exception:
                    return self.reply_bytes(b'', 'image/jpeg', 404)
        except Exception as exc:
            return self.reply({'error': str(exc)}, 500)
        return super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if path == '/api/config':
                backup = save_config(self.body())
                return self.reply({'ok': True, 'backup': backup})
            if path == '/api/validate':
                validate_config(self.body())
                return self.reply({'ok': True})
            if path == '/api/start':
                # Camera preview and detection are independent from RTK calibration.
                validate_config(load_config(), skip_rtk_validation=True)
                return self.reply({'ok': True, 'pid': start_detector()})
            if path == '/api/calibration-start':
                try:
                    body, _content_type = self.runtime_request('/api/status')
                    runtime = json.loads(body.decode('utf-8'))
                    if runtime.get('running'):
                        return self.reply({'ok': True, 'already_running': True})
                except Exception:
                    pass
                # The calibration window is also where camera coordinates are
                # entered, so it must be able to open before those values exist.
                validate_config(load_config(), allow_missing_rtk_locations=True)
                return self.reply({'ok': True, 'pid': start_detector('preview'),
                                   'start_mode': 'preview'})
            if path == '/api/stop':
                stop_detector()
                return self.reply({'ok': True})
            if path == '/api/runtime-detection':
                action = urlparse(self.path).query
                self.runtime_request('/api/detection?' + action, method='POST')
                return self.reply({'ok': True})
            if path == '/api/runtime-image-save':
                query = urlparse(self.path).query
                body, content_type = self.runtime_request(
                    '/api/image-save?' + query, method='POST')
                return self.reply_bytes(body, content_type)
            if path == '/api/runtime-image-save-rate':
                query = urlparse(self.path).query
                body, content_type = self.runtime_request(
                    '/api/image-save-rate?' + query, method='POST')
                return self.reply_bytes(body, content_type)
            if path == '/api/runtime-exposure':
                query = urlparse(self.path).query
                body, content_type = self.runtime_request(
                    '/api/exposure?' + query, method='POST')
                return self.reply_bytes(body, content_type)
        except Exception as exc:
            return self.reply({'error': str(exc)}, 400)
        return self.reply({'error': '未知操作'}, 404)


def main():
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    url = f'http://{HOST}:{PORT}'
    print(f'[WEB] 控制中心：{url}', flush=True)
    threading.Timer(0.7, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_detector()
        server.server_close()


if __name__ == '__main__':
    main()
