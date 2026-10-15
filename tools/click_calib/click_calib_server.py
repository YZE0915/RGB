#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, json, math, re, threading, time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

try:
    import numpy as np
    from scipy.optimize import least_squares
except Exception as exc:
    np = None
    least_squares = None
    NUMPY_SCIPY_ERROR = repr(exc)
else:
    NUMPY_SCIPY_ERROR = None

try:
    import paho.mqtt.client as mqtt
except Exception as exc:
    mqtt = None
    MQTT_ERROR = repr(exc)
else:
    MQTT_ERROR = None

A = 6378137.0
F = 1 / 298.257223563
E2 = F * (2 - F)
WIDE_IDS = [101,102,103,104,105,106]
TELE_IDS = [111,112,113,114,115,116]
CAM_GRID = [101,102,103,104,105,106,111,112,113,114,115,116]
GRID_COLS = 4
GRID_ROWS = 3
WIDE_FOV_H = 60.98
WIDE_FOV_V = 46.66
TELE_FOV_H_NORMAL = 16.09
TELE_FOV_V_NORMAL = 11.82


def deg2rad(x): return x * math.pi / 180.0
def rad2deg(x): return x * 180.0 / math.pi
def norm360(x):
    x = x % 360.0
    return x + 360.0 if x < 0 else x

def wrap180(x):
    return (x + 180.0) % 360.0 - 180.0

def f_from_fov(size, fov_deg):
    return size / (2.0 * math.tan(deg2rad(fov_deg) / 2.0))

def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v

def lla_to_ecef(lat, lon, h):
    lat = deg2rad(lat); lon = deg2rad(lon)
    n = A / math.sqrt(1 - E2 * math.sin(lat) ** 2)
    return np.array([
        (n + h) * math.cos(lat) * math.cos(lon),
        (n + h) * math.cos(lat) * math.sin(lon),
        (n * (1 - E2) + h) * math.sin(lat),
    ], dtype=float)

def lla_to_enu(ref, p):
    lat0, lon0, h0 = ref
    dx, dy, dz = lla_to_ecef(*p) - lla_to_ecef(*ref)
    lat = deg2rad(lat0); lon = deg2rad(lon0)
    east = -math.sin(lon) * dx + math.cos(lon) * dy
    north = -math.sin(lat) * math.cos(lon) * dx - math.sin(lat) * math.sin(lon) * dy + math.cos(lat) * dz
    up = math.cos(lat) * math.cos(lon) * dx + math.cos(lat) * math.sin(lon) * dy + math.sin(lat) * dz
    return np.array([east, north, up], dtype=float)

def az_el_from_ray(ray):
    ray = unit(ray)
    az = rad2deg(math.atan2(ray[0], ray[1]))
    if az < 0: az += 360.0
    el = rad2deg(math.asin(max(-1.0, min(1.0, float(ray[2])))))
    return az, el

def calc_intrinsics(img_w, img_h, tele_roll):
    wide = {
        'fx': f_from_fov(img_w, WIDE_FOV_H),
        'fy': f_from_fov(img_h, WIDE_FOV_V),
        'fov_h': WIDE_FOV_H,
        'fov_v': WIDE_FOV_V,
        'roll': 0.0,
    }
    if abs(float(tele_roll)) == 90:
        th, tv = TELE_FOV_V_NORMAL, TELE_FOV_H_NORMAL
    else:
        th, tv = TELE_FOV_H_NORMAL, TELE_FOV_V_NORMAL
    tele = {
        'fx': f_from_fov(img_w, th),
        'fy': f_from_fov(img_h, tv),
        'fov_h': th,
        'fov_v': tv,
        'roll': float(tele_roll),
    }
    return wide, tele

def cam_group(cam):
    c = int(str(cam).replace('CAM_', ''))
    if c in WIDE_IDS: return 'wide', WIDE_IDS.index(c)
    if c in TELE_IDS: return 'tele', TELE_IDS.index(c)
    return None, None

def ray_from_image(u, v, cam_id, params, img_w, img_h, tele_roll):
    group, idx = cam_group(cam_id)
    if group is None:
        return None
    wide, tele = calc_intrinsics(img_w, img_h, tele_roll)
    if group == 'wide':
        yaw = params['wide_yaw'] - 60.0 * idx
        elev = params['wide_el']
        intr = wide
    else:
        yaw = params['tele_yaw'] - 60.0 * idx
        elev = params['tele_el']
        intr = tele
    yaw = norm360(yaw)
    fx, fy = intr['fx'], intr['fy']
    cx, cy = img_w / 2.0, img_h / 2.0
    x = (float(u) - cx) / fx
    y = (float(v) - cy) / fy
    vec = unit(np.array([x, y, 1.0], dtype=float))
    az = deg2rad(yaw); el = deg2rad(elev)
    forward = np.array([math.cos(el)*math.sin(az), math.cos(el)*math.cos(az), math.sin(el)], dtype=float)
    right0 = np.array([math.cos(az), -math.sin(az), 0.0], dtype=float)
    up0 = unit(np.cross(right0, forward))
    roll = deg2rad(intr['roll'])
    right = math.cos(roll) * right0 + math.sin(roll) * up0
    up = -math.sin(roll) * right0 + math.cos(roll) * up0
    return unit(vec[2] * forward + vec[0] * right - vec[1] * up)

def make_calibration(params, img_w, img_h, tele_roll):
    wide, tele = calc_intrinsics(img_w, img_h, tele_roll)
    cams = {}
    for i, cid in enumerate(WIDE_IDS):
        cams[str(cid)] = {
            'fx': round(wide['fx'], 1), 'fy': round(wide['fy'], 1),
            'yaw': round(norm360(params['wide_yaw'] - 60.0 * i), 2),
            'elevation': round(params['wide_el'], 2), 'roll': 0.0,
            'fov_h': WIDE_FOV_H, 'fov_v': WIDE_FOV_V,
        }
    for i, cid in enumerate(TELE_IDS):
        cams[str(cid)] = {
            'fx': round(tele['fx'], 1), 'fy': round(tele['fy'], 1),
            'yaw': round(norm360(params['tele_yaw'] - 60.0 * i), 2),
            'elevation': round(params['tele_el'], 2), 'roll': float(tele_roll),
            'fov_h': round(tele['fov_h'], 2), 'fov_v': round(tele['fov_v'], 2),
        }
    return cams

def yaml_from_cams(cams):
    lines = ['calibration:', '  cameras:']
    for cid in [str(x) for x in WIDE_IDS + TELE_IDS]:
        c = cams[cid]
        lines.append(f'    "{cid}": {{fx: {c["fx"]:.1f}, fy: {c["fy"]:.1f}, yaw: {c["yaw"]:.2f}, elevation: {c["elevation"]:.2f}, roll: {c["roll"]:.2f}, fov_h: {c["fov_h"]:.2f}, fov_v: {c["fov_v"]:.2f}}}')
    return '\n'.join(lines)

def extract_rtk_points(payload):
    data = payload.get('data', payload) if isinstance(payload, dict) else payload
    points = []
    if isinstance(data, dict) and isinstance(data.get('drone_info'), list):
        points.extend(data['drone_info'])
    elif isinstance(data, list):
        points.extend(data)
    elif isinstance(data, dict):
        points.append(data)
    out = []
    for item in points:
        if not isinstance(item, dict): continue
        lat = item.get('latitude', item.get('lat'))
        lon = item.get('longitude', item.get('lon', item.get('lng')))
        alt = item.get('height', item.get('alt', item.get('h')))
        if lat is None or lon is None or alt is None: continue
        ts = item.get('timestamp', item.get('radarChangeTime', payload.get('timestamp', payload.get('sysTimestamp')) if isinstance(payload, dict) else None))
        out.append({'timestamp': ts, 'lat': float(lat), 'lon': float(lon), 'alt': float(alt)})
    return out

class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.base = {'lat': 22.370509250, 'lon': 113.523297780, 'alt': 14.063}
        self.params = {'wide_yaw': 37.0, 'tele_yaw': 98.6, 'wide_el': 0.0, 'tele_el': 31.0}
        self.img_w = 2048
        self.img_h = 1500
        self.cell_w = 640
        self.cell_h = 360
        self.tele_roll = 90.0
        self.latest_rtk = None
        self.samples = []
        self.last_fit = None
        self.mqtt_status = 'not started'
        self.host_ip = '192.168.137.149'
        self.stream_path = 'zhoushi'

STATE = State()

def current_true_ray():
    with STATE.lock:
        r = dict(STATE.latest_rtk) if STATE.latest_rtk else None
        base = dict(STATE.base)
    if not r: return None, None
    ray = unit(lla_to_enu((base['lat'], base['lon'], base['alt']), (r['lat'], r['lon'], r['alt'])))
    az, el = az_el_from_ray(ray)
    return ray, {'azimuth': az, 'elevation': el, **r}

def fit_samples():
    if np is None or least_squares is None:
        raise RuntimeError('numpy/scipy unavailable: ' + str(NUMPY_SCIPY_ERROR))
    with STATE.lock:
        samples = list(STATE.samples)
        init = dict(STATE.params)
        img_w, img_h, tele_roll = STATE.img_w, STATE.img_h, STATE.tele_roll
    if len(samples) < 3:
        raise ValueError('样本太少，至少点击 3 个点，建议 10 个以上')
    names = ['wide_yaw', 'tele_yaw', 'wide_el', 'tele_el']
    x0 = np.array([init[n] for n in names], dtype=float)
    def unpack(x):
        p = dict(init)
        for n, v in zip(names, x): p[n] = float(v)
        return p
    def residual(x):
        p = unpack(x)
        res = []
        for s in samples:
            pred = ray_from_image(s['u'], s['v'], s['camera_id'], p, img_w, img_h, tele_roll)
            true_ray = np.array(s['true_ray'], dtype=float)
            res.extend((pred - true_ray).tolist())
        return np.array(res, dtype=float)
    result = least_squares(residual, x0, loss='soft_l1', f_scale=0.03, max_nfev=1000)
    params = unpack(result.x)
    errs = []
    per = {}
    for s in samples:
        pred = ray_from_image(s['u'], s['v'], s['camera_id'], params, img_w, img_h, tele_roll)
        true_ray = np.array(s['true_ray'], dtype=float)
        ang = rad2deg(math.acos(float(np.clip(np.dot(pred, true_ray), -1, 1))))
        per.setdefault(s['camera_id'], []).append(ang)
        errs.append(ang)
    cams = make_calibration(params, img_w, img_h, tele_roll)
    fit = {
        'params': {k: round(v, 5) for k,v in params.items()},
        'sample_count': len(samples),
        'mean_error_deg': round(float(np.mean(errs)), 5),
        'max_error_deg': round(float(np.max(errs)), 5),
        'per_camera': {k: {'count': len(v), 'mean_deg': round(float(np.mean(v)), 5), 'max_deg': round(float(np.max(v)), 5)} for k,v in sorted(per.items())},
        'yaml': yaml_from_cams(cams),
        'success': bool(result.success),
        'message': result.message,
    }
    with STATE.lock:
        STATE.last_fit = fit
    return fit

def start_mqtt(host, port, topic):
    if mqtt is None:
        with STATE.lock: STATE.mqtt_status = 'paho-mqtt unavailable: ' + str(MQTT_ERROR)
        return
    def on_connect(client, userdata, flags, rc):
        with STATE.lock: STATE.mqtt_status = f'connected rc={rc}, topic={topic}'
        client.subscribe(topic)
    def on_message(client, userdata, msg):
        recv_ms = int(time.time() * 1000)
        try:
            payload = json.loads(msg.payload.decode('utf-8'))
            points = extract_rtk_points(payload)
            if not points: return
            p = points[-1]
            with STATE.lock:
                STATE.latest_rtk = {'recv_ms': recv_ms, **p}
        except Exception as exc:
            with STATE.lock: STATE.mqtt_status = 'bad packet: ' + str(exc)
    def worker():
        try:
            client = mqtt.Client(f'click-calib-{int(time.time())}')
            client.on_connect = on_connect
            client.on_message = on_message
            client.connect(host, port, 60)
            with STATE.lock: STATE.mqtt_status = f'connecting {host}:{port} {topic}'
            client.loop_forever()
        except Exception as exc:
            with STATE.lock: STATE.mqtt_status = 'mqtt failed: ' + repr(exc)
    threading.Thread(target=worker, daemon=True).start()

HTML = r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>点击式RTK实时标定</title><style>
body{margin:0;background:#0d1117;color:#eaf2ff;font-family:system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}.wrap{display:grid;grid-template-columns:minmax(640px,1fr) 430px;gap:14px;padding:14px}.panel{background:#161b22;border:1px solid #303849;border-radius:12px;padding:12px}.videoBox{position:relative;width:100%;aspect-ratio:2560/1080;background:#05070a;border-radius:12px;overflow:hidden}.videoBox iframe{position:absolute;inset:0;width:100%;height:100%;border:0}.overlay{position:absolute;inset:0;cursor:crosshair}.gridLine{position:absolute;background:rgba(255,255,0,.45);pointer-events:none}.h1{left:0;right:0;height:1px}.v1{top:0;bottom:0;width:1px}.mark{position:absolute;width:12px;height:12px;border:2px solid #ff3b30;border-radius:50%;transform:translate(-50%,-50%);pointer-events:none}h1{font-size:21px;margin:0 0 8px}h2{font-size:16px;margin:12px 0 8px;color:#bdd3f4}.hint{color:#aebbd0;font-size:13px;line-height:1.5}label{display:block;color:#aebbd0;font-size:12px;margin:7px 0 4px}input,select,textarea{width:100%;box-sizing:border-box;background:#0d1117;color:#edf5ff;border:1px solid #364154;border-radius:8px;padding:8px}button{background:#2d7dff;color:#fff;border:0;border-radius:8px;padding:8px 10px;margin:4px 4px 4px 0;font-weight:700;cursor:pointer}.secondary{background:#30394a}.danger{background:#b91c1c}.good{background:#16a34a}pre{background:#090d13;border:1px solid #263044;border-radius:8px;padding:8px;max-height:190px;overflow:auto;white-space:pre-wrap;font-size:12px}.row{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px}.stat{font-variant-numeric:tabular-nums;font-size:13px;line-height:1.55}.ok{color:#60d394}.warn{color:#ffd166}@media(max-width:1100px){.wrap{grid-template-columns:1fr}.videoBox{min-height:360px}}
</style></head><body><div class="wrap"><div class="panel"><h1>点击式 RTK 实时标定</h1><div class="hint">打开主程序 WebRTC 后，在画面里的无人机位置点击。页面会把点击点映射为相机像素坐标，计算视觉 az/el，并与最新 RTK 真值 az/el 对比。</div><div class="videoBox" id="videoBox"><iframe id="stream" src=""></iframe><div class="overlay" id="overlay"></div><div class="gridLine v1" style="left:25%"></div><div class="gridLine v1" style="left:50%"></div><div class="gridLine v1" style="left:75%"></div><div class="gridLine h1" style="top:33.333%"></div><div class="gridLine h1" style="top:66.666%"></div><div class="mark" id="mark" style="display:none"></div></div><p><button onclick="fitNow()">重新拟合</button><button class="good" onclick="applyFit()">应用拟合参数到当前页面</button><button class="secondary" onclick="copyYaml()">复制YAML</button><button class="danger" onclick="clearSamples()">清空点击点</button></p><pre id="lastClick">等待点击...</pre></div><div class="panel"><h2>参数</h2><div class="row"><div><label>设备lat</label><input id="base_lat"></div><div><label>设备lon</label><input id="base_lon"></div><div><label>设备alt</label><input id="base_alt"></div></div><div class="row"><div><label>CAM101 yaw</label><input id="wide_yaw"></div><div><label>CAM111 yaw</label><input id="tele_yaw"></div><div><label>长焦roll</label><select id="tele_roll"><option value="90">90</option><option value="-90">-90</option><option value="0">0</option></select></div></div><div class="row"><div><label>广角el</label><input id="wide_el"></div><div><label>长焦el</label><input id="tele_el"></div><div><label>WebRTC URL</label><input id="stream_url"></div></div><p><button onclick="saveConfig()">保存页面参数</button><button class="secondary" onclick="reloadStatus()">刷新状态</button></p><h2>实时状态</h2><div class="stat" id="status">loading...</div><h2>拟合结果</h2><pre id="fit">暂无</pre><h2>导出 YAML</h2><textarea id="yaml" style="height:190px"></textarea></div></div><script>
const $=id=>document.getElementById(id);let latest=null;
function val(id){return $(id).value}function num(id){return Number($(id).value)}
async function api(path,obj){const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(obj||{})});const d=await r.json();if(!r.ok)throw new Error(d.error||JSON.stringify(d));return d}
async function reloadStatus(){const r=await fetch('/api/status');latest=await r.json();$('base_lat').value=latest.base.lat;$('base_lon').value=latest.base.lon;$('base_alt').value=latest.base.alt;$('wide_yaw').value=latest.params.wide_yaw;$('tele_yaw').value=latest.params.tele_yaw;$('wide_el').value=latest.params.wide_el;$('tele_el').value=latest.params.tele_el;$('tele_roll').value=latest.tele_roll;$('stream_url').value=latest.stream_url;$('stream').src=latest.stream_url;$('yaml').value=latest.yaml||'';renderStatus(latest);if(latest.last_fit)$('fit').textContent=JSON.stringify(latest.last_fit,null,2)}
function renderStatus(s){let r=s.latest_rtk;let txt=`MQTT: ${s.mqtt_status}\n样本数: ${s.sample_count}\n当前参数: CAM101 yaw=${s.params.wide_yaw.toFixed(3)} CAM111 yaw=${s.params.tele_yaw.toFixed(3)} wide_el=${s.params.wide_el.toFixed(3)} tele_el=${s.params.tele_el.toFixed(3)}\n`;if(r){txt+=`RTK: az=${r.azimuth.toFixed(3)} el=${r.elevation.toFixed(3)} lat=${r.lat.toFixed(9)} lon=${r.lon.toFixed(9)} alt=${r.alt.toFixed(2)} recv_age=${r.age_ms}ms\n`}else txt+='RTK: 暂无\n';$('status').textContent=txt}
async function saveConfig(){await api('/api/config',{base:{lat:num('base_lat'),lon:num('base_lon'),alt:num('base_alt')},params:{wide_yaw:num('wide_yaw'),tele_yaw:num('tele_yaw'),wide_el:num('wide_el'),tele_el:num('tele_el')},tele_roll:num('tele_roll'),stream_url:val('stream_url')});await reloadStatus()}
$('overlay').addEventListener('click',async ev=>{try{await saveConfig();const rect=$('overlay').getBoundingClientRect();const x=(ev.clientX-rect.left)/rect.width*2560;const y=(ev.clientY-rect.top)/rect.height*1080;$('mark').style.display='block';$('mark').style.left=(ev.clientX-rect.left)+'px';$('mark').style.top=(ev.clientY-rect.top)+'px';const d=await api('/api/click',{canvas_x:x,canvas_y:y});$('lastClick').textContent=JSON.stringify(d,null,2);await reloadStatus();}catch(e){alert(e.message)}})
async function fitNow(){try{const d=await api('/api/fit',{});$('fit').textContent=JSON.stringify(d,null,2);$('yaml').value=d.yaml||'';await reloadStatus()}catch(e){alert(e.message)}}
async function applyFit(){try{const d=await api('/api/apply_fit',{});await reloadStatus();alert('已应用拟合参数到当前页面')}catch(e){alert(e.message)}}
async function clearSamples(){if(!confirm('确定清空点击样本？'))return;await api('/api/clear',{});await reloadStatus()}
async function copyYaml(){await navigator.clipboard.writeText($('yaml').value);alert('已复制YAML')}
reloadStatus();setInterval(async()=>{try{const r=await fetch('/api/status');latest=await r.json();renderStatus(latest);if(latest.yaml)$('yaml').value=latest.yaml}catch(e){}},1000)
</script></body></html>'''

class Handler(BaseHTTPRequestHandler):
    def send_json(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code); self.send_header('Content-Type','application/json; charset=utf-8'); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
    def send_text(self, code, text, ctype='text/html; charset=utf-8'):
        data = text.encode('utf-8')
        self.send_response(code); self.send_header('Content-Type',ctype); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        if urlparse(self.path).path in ('/','/index.html'):
            self.send_text(200, HTML)
        elif urlparse(self.path).path == '/api/status':
            self.send_json(200, self.status())
        else:
            self.send_text(404,'not found','text/plain')
    def read_json(self):
        n = int(self.headers.get('Content-Length','0'))
        return json.loads(self.rfile.read(n).decode('utf-8') or '{}')
    def do_POST(self):
        try:
            path = urlparse(self.path).path
            body = self.read_json()
            if path == '/api/config': self.handle_config(body)
            elif path == '/api/click': self.handle_click(body)
            elif path == '/api/fit': self.send_json(200, fit_samples())
            elif path == '/api/apply_fit': self.handle_apply_fit()
            elif path == '/api/clear': self.handle_clear()
            else: self.send_json(404, {'error':'not found'})
        except Exception as exc:
            self.send_json(400, {'error': str(exc)})
    def status(self):
        true_ray, rtk = current_true_ray()
        if rtk: rtk['age_ms'] = int(time.time()*1000) - int(rtk.get('recv_ms', int(time.time()*1000)))
        with STATE.lock:
            params = dict(STATE.params); base = dict(STATE.base); sample_count = len(STATE.samples); last_fit = STATE.last_fit; tele_roll = STATE.tele_roll; mqtt_status = STATE.mqtt_status; stream_url = f'http://{STATE.host_ip}:8889/{STATE.stream_path}'
            cams = make_calibration(params, STATE.img_w, STATE.img_h, tele_roll)
            yaml_text = yaml_from_cams(cams)
        return {'base':base,'params':params,'tele_roll':tele_roll,'latest_rtk':rtk,'sample_count':sample_count,'last_fit':last_fit,'mqtt_status':mqtt_status,'stream_url':stream_url,'yaml':yaml_text}
    def handle_config(self, body):
        with STATE.lock:
            if 'base' in body: STATE.base.update({k: float(v) for k,v in body['base'].items() if k in STATE.base})
            if 'params' in body: STATE.params.update({k: float(v) for k,v in body['params'].items() if k in STATE.params})
            if 'tele_roll' in body: STATE.tele_roll = float(body['tele_roll'])
            if 'stream_url' in body:
                m = re.search(r'http://([^:/]+)', str(body['stream_url']))
                if m: STATE.host_ip = m.group(1)
                STATE.stream_path = str(body['stream_url']).rstrip('/').split('/')[-1] or 'zhoushi'
        self.send_json(200, {'ok': True})
    def handle_click(self, body):
        x = float(body['canvas_x']); y = float(body['canvas_y'])
        with STATE.lock:
            cell_w, cell_h = STATE.cell_w, STATE.cell_h; img_w, img_h = STATE.img_w, STATE.img_h; params = dict(STATE.params); tele_roll = STATE.tele_roll
        col = int(max(0, min(GRID_COLS-1, x // cell_w)))
        row = int(max(0, min(GRID_ROWS-1, y // cell_h)))
        idx = row * GRID_COLS + col
        cam_id = 'CAM_' + str(CAM_GRID[idx])
        local_x = x - col * cell_w; local_y = y - row * cell_h
        u = local_x / cell_w * img_w
        v = local_y / cell_h * img_h
        pred_ray = ray_from_image(u, v, cam_id, params, img_w, img_h, tele_roll)
        pred_az, pred_el = az_el_from_ray(pred_ray)
        true_ray, rtk = current_true_ray()
        if true_ray is None:
            raise ValueError('还没有收到 RTK MQTT 真值')
        true_az, true_el = rtk['azimuth'], rtk['elevation']
        az_err = wrap180(true_az - pred_az)
        el_err = true_el - pred_el
        sample = {'time_ms': int(time.time()*1000), 'camera_id': cam_id, 'canvas_x': x, 'canvas_y': y, 'u': u, 'v': v, 'pred_az': pred_az, 'pred_el': pred_el, 'true_az': true_az, 'true_el': true_el, 'az_error': az_err, 'el_error': el_err, 'true_ray': true_ray.tolist(), 'rtk': rtk}
        with STATE.lock:
            STATE.samples.append(sample)
        self.send_json(200, {k: (round(v,4) if isinstance(v,float) else v) for k,v in sample.items() if k != 'true_ray'})
    def handle_apply_fit(self):
        with STATE.lock:
            if not STATE.last_fit: raise ValueError('还没有拟合结果')
            for k,v in STATE.last_fit['params'].items():
                if k in STATE.params: STATE.params[k] = float(v)
        self.send_json(200, {'ok': True})
    def handle_clear(self):
        with STATE.lock:
            STATE.samples.clear(); STATE.last_fit = None
        self.send_json(200, {'ok': True})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--port', type=int, default=8893)
    ap.add_argument('--mqtt-host', default='106.52.252.194')
    ap.add_argument('--mqtt-port', type=int, default=1883)
    ap.add_argument('--mqtt-topic', default='detection/rtk')
    ap.add_argument('--stream-host', default='192.168.137.149')
    ap.add_argument('--stream-path', default='zhoushi')
    args = ap.parse_args()
    STATE.host_ip = args.stream_host
    STATE.stream_path = args.stream_path
    start_mqtt(args.mqtt_host, args.mqtt_port, args.mqtt_topic)
    print(f'Click calibration UI: http://{args.stream_host}:{args.port}/', flush=True)
    print(f'WebRTC stream: http://{args.stream_host}:8889/{args.stream_path}', flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()

if __name__ == '__main__': main()
