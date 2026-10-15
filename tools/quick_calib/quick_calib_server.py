#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, csv, io, json, math, re
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
try:
    import numpy as np
    from scipy.optimize import least_squares
except Exception as exc:
    np = None; least_squares = None; SCIPY_IMPORT_ERROR = repr(exc)
else:
    SCIPY_IMPORT_ERROR = None
A=6378137.0; F=1/298.257223563; E2=F*(2-F)
WIDE_IDS=[101,102,103,104,105,106]; TELE_IDS=[111,112,113,114,115,116]
WIDE_FOV_H=60.98; WIDE_FOV_V=46.66; TELE_FOV_H_NORMAL=16.09; TELE_FOV_V_NORMAL=11.82

def deg2rad(x): return x*math.pi/180.0
def rad2deg(x): return x*180.0/math.pi
def norm360(x):
    x=x%360.0
    return x+360.0 if x<0 else x
def f_from_fov(size,fov): return size/(2.0*math.tan(deg2rad(fov)/2.0))
def unit(v):
    v=np.asarray(v,dtype=float); n=np.linalg.norm(v)
    return v/n if n>1e-12 else v
def lla_to_ecef(lat,lon,h):
    lat=deg2rad(lat); lon=deg2rad(lon); n=A/math.sqrt(1-E2*math.sin(lat)**2)
    return np.array([(n+h)*math.cos(lat)*math.cos(lon),(n+h)*math.cos(lat)*math.sin(lon),(n*(1-E2)+h)*math.sin(lat)],dtype=float)
def lla_to_enu(ref,p):
    lat0,lon0,h0=ref; dx,dy,dz=lla_to_ecef(*p)-lla_to_ecef(*ref); lat=deg2rad(lat0); lon=deg2rad(lon0)
    east=-math.sin(lon)*dx+math.cos(lon)*dy
    north=-math.sin(lat)*math.cos(lon)*dx-math.sin(lat)*math.sin(lon)*dy+math.cos(lat)*dz
    up=math.cos(lat)*math.cos(lon)*dx+math.cos(lat)*math.sin(lon)*dy+math.sin(lat)*dz
    return np.array([east,north,up],dtype=float)
def az_el_from_ray(ray):
    ray=unit(ray); az=rad2deg(math.atan2(ray[0],ray[1])); az=az+360 if az<0 else az; el=rad2deg(math.asin(max(-1,min(1,ray[2])))); return az,el

def parse_time_to_ms(v):
    if v is None or v=='': return None
    try: x=float(str(v).strip())
    except Exception:
        try: return int(datetime.fromisoformat(str(v).strip().replace('Z','+00:00')).timestamp()*1000)
        except Exception:
            m=re.search(r'(\d{10,19})',str(v));
            if not m: return None
            x=float(m.group(1))
    if x>1e17: return int(x/1e6)
    if x>1e14: return int(x/1e3)
    if x>1e11: return int(x)
    if x>1e9: return int(x*1000)
    return int(x)
def camera_id_norm(v):
    s=str(v).strip(); m=re.search(r'(\d{3})',s); return m.group(1) if m else s.replace('CAM_','')
def cam_group(cam):
    c=int(camera_id_norm(cam))
    if c in WIDE_IDS: return 'wide', WIDE_IDS.index(c)
    if c in TELE_IDS: return 'tele', TELE_IDS.index(c)
    return None,None

def parse_detections(text):
    rows=[]
    for line_no,raw in enumerate(text.splitlines(),1):
        line=raw.strip()
        if not line: continue
        if 'payload=' in line: line=line.split('payload=',1)[1].strip()
        try: obj=json.loads(line)
        except Exception:
            parts=[p.strip() for p in re.split(r'[,\t ]+',raw.strip()) if p.strip()]
            if len(parts)>=4:
                try: rows.append({'timestamp':parse_time_to_ms(parts[0]),'camera_id':camera_id_norm(parts[1]),'u':float(parts[2]),'v':float(parts[3]),'confidence':float(parts[4]) if len(parts)>4 else 1.0,'line':line_no})
                except Exception: pass
            continue
        if isinstance(obj,dict) and 'payload' in obj and isinstance(obj['payload'],dict): obj=obj['payload']
        ts=parse_time_to_ms(obj.get('timestamp') or obj.get('time') or obj.get('ts'))
        cam=obj.get('camera_id') or obj.get('cam_id') or obj.get('camera')
        if cam is None and obj.get('camera_ip'): cam='CAM_'+str(obj.get('camera_ip')).split('.')[-1]
        if ts is None or cam is None: continue
        cam=camera_id_norm(cam); detections=obj.get('detections')
        if detections is None and ('bbox' in obj or ('u' in obj and 'v' in obj)): detections=[obj]
        if not detections: continue
        for det in detections:
            try:
                if 'center_u' in det and 'center_v' in det: u=float(det['center_u']); v=float(det['center_v'])
                elif 'u' in det and 'v' in det: u=float(det['u']); v=float(det['v'])
                elif 'bbox' in det:
                    x1,y1,x2,y2=[float(x) for x in det['bbox']]; u=(x1+x2)/2; v=(y1+y2)/2
                else: continue
                rows.append({'timestamp':ts,'camera_id':cam,'u':u,'v':v,'confidence':float(det.get('confidence',det.get('conf',1.0))),'line':line_no})
            except Exception: pass
    return rows

def parse_rtk(text):
    rows=[]
    try:
        reader=csv.DictReader(io.StringIO(text))
        if reader.fieldnames:
            fields={f.lower().strip():f for f in reader.fieldnames if f}
            def pick(*names):
                for n in names:
                    if n in fields: return fields[n]
                for low,orig in fields.items():
                    if any(n in low for n in names): return orig
                return None
            tk=pick('timestamp','time','ts'); latk=pick('lat','latitude','纬度'); lonk=pick('lon','lng','longitude','经度'); altk=pick('alt','height','高')
            if latk and lonk and altk:
                for i,r in enumerate(reader,2):
                    try: rows.append({'timestamp':parse_time_to_ms(r.get(tk)) if tk else None,'lat':float(r[latk]),'lon':float(r[lonk]),'alt':float(r[altk]),'line':i})
                    except Exception: pass
                if rows: return rows
    except Exception: pass
    for line_no,raw in enumerate(text.splitlines(),1):
        nums=[float(x) for x in re.findall(r'[-+]?\d+(?:\.\d+)?',raw)]
        if len(nums)<3: continue
        best=None
        for i in range(len(nums)-1):
            if -90<=nums[i]<=90 and -180<=nums[i+1]<=180: best=i; break
        if best is None or best+2>=len(nums): continue
        rows.append({'timestamp':parse_time_to_ms(nums[0]) if best>=1 else None,'lat':nums[best],'lon':nums[best+1],'alt':nums[best+2],'line':line_no})
    return rows

def match_rtk(dets,rtks,max_dt_ms):
    rtks=[r for r in rtks if r.get('timestamp') is not None]; rtks.sort(key=lambda r:r['timestamp'])
    if not rtks: return []
    import bisect
    times=[r['timestamp'] for r in rtks]; pairs=[]
    for d in dets:
        ts=d.get('timestamp')
        if ts is None: continue
        j=bisect.bisect_left(times,ts); cand=[]
        if j<len(rtks): cand.append(rtks[j])
        if j>0: cand.append(rtks[j-1])
        if not cand: continue
        r=min(cand,key=lambda x:abs(x['timestamp']-ts)); dt=abs(r['timestamp']-ts)
        if dt<=max_dt_ms: pairs.append((d,r,dt))
    return pairs

def calc_intrinsics(img_w,img_h,tele_roll):
    wide={'fx':f_from_fov(img_w,WIDE_FOV_H),'fy':f_from_fov(img_h,WIDE_FOV_V),'fov_h':WIDE_FOV_H,'fov_v':WIDE_FOV_V,'roll':0.0}
    if abs(float(tele_roll))==90: th,tv=TELE_FOV_V_NORMAL,TELE_FOV_H_NORMAL
    else: th,tv=TELE_FOV_H_NORMAL,TELE_FOV_V_NORMAL
    tele={'fx':f_from_fov(img_w,th),'fy':f_from_fov(img_h,tv),'fov_h':th,'fov_v':tv,'roll':float(tele_roll)}
    return wide,tele

def ray_from_image(u,v,cam_id,params,img_w,img_h,tele_roll):
    group,idx=cam_group(cam_id)
    if group is None: return None
    wide,tele=calc_intrinsics(img_w,img_h,tele_roll)
    if group=='wide': yaw=params['wide_yaw']-60*idx; elev=params['wide_el']; intr=wide
    else: yaw=params['tele_yaw']-60*idx; elev=params['tele_el']; intr=tele
    yaw=norm360(yaw); fx,fy=intr['fx'],intr['fy']; cx,cy=img_w/2,img_h/2
    x=(float(u)-cx)/fx; y=(float(v)-cy)/fy; vec=unit(np.array([x,y,1.0]))
    az=deg2rad(yaw); el=deg2rad(elev)
    forward=np.array([math.cos(el)*math.sin(az), math.cos(el)*math.cos(az), math.sin(el)])
    right0=np.array([math.cos(az), -math.sin(az), 0.0]); up0=unit(np.cross(right0,forward))
    roll=deg2rad(intr['roll']); right=math.cos(roll)*right0+math.sin(roll)*up0; up=-math.sin(roll)*right0+math.cos(roll)*up0
    return unit(vec[2]*forward+vec[0]*right-vec[1]*up)

def make_calibration(params,img_w,img_h,tele_roll):
    wide,tele=calc_intrinsics(img_w,img_h,tele_roll); cams={}
    for i,cid in enumerate(WIDE_IDS): cams[str(cid)]={'fx':round(wide['fx'],1),'fy':round(wide['fy'],1),'yaw':round(norm360(params['wide_yaw']-60*i),2),'elevation':round(params['wide_el'],2),'roll':0.0,'fov_h':WIDE_FOV_H,'fov_v':WIDE_FOV_V}
    for i,cid in enumerate(TELE_IDS): cams[str(cid)]={'fx':round(tele['fx'],1),'fy':round(tele['fy'],1),'yaw':round(norm360(params['tele_yaw']-60*i),2),'elevation':round(params['tele_el'],2),'roll':float(tele_roll),'fov_h':round(tele['fov_h'],2),'fov_v':round(tele['fov_v'],2)}
    return cams

def yaml_from_cams(cams):
    out=['calibration:','  cameras:']
    for cid in [str(x) for x in WIDE_IDS+TELE_IDS]:
        c=cams[cid]; out.append(f'    "{cid}": {{fx: {c["fx"]:.1f}, fy: {c["fy"]:.1f}, yaw: {c["yaw"]:.2f}, elevation: {c["elevation"]:.2f}, roll: {c["roll"]:.2f}, fov_h: {c["fov_h"]:.2f}, fov_v: {c["fov_v"]:.2f}}}')
    return '\n'.join(out)

def fit_calibration(payload):
    if np is None or least_squares is None: raise RuntimeError('scipy/numpy unavailable: '+str(SCIPY_IMPORT_ERROR))
    dets=parse_detections(payload.get('detections_text','')); rtks=parse_rtk(payload.get('rtk_text',''))
    img_w=int(payload.get('img_w') or 2048); img_h=int(payload.get('img_h') or 1500); tele_roll=float(payload.get('tele_roll',90)); max_dt_ms=int(payload.get('max_dt_ms') or 150); min_conf=float(payload.get('min_conf') or 0)
    base=(float(payload['base_lat']),float(payload['base_lon']),float(payload['base_alt']))
    init={'wide_yaw':float(payload.get('init_wide_yaw',37)),'tele_yaw':float(payload.get('init_tele_yaw',98.6)),'wide_el':float(payload.get('init_wide_el',0)),'tele_el':float(payload.get('init_tele_el',31))}
    dets=[d for d in dets if d.get('confidence',1)>=min_conf and cam_group(d['camera_id'])[0] is not None]
    pairs=match_rtk(dets,rtks,max_dt_ms)
    obs=[]
    for d,r,dt in pairs:
        enu=lla_to_enu(base,(r['lat'],r['lon'],r['alt']))
        if np.linalg.norm(enu)>1e-6: obs.append((d,unit(enu),dt))
    if len(obs)<4: raise ValueError(f'有效匹配点太少：{len(obs)}。解析 detections={len(dets)}, rtk={len(rtks)}, matched={len(pairs)}')
    names=['wide_yaw','tele_yaw']; x0=[init['wide_yaw'],init['tele_yaw']]
    if payload.get('fit_wide_el',True): names.append('wide_el'); x0.append(init['wide_el'])
    if payload.get('fit_tele_el',True): names.append('tele_el'); x0.append(init['tele_el'])
    def unpack(x):
        p=dict(init)
        for n,v in zip(names,x): p[n]=float(v)
        return p
    def residual(x):
        p=unpack(x); res=[]
        for d,true_ray,dt in obs:
            pred=ray_from_image(d['u'],d['v'],d['camera_id'],p,img_w,img_h,tele_roll)
            if pred is not None: res.extend((pred-true_ray).tolist())
        return np.array(res)
    result=least_squares(residual,np.array(x0,dtype=float),loss='soft_l1',f_scale=0.03,max_nfev=1000)
    params=unpack(result.x); cams=make_calibration(params,img_w,img_h,tele_roll)
    per={}; errs=[]
    for d,true_ray,dt in obs:
        pred=ray_from_image(d['u'],d['v'],d['camera_id'],params,img_w,img_h,tele_roll); dot=float(np.clip(np.dot(pred,true_ray),-1,1)); ang=rad2deg(math.acos(dot)); paz,pel=az_el_from_ray(pred); taz,tel=az_el_from_ray(true_ray); cam='CAM_'+camera_id_norm(d['camera_id']); per.setdefault(cam,[]).append(ang); errs.append({'camera_id':cam,'angular_error_deg':round(ang,4),'pred_az':round(paz,3),'pred_el':round(pel,3),'true_az':round(taz,3),'true_el':round(tel,3),'dt_ms':dt})
    allerr=[e['angular_error_deg'] for e in errs]
    summary={'parsed_detections':len(parse_detections(payload.get('detections_text',''))),'used_detections':len(dets),'parsed_rtk':len(rtks),'matched_pairs':len(obs),'params':{k:round(v,4) for k,v in params.items()},'mean_error_deg':round(float(np.mean(allerr)),4),'median_error_deg':round(float(np.median(allerr)),4),'max_error_deg':round(float(np.max(allerr)),4),'per_camera':{k:{'count':len(v),'mean_deg':round(float(np.mean(v)),4),'max_deg':round(float(np.max(v)),4)} for k,v in sorted(per.items())},'success':bool(result.success),'optimizer_message':result.message}
    return {'summary':summary,'calibration':{'cameras':cams},'yaml':yaml_from_cams(cams),'errors_preview':errs[:200]}
HTML='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RTK快速标定</title><style>body{margin:0;background:#0f1115;color:#eef4ff;font-family:system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}.wrap{max-width:1240px;margin:auto;padding:26px}.panel{background:#171b24;border:1px solid #2c3444;border-radius:14px;padding:16px;margin:14px 0}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}label{display:block;color:#aec0d6;font-size:13px;margin-bottom:5px}input,textarea,select{width:100%;box-sizing:border-box;background:#0e131b;color:#f2f6ff;border:1px solid #344054;border-radius:9px;padding:9px;font-size:14px}textarea{height:180px;font-family:ui-monospace,Consolas,monospace}button{background:#2d7dff;color:#fff;border:0;border-radius:10px;padding:10px 14px;font-weight:700;cursor:pointer;margin-right:8px}.secondary{background:#30394a}pre{white-space:pre-wrap;background:#0b0f16;border:1px solid #263044;border-radius:12px;padding:12px;max-height:380px;overflow:auto}.hint{color:#aebbd0;line-height:1.55}table{width:100%;border-collapse:collapse}td,th{border-bottom:1px solid #2a3140;padding:8px;text-align:right}td:first-child,th:first-child{text-align:left}@media(max-width:900px){.grid{grid-template-columns:repeat(2,1fr)}}@media(max-width:560px){.grid{grid-template-columns:1fr}}</style></head><body><div class="wrap"><h1>RTK 飞一圈快速标定工具</h1><div class="hint">上传/粘贴检测日志和无人机 RTK 日志，拟合 CAM101广角中心方位角、CAM111长焦中心方位角，以及两圈俯仰修正量。编号规则固定为：编号逆时针递增，yaw 每次 -60°。</div><div class="panel"><h2>1. 基本参数</h2><div class="grid"><div><label>设备/基站纬度 lat</label><input id="base_lat" value="22.370509250"></div><div><label>设备/基站经度 lon</label><input id="base_lon" value="113.523297780"></div><div><label>设备/基站高 alt/m</label><input id="base_alt" value="14.063"></div><div><label>最大时间匹配差/ms</label><input id="max_dt_ms" value="150"></div><div><label>初始 CAM101 yaw</label><input id="init_wide_yaw" value="37.0"></div><div><label>初始 CAM111 yaw</label><input id="init_tele_yaw" value="98.6"></div><div><label>初始广角俯仰</label><input id="init_wide_el" value="0.0"></div><div><label>初始长焦俯仰</label><input id="init_tele_el" value="31.0"></div><div><label>图像宽度</label><input id="img_w" value="2048"></div><div><label>图像高度</label><input id="img_h" value="1500"></div><div><label>长焦 roll</label><select id="tele_roll"><option value="90" selected>顺时针90°</option><option value="-90">逆时针90°</option><option value="0">不旋转</option></select></div><div><label>最低置信度</label><input id="min_conf" value="0.0"></div></div><p><label><input type="checkbox" id="fit_wide_el" checked> 拟合广角俯仰修正</label> <label><input type="checkbox" id="fit_tele_el" checked> 拟合长焦俯仰修正</label></p></div><div class="panel"><h2>2. 输入数据</h2><p class="hint">检测日志支持 MQTT payload={...}、JSONL，或简单 CSV：timestamp,camera_id,u,v,confidence。RTK 支持 CSV 表头 timestamp,lat,lon,alt。</p><label>检测日志</label><textarea id="detections_text"></textarea><label>RTK 日志</label><textarea id="rtk_text" placeholder="timestamp,lat,lon,alt"></textarea><p><button onclick="fit()">开始拟合</button><button class="secondary" onclick="copyYaml()">复制 YAML</button><button class="secondary" onclick="downloadYaml()">下载 YAML</button></p></div><div class="panel"><h2>3. 拟合结果</h2><pre id="summary">等待拟合...</pre></div><div class="panel"><h2>4. 标定 YAML</h2><textarea id="yaml_out" style="height:300px"></textarea></div><div class="panel"><h2>5. 每台相机误差</h2><div id="percam"></div></div></div><script>async function fit(){const ids=['base_lat','base_lon','base_alt','max_dt_ms','init_wide_yaw','init_tele_yaw','init_wide_el','init_tele_el','img_w','img_h','tele_roll','min_conf','detections_text','rtk_text'];const p={};ids.forEach(id=>p[id]=document.getElementById(id).value);p.fit_wide_el=document.getElementById('fit_wide_el').checked;p.fit_tele_el=document.getElementById('fit_tele_el').checked;document.getElementById('summary').textContent='拟合中...';const res=await fetch('/api/fit',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(p)});const data=await res.json();if(!res.ok){document.getElementById('summary').textContent='错误：'+(data.error||JSON.stringify(data));return;}document.getElementById('summary').textContent=JSON.stringify(data.summary,null,2);document.getElementById('yaml_out').value=data.yaml;const pc=data.summary.per_camera||{};let html='<table><tr><th>相机</th><th>点数</th><th>平均角误差/°</th><th>最大角误差/°</th></tr>';Object.keys(pc).forEach(k=>{html+=`<tr><td>${k}</td><td>${pc[k].count}</td><td>${pc[k].mean_deg}</td><td>${pc[k].max_deg}</td></tr>`});html+='</table>';document.getElementById('percam').innerHTML=html;}async function copyYaml(){await navigator.clipboard.writeText(document.getElementById('yaml_out').value);alert('已复制 YAML')}function downloadYaml(){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([document.getElementById('yaml_out').value],{type:'text/yaml'}));a.download='calibration_fitted.yaml';a.click();}</script></body></html>'''
class Handler(BaseHTTPRequestHandler):
    def send_body(self,code,body,ctype='text/html; charset=utf-8'):
        if isinstance(body,str): body=body.encode('utf-8')
        self.send_response(code); self.send_header('Content-Type',ctype); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self): self.send_body(200,HTML) if urlparse(self.path).path in ('/','/index.html') else self.send_body(404,'not found','text/plain')
    def do_POST(self):
        if urlparse(self.path).path!='/api/fit': self.send_body(404,json.dumps({'error':'not found'}),'application/json'); return
        try:
            n=int(self.headers.get('Content-Length','0')); payload=json.loads(self.rfile.read(n).decode('utf-8')); out=fit_calibration(payload); self.send_body(200,json.dumps(out,ensure_ascii=False),'application/json; charset=utf-8')
        except Exception as exc: self.send_body(400,json.dumps({'error':str(exc)},ensure_ascii=False),'application/json; charset=utf-8')
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--host',default='0.0.0.0'); ap.add_argument('--port',type=int,default=8892); args=ap.parse_args(); print(f'Quick calibration UI: http://192.168.137.149:{args.port}/',flush=True); ThreadingHTTPServer((args.host,args.port),Handler).serve_forever()
if __name__=='__main__': main()
