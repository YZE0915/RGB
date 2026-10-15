#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, json, math, os, platform, re, sys, threading, time
from ctypes import *
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import cv2
import numpy as np

try:
    from scipy.optimize import least_squares
except Exception as exc:
    least_squares = None
    SCIPY_ERROR = repr(exc)
else:
    SCIPY_ERROR = None
try:
    import paho.mqtt.client as mqtt
except Exception as exc:
    mqtt = None
    MQTT_ERROR = repr(exc)
else:
    MQTT_ERROR = None
try:
    from ultralytics import YOLO
except Exception as exc:
    YOLO = None
    YOLO_ERROR = repr(exc)
else:
    YOLO_ERROR = None

if platform.system() == 'Windows':
    sys.path.append(os.path.join(os.getenv('MVCAM_COMMON_RUNENV'), 'Samples', 'Python', 'MvImport'))
else:
    sys.path.append('/opt/MVS/Samples/aarch64/Python/MvImport')
from MvCameraControl_class import *

PIXEL_BAYER_GR8 = 0x01080009
USER_TO_CAM_ID = {'RW1': 'CAM_121', 'RT1': 'CAM_122', 'RT2': 'CAM_123'}
A=6378137.0; F=1/298.257223563; E2=F*(2-F)
DATA_DIR=os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE=os.path.join(DATA_DIR,'color_click_calib_config.json')
SAMPLE_FILE=os.path.join(DATA_DIR,'color_click_calib_samples.jsonl')
CALIBRATION_ROOT=os.path.abspath(os.path.join(DATA_DIR,'..','..','calibration'))
MODEL_DIRS=[os.path.join(DATA_DIR,'..','..','camera_linux_ubuntu22_0816','weights'), os.path.join(DATA_DIR,'weights')]
DET_DEFAULTS={'enabled':False,'model':'','conf':0.1,'imgsz':1088,'det_w':1280,'det_h':960,'mqtt_enabled':False,'mqtt_topic':'detection/infrared','device_id':'DEVICE_001','classes':None}

def deg2rad(x): return x*math.pi/180.0
def rad2deg(x): return x*180.0/math.pi
def norm360(x):
    x=x%360.0
    return x+360.0 if x<0 else x
def wrap180(x): return (x+180.0)%360.0-180.0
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
    ray=unit(ray); az=rad2deg(math.atan2(ray[0],ray[1])); az=az+360 if az<0 else az; el=rad2deg(math.asin(max(-1,min(1,float(ray[2]))))); return az,el

def ray_from_image(u,v,cfg,img_w,img_h):
    calib_size=cfg.get('calibration_image_size') or [img_w,img_h]
    calib_w=float(calib_size[0]); calib_h=float(calib_size[1])
    sx=float(img_w)/calib_w; sy=float(img_h)/calib_h
    fx=float(cfg.get('fx') or f_from_fov(calib_w,cfg.get('fov_h',60.98)))*sx
    fy=float(cfg.get('fy') or f_from_fov(calib_h,cfg.get('fov_v',46.66)))*sy
    cx=float(cfg.get('cx',calib_w/2.0))*sx; cy=float(cfg.get('cy',calib_h/2.0))*sy
    distortion=cfg.get('dist_coeffs')
    if distortion:
        camera_matrix=np.array([[fx,0.0,cx],[0.0,fy,cy],[0.0,0.0,1.0]],dtype=np.float64)
        point=np.array([[[float(u),float(v)]]],dtype=np.float64)
        x,y=cv2.undistortPoints(point,camera_matrix,np.asarray(distortion,dtype=np.float64)).reshape(2)
    else:
        x=(float(u)-cx)/fx; y=(float(v)-cy)/fy
    vec=unit(np.array([x,y,1.0],dtype=float))
    yaw=norm360(float(cfg.get('yaw',0.0))); elev=float(cfg.get('elevation',0.0)); roll=float(cfg.get('roll',0.0))
    az=deg2rad(yaw); el=deg2rad(elev)
    forward=np.array([math.cos(el)*math.sin(az), math.cos(el)*math.cos(az), math.sin(el)],dtype=float)
    right0=np.array([math.cos(az), -math.sin(az), 0.0],dtype=float)
    up0=unit(np.cross(right0,forward))
    rr=deg2rad(roll); right=math.cos(rr)*right0+math.sin(rr)*up0; up=-math.sin(rr)*right0+math.cos(rr)*up0
    return unit(vec[2]*forward+vec[0]*right-vec[1]*up)

def decode_ip(n):
    return '.'.join(str((int(n)>>s)&0xff) for s in (24,16,8,0))

def cstr(arr):
    return bytes(arr).split(b'\0', 1)[0].decode(errors='ignore')

class ColorCamera:
    def __init__(self, st, ip, cam_id, width=2048, height=1500, fps=9.0, gev_scpd=3500):
        self.st=st; self.ip=ip; self.cam_id=cam_id; self.width=width; self.height=height; self.fps=fps; self.gev_scpd=gev_scpd
        self.handle=MvCamera(); self.is_opened=False; self.payload_size=0; self.buf=None
    def open(self):
        ret=self.handle.MV_CC_CreateHandle(self.st)
        if ret!=0: print(f'[{self.cam_id}] CreateHandle failed {ret}'); return False
        ret=self.handle.MV_CC_OpenDevice(MV_ACCESS_Control,0)
        if ret!=0: print(f'[{self.cam_id}] OpenDevice failed {ret}'); return False
        for k,v in [('Width',self.width),('Height',self.height)]:
            ret=self.handle.MV_CC_SetIntValue(k,int(v))
            if ret!=0: print(f'[{self.cam_id}] Set {k}={v} failed ret={ret}')
        ret=self.handle.MV_CC_SetEnumValue('PixelFormat',PIXEL_BAYER_GR8)
        if ret!=0: print(f'[{self.cam_id}] Set BayerGR8 failed ret={ret}')
        self.handle.MV_CC_SetEnumValue('TriggerMode',MV_TRIGGER_MODE_OFF)
        self.handle.MV_CC_SetBoolValue('AcquisitionFrameRateEnable',True)
        self.handle.MV_CC_SetFloatValue('AcquisitionFrameRate',float(self.fps))
        self.handle.MV_CC_SetIntValue('GevSCPD',int(self.gev_scpd))
        self.handle.MV_CC_SetEnumValue('StreamBufferHandlingMode',2)
        for exp_auto in (2,1):
            ret=self.handle.MV_CC_SetEnumValue('ExposureAuto',exp_auto)
            if ret==0: break
        for gain_auto in (2,1):
            ret=self.handle.MV_CC_SetEnumValue('GainAuto',gain_auto)
            if ret==0: break
        self.handle.MV_CC_SetEnumValue('BalanceWhiteAuto',0)
        self.handle.MV_CC_SetIntValue('BlackLevel',240)
        ps=MVCC_INTVALUE(); ret=self.handle.MV_CC_GetIntValue('PayloadSize',ps)
        if ret!=0: print(f'[{self.cam_id}] Get PayloadSize failed {ret}'); return False
        self.payload_size=ps.nCurValue; self.buf=(c_ubyte*self.payload_size)()
        ret=self.handle.MV_CC_StartGrabbing()
        if ret!=0: print(f'[{self.cam_id}] StartGrabbing failed {ret}'); return False
        self.is_opened=True; print(f'[{self.cam_id}] opened {self.ip} {self.width}x{self.height} payload={self.payload_size}',flush=True); return True
    def get_frame(self):
        if not self.is_opened: return None
        info=MV_FRAME_OUT_INFO_EX(); ret=self.handle.MV_CC_GetOneFrameTimeout(self.buf,self.payload_size,info,200)
        if ret!=0: return None
        raw=np.frombuffer(self.buf,dtype=np.uint8)[:info.nFrameLen].reshape((info.nHeight,info.nWidth))
        bgr=cv2.cvtColor(raw,cv2.COLOR_BAYER_RG2BGR)
        bgr=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        return bgr
    def set_auto_exposure(self,mode):
        if not self.is_opened: raise RuntimeError(f'{self.cam_id} 未打开')
        mode=int(mode)
        if mode not in (0,1,2): raise ValueError('自动曝光模式只能是 0、1、2')
        ret=self.handle.MV_CC_SetEnumValue('ExposureAuto',mode)
        if ret!=0: raise RuntimeError(f'{self.cam_id} 设置 ExposureAuto={mode} 失败 ret={ret}')
        print(f'[{self.cam_id}] ExposureAuto={mode}',flush=True)
        return ret
    def close(self):
        if self.is_opened:
            self.handle.MV_CC_StopGrabbing(); self.handle.MV_CC_CloseDevice(); self.handle.MV_CC_DestroyHandle(); self.is_opened=False

class State:
    def __init__(self):
        self.lock=threading.Lock(); self.running=True
        self.base={'lat':22.370509250,'lon':113.523297780,'alt':14.063}
        self.det_cfg_defaults=dict(DET_DEFAULTS)
        self.cam_cfg={
            'CAM_121': {'ip':'192.168.1.121','yaw':66.612389,'elevation':2.591779,'roll':0.0,'fov_h':16.09,'fov_v':11.82},
            'CAM_122': {'ip':'192.168.1.122','yaw':45.0,'elevation':31.0,'roll':-90.0,'fov_h':16.09,'fov_v':16.09},
            'CAM_123': {'ip':'192.168.1.123','yaw':110.0,'elevation':31.0,'roll':-90.0,'fov_h':16.09,'fov_v':11.82},
        }
        if os.path.exists(CONFIG_FILE):
            try:
                saved=json.load(open(CONFIG_FILE,'r',encoding='utf-8'))
                if isinstance(saved.get('base'),dict): self.base.update(saved['base'])
                if isinstance(saved.get('cam_cfg'),dict): self.cam_cfg=saved['cam_cfg']
                if isinstance(saved.get('detection'),dict): self.det_cfg_defaults.update(saved['detection'])
            except Exception as exc: print('[config] load failed',repr(exc),flush=True)
        self.target_ips=['192.168.1.121','192.168.1.122','192.168.1.123']
        self.display_order=['192.168.1.122','192.168.1.123','192.168.1.121']
        self.rotate_ccw90={'CAM_122','CAM_123'}
        self.src_w=2048; self.src_h=1500; self.cell_w=640; self.cell_h=480; self.grid_cols=2; self.grid_rows=2
        self.latest_frames={}; self.latest_ts={}; self.latest_rtk=None; self.latest_mqtt_raw=None; self.latest_mqtt_meta=None
        self.latest_click=None; self.samples=[]; self.last_fit=None; self.mqtt_status='not started'; self.jpeg=None
        self.latest_full_frames={}; self.full_seq={}; self.det_model=None; self.det_model_path=''; self.det_status='stopped'; self.det_error=''; self.det_fps=0.0; self.det_boxes={}; self.latest_det={}; self.mqtt_client=None
        if os.path.exists(SAMPLE_FILE):
            try:
                with open(SAMPLE_FILE,'r',encoding='utf-8') as f:
                    self.samples=[json.loads(line) for line in f if line.strip()]
                if self.samples:
                    self.latest_click={k:v for k,v in self.samples[-1].items() if k!='true_ray'}
                    print(f'[samples] restored {len(self.samples)} points from {SAMPLE_FILE}',flush=True)
            except Exception as exc: print('[samples] load failed',repr(exc),flush=True)
        self.cameras=[]
STATE=State()

def save_runtime_config():
    with STATE.lock: data={'base':STATE.base,'cam_cfg':STATE.cam_cfg,'detection':dict(STATE.det_cfg_defaults)}
    tmp=CONFIG_FILE+'.tmp'
    with open(tmp,'w',encoding='utf-8') as f: json.dump(data,f,ensure_ascii=False,indent=2)
    os.replace(tmp,CONFIG_FILE)

def append_sample(sample):
    with open(SAMPLE_FILE,'a',encoding='utf-8') as f:
        f.write(json.dumps(sample,ensure_ascii=False,separators=(',',':'))+'\n')

def extract_rtk_points(payload):
    data=payload.get('data',payload) if isinstance(payload,dict) else payload; pts=[]
    if isinstance(data,dict) and isinstance(data.get('drone_info'),list): pts=data['drone_info']
    elif isinstance(data,list): pts=data
    elif isinstance(data,dict): pts=[data]
    out=[]
    for item in pts:
        if not isinstance(item,dict): continue
        lat=item.get('latitude',item.get('lat')); lon=item.get('longitude',item.get('lon',item.get('lng'))); alt=item.get('height',item.get('alt',item.get('h')))
        if lat is None or lon is None or alt is None: continue
        ts=item.get('timestamp',item.get('radarChangeTime',payload.get('timestamp',payload.get('sysTimestamp')) if isinstance(payload,dict) else None))
        out.append({'timestamp':ts,'lat':float(lat),'lon':float(lon),'alt':float(alt)})
    return out

def current_true_ray():
    with STATE.lock:
        r=dict(STATE.latest_rtk) if STATE.latest_rtk else None; b=dict(STATE.base)
    if not r: return None,None
    ray=unit(lla_to_enu((b['lat'],b['lon'],b['alt']),(r['lat'],r['lon'],r['alt']))); az,el=az_el_from_ray(ray); return ray,{'azimuth':az,'elevation':el,**r}

def scan_cameras():
    device_list=MV_CC_DEVICE_INFO_LIST(); ret=MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE,device_list)
    if ret!=0: print('[scan] Enum failed',ret); return []
    found={}
    for i in range(device_list.nDeviceNum):
        st=cast(device_list.pDeviceInfo[i],POINTER(MV_CC_DEVICE_INFO)).contents
        info=st.SpecialInfo.stGigEInfo
        ip=decode_ip(info.nCurrentIp)
        user=cstr(info.chUserDefinedName)
        model=cstr(info.chModelName)
        if ip in STATE.target_ips: found[ip]=(st,user,model)
        print(f'[scan] {i} {ip} user={user} model={model}',flush=True)
    cams=[]
    for ip in STATE.target_ips:
        item=found.get(ip)
        if not item: print('[scan] missing',ip); continue
        st,user,model=item
        cid=USER_TO_CAM_ID.get(user) or ('CAM_'+ip.replace('.', '_'))
        if cid not in STATE.cam_cfg:
            # Use a safe default for newly named cameras.
            STATE.cam_cfg[cid]={'ip':ip,'yaw':0.0,'elevation':0.0,'roll':0.0,'fov_h':60.98,'fov_v':46.66}
        STATE.cam_cfg[cid]['ip']=ip
        print(f'[scan] opening {cid} ip={ip} user={user} model={model}',flush=True)
        cam=ColorCamera(st,ip,cid,width=STATE.src_w,height=STATE.src_h)
        if cam.open(): cams.append(cam)
    return cams

def camera_worker(cam):
    while STATE.running:
        frame=cam.get_frame()
        if frame is not None:
            with STATE.lock:
                STATE.full_seq[cam.ip]=STATE.full_seq.get(cam.ip,0)+1
                STATE.latest_full_frames[cam.ip]=(cam.cam_id,frame,time.time())
            if cam.cam_id in STATE.rotate_ccw90:
                disp=cv2.rotate(frame,cv2.ROTATE_90_COUNTERCLOCKWISE)
            else:
                disp=frame
            small=cv2.resize(disp,(STATE.cell_w,STATE.cell_h))
            with STATE.lock:
                STATE.latest_frames[cam.ip]=(cam.cam_id,small,time.time())
        time.sleep(0.001)

def src_to_cell(ip,x1,y1,x2,y2):
    cfg=next((cid for cid,c in STATE.cam_cfg.items() if c.get('ip')==ip),None)
    sw,sh,cw,ch=STATE.src_w,STATE.src_h,STATE.cell_w,STATE.cell_h
    if cfg in STATE.rotate_ccw90:
        ax1,ay1,ax2,ay2=y1/sh, 1-x2/sw, y2/sh, 1-x1/sw
        return ax1*cw, ay1*ch, ax2*cw, ay2*ch
    return x1/sw*cw, y1/sh*ch, x2/sw*cw, y2/sh*ch

def canvas_worker():
    while STATE.running:
        canvas=np.zeros((STATE.grid_rows*STATE.cell_h,STATE.grid_cols*STATE.cell_w,3),dtype=np.uint8)
        with STATE.lock: snap=dict(STATE.latest_frames); boxes=dict(STATE.det_boxes)
        for idx,ip in enumerate(STATE.display_order):
            r=idx//STATE.grid_cols; c=idx%STATE.grid_cols; item=snap.get(ip)
            if item is None: frame=np.zeros((STATE.cell_h,STATE.cell_w,3),dtype=np.uint8); cid='waiting'
            else: cid,frame,ts=item; frame=frame.copy(); cv2.putText(frame,f'{ip} {cid}',(12,28),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)
            det=boxes.get(ip)
            if det and time.time()-det[0]<2.0:
                for x1,y1,x2,y2,conf,cls in det[1]:
                    cx1,cy1,cx2,cy2=src_to_cell(ip,x1,y1,x2,y2)
                    cv2.rectangle(frame,(int(cx1),int(cy1)),(int(cx2),int(cy2)),(0,255,0),2)
                    cv2.putText(frame,f'{cls} {conf:.2f}',(int(cx1),max(24,int(cy1)-8)),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,255,0),2)
            canvas[r*STATE.cell_h:(r+1)*STATE.cell_h,c*STATE.cell_w:(c+1)*STATE.cell_w]=frame
        ok,jpg=cv2.imencode('.jpg',canvas,[int(cv2.IMWRITE_JPEG_QUALITY),82])
        if ok:
            with STATE.lock: STATE.jpeg=jpg.tobytes()
        time.sleep(1/12)

def start_mqtt(host,port,topic):
    if mqtt is None:
        with STATE.lock: STATE.mqtt_status='paho-mqtt unavailable '+str(MQTT_ERROR)
        return
    def on_connect(client,userdata,flags,rc):
        with STATE.lock: STATE.mqtt_status=f'connected rc={rc} topic={topic}'
        client.subscribe(topic)
    def on_message(client,userdata,msg):
        try:
            recv_ms=int(time.time()*1000)
            raw_text=msg.payload.decode('utf-8',errors='replace')
            payload=json.loads(raw_text); pts=extract_rtk_points(payload)
            with STATE.lock:
                STATE.latest_mqtt_raw=payload
                STATE.latest_mqtt_meta={'topic':msg.topic,'qos':msg.qos,'retain':bool(msg.retain),'recv_ms':recv_ms,'bytes':len(msg.payload)}
                if pts: STATE.latest_rtk={'recv_ms':recv_ms,**pts[-1]}
        except Exception as e:
            with STATE.lock:
                STATE.latest_mqtt_raw={'unparsed_text':msg.payload.decode('utf-8',errors='replace')}
                STATE.latest_mqtt_meta={'topic':msg.topic,'qos':msg.qos,'retain':bool(msg.retain),'recv_ms':int(time.time()*1000),'bytes':len(msg.payload)}
                STATE.mqtt_status='bad packet '+str(e)
    def run():
        try:
            c=mqtt.Client(client_id=f'color-click-calib-{int(time.time())}'); c.on_connect=on_connect; c.on_message=on_message; c.connect(host,port,60); c.loop_start()
            with STATE.lock: STATE.mqtt_client=c
            while STATE.running: time.sleep(1.0)
        except Exception as e:
            with STATE.lock: STATE.mqtt_status='mqtt failed '+repr(e)
    threading.Thread(target=run,daemon=True).start()

def list_models():
    found=[]
    for d in MODEL_DIRS:
        d=os.path.abspath(d)
        if not os.path.isdir(d): continue
        for f in sorted(os.listdir(d)):
            if f.endswith('.pt'): found.append(os.path.join(d,f))
    return found

def list_intrinsics_files():
    found=[]
    if not os.path.isdir(CALIBRATION_ROOT): return found
    for root,_,files in os.walk(CALIBRATION_ROOT):
        for name in sorted(files):
            if not name.lower().endswith('.json'): continue
            path=os.path.join(root,name)
            try:
                data=json.load(open(path,'r',encoding='utf-8'))
                matrix=data.get('camera_matrix'); distortion=data.get('dist_coeffs'); size=data.get('image_size')
                if not (isinstance(matrix,list) and len(matrix)==3 and isinstance(distortion,list) and len(distortion)>=4 and isinstance(size,list) and len(size)==2): continue
                rel=os.path.relpath(path,CALIBRATION_ROOT)
                found.append({'path':rel,'label':rel,'image_size':size,'rms':data.get('rms_error_from_calibrateCamera')})
            except Exception:
                continue
    return sorted(found,key=lambda item:item['path'])

def apply_intrinsics_file(camera_id,relative_path):
    if camera_id not in STATE.cam_cfg: raise ValueError(f'未知相机 {camera_id}')
    path=os.path.abspath(os.path.join(CALIBRATION_ROOT,str(relative_path)))
    if os.path.commonpath([CALIBRATION_ROOT,path])!=CALIBRATION_ROOT: raise ValueError('内参文件路径越界')
    if not os.path.isfile(path): raise ValueError(f'内参文件不存在: {relative_path}')
    data=json.load(open(path,'r',encoding='utf-8'))
    matrix=data.get('camera_matrix'); distortion=data.get('dist_coeffs'); size=data.get('image_size')
    if not (isinstance(matrix,list) and len(matrix)==3 and isinstance(distortion,list) and len(distortion)>=4 and isinstance(size,list) and len(size)==2):
        raise ValueError('文件不包含完整的 camera_matrix、dist_coeffs 和 image_size')
    width,height=float(size[0]),float(size[1]); fx=float(matrix[0][0]); fy=float(matrix[1][1])
    values={'fx':fx,'fy':fy,'cx':float(matrix[0][2]),'cy':float(matrix[1][2]),
            'dist_coeffs':[float(value) for value in distortion],
            'calibration_image_size':[int(size[0]),int(size[1])],
            'fov_h':rad2deg(2.0*math.atan(width/(2.0*fx))),
            'fov_v':rad2deg(2.0*math.atan(height/(2.0*fy))),
            'intrinsics_source':'calibration/'+os.path.relpath(path,CALIBRATION_ROOT)}
    with STATE.lock: STATE.cam_cfg[camera_id].update(values)
    save_runtime_config()
    return {'ok':True,'camera_id':camera_id,**values}

def load_det_model():
    with STATE.lock: path=STATE.det_cfg_defaults.get('model','')
    if not path: raise RuntimeError('未选择检测模型')
    if not os.path.exists(path): raise RuntimeError(f'模型文件不存在: {path}')
    if YOLO is None: raise RuntimeError('ultralytics unavailable '+str(YOLO_ERROR))
    model=YOLO(path)
    STATE.det_model=model; STATE.det_model_path=path
    print(f'[DET] model loaded {path}',flush=True)
    return model

def detection_worker():
    last_seq={}
    times=[]
    while STATE.running:
        with STATE.lock:
            enabled=bool(STATE.det_cfg_defaults.get('enabled',False))
            frames=dict(STATE.latest_full_frames); seqs=dict(STATE.full_seq)
        if not enabled:
            time.sleep(0.5); continue
        try:
            if STATE.det_model is None or STATE.det_model_path!=STATE.det_cfg_defaults.get('model',''):
                load_det_model()
            batch=[]; infos=[]; any_new=False
            for ip in STATE.display_order:
                item=frames.get(ip); sq=seqs.get(ip,-1)
                if item is None: continue
                if last_seq.get(ip,-1)!=sq: any_new=True
                last_seq[ip]=sq
                cid,full,fts=item
                f=full.copy()
                with STATE.lock: dw=int(STATE.det_cfg_defaults.get('det_w',1280)); dh=int(STATE.det_cfg_defaults.get('det_h',960))
                if f.shape[1]!=dw or f.shape[0]!=dh: f=cv2.resize(f,(dw,dh))
                batch.append(f); infos.append((ip,sq,cid,fts))
            if not batch or not any_new:
                time.sleep(0.02); continue
            with STATE.lock:
                conf=float(STATE.det_cfg_defaults.get('conf',0.1)); imgsz=int(STATE.det_cfg_defaults.get('imgsz',1088))
            t0=time.perf_counter()
            results=STATE.det_model(batch,conf=conf,imgsz=imgsz,verbose=False)
            times.append(time.perf_counter()-t0)
            if len(times)>20: times.pop(0)
            with STATE.lock:
                STATE.det_fps=1.0/(sum(times)/len(times)) if times else 0.0
                STATE.det_status='running'; STATE.det_error=''
            for i,res in enumerate(results):
                ip,sq,cid,fts=infos[i]
                dets=[]; boxes=[]
                if res.boxes is not None and len(res.boxes)>0:
                    xyxy=res.boxes.xyxy.cpu().numpy(); confs=res.boxes.conf.cpu().numpy(); cls=res.boxes.cls.cpu().numpy()
                    with STATE.lock:
                        cfg=dict(STATE.cam_cfg.get(cid,{})); sw=STATE.src_w; sh=STATE.src_h
                    fx=cfg.get('fx') or f_from_fov(sw,float(cfg.get('fov_h',16.09)))
                    fy=cfg.get('fy') or f_from_fov(sh,float(cfg.get('fov_v',11.82)))
                    cx=float(cfg.get('cx',sw/2.0)); cy=float(cfg.get('cy',sh/2.0))
                    for j in range(len(xyxy)):
                        x1,y1,x2,y2=xyxy[j]
                        u=(x1+x2)/2.0*sw/STATE.det_cfg_defaults.get('det_w',1280)
                        v=(y1+y2)/2.0*sh/STATE.det_cfg_defaults.get('det_h',960)
                        ray=ray_from_image(u,v,cfg,sw,sh); az,el=az_el_from_ray(ray)
                        cname=str(res.names.get(int(cls[j]),str(int(cls[j]))))
                        boxes.append((float(x1)*sw/STATE.det_cfg_defaults.get('det_w',1280),float(y1)*sh/STATE.det_cfg_defaults.get('det_h',960),float(x2)*sw/STATE.det_cfg_defaults.get('det_w',1280),float(y2)*sh/STATE.det_cfg_defaults.get('det_h',960),float(confs[j]),cname))
                        dets.append({'target_id':j+1,'class_id':int(cls[j]),'class_name':cname,'confidence':round(float(confs[j]),4),'bbox':[int(v) for v in (x1,y1,x2,y2)],'azimuth_deg':round(az,4),'elevation_deg':round(el,4)})
                with STATE.lock:
                    STATE.det_boxes[ip]=(time.time(),boxes)
                    if dets: STATE.latest_det[ip]=(time.time(),cid,dets)
                if dets:
                    publish_detection(ip,cid,dets,fts)
        except Exception as e:
            with STATE.lock:
                STATE.det_status='error'; STATE.det_error=str(e)[:200]
                if STATE.det_model is None:
                    STATE.det_status='no model loaded'
            time.sleep(1.0)

def publish_detection(ip,cid,dets,fts):
    with STATE.lock:
        det=dict(STATE.det_cfg_defaults); base=dict(STATE.base); topic=det.get('mqtt_topic','detection/infrared')
        enabled=bool(det.get('mqtt_enabled',False)); client=STATE.mqtt_client
    if not enabled or client is None: return
    payload={'type':'detection','device_id':det.get('device_id','DEVICE_001'),'camera':cid,'camera_id':cid,'camera_name':cid,'camera_ip':ip,
             'timestamp':time.time(),'frame_timestamp':fts,'count':len(dets),'detections':dets,'device_location':base}
    try:
        client.publish(topic,json.dumps(payload,ensure_ascii=False),qos=1)
    except Exception as e:
        with STATE.lock: STATE.mqtt_status='publish failed '+repr(e)[:120]

def fit_samples():
    if least_squares is None: raise RuntimeError('scipy unavailable '+str(SCIPY_ERROR))
    with STATE.lock:
        samples=list(STATE.samples); init={cid:dict(cfg) for cid,cfg in STATE.cam_cfg.items()}; src_w=STATE.src_w; src_h=STATE.src_h
    if len(samples)<6: raise ValueError('样本太少：联合拟合每台相机至少需要 6 个点，建议 9-15 个并覆盖中心、四边和四角')
    cams=sorted(set(s['camera_id'] for s in samples)); names=[]; x0=[]; lower=[]; upper=[]
    for cid in cams:
        cs=[s for s in samples if s['camera_id']==cid]
        if len(cs)<6: raise ValueError(f'{cid} 只有 {len(cs)} 个点，至少需要 6 个，建议 9-15 个')
        us=[float(s['u']) for s in cs]; vs=[float(s['v']) for s in cs]
        if max(us)-min(us)<src_w*0.35: raise ValueError(f'{cid} 的点击点水平覆盖不足，请增加靠近画面左右边缘的点')
        if max(vs)-min(vs)<src_h*0.35: raise ValueError(f'{cid} 的点击点垂直覆盖不足，请增加靠近画面上下边缘的点')
        c=init[cid]; yaw0=float(c.get('yaw',0.0)); el0=float(c.get('elevation',0.0))
        names += [(cid,k) for k in ('yaw','elevation')]
        x0 += [yaw0,el0]
        lower += [yaw0-15.0,max(-89.0,el0-15.0)]
        upper += [yaw0+15.0,min(89.0,el0+15.0)]
    def unpack(x):
        cfg={cid:dict(v) for cid,v in STATE.cam_cfg.items()}
        for (cid,k),v in zip(names,x): cfg[cid][k]=norm360(float(v)) if k=='yaw' else float(v)
        return cfg
    def residual(x):
        cfgs=unpack(x); res=[]
        for s in samples:
            pred=ray_from_image(s['u'],s['v'],cfgs[s['camera_id']],src_w,src_h); true=np.array(s['true_ray'])
            res.extend((pred-true).tolist())
        return np.array(res)
    result=least_squares(residual,np.array(x0,dtype=float),bounds=(np.array(lower),np.array(upper)),loss='soft_l1',f_scale=0.01,x_scale='jac',max_nfev=3000)
    fitted=unpack(result.x); errs=[]; per={}
    for s in samples:
        pred=ray_from_image(s['u'],s['v'],fitted[s['camera_id']],src_w,src_h); true=np.array(s['true_ray']); ang=rad2deg(math.acos(float(np.clip(np.dot(pred,true),-1,1))))
        errs.append(ang); per.setdefault(s['camera_id'],[]).append(ang)
    yaml=['color_calibration:','  cameras:']
    for cid in sorted(fitted):
        c=fitted[cid]
        fx=float(c.get('fx') or f_from_fov(src_w,float(c.get('fov_h',60.98))))
        fy=float(c.get('fy') or f_from_fov(src_h,float(c.get('fov_v',46.66))))
        yaml.append(f'    "{cid}": {{yaw: {c["yaw"]:.4f}, elevation: {c["elevation"]:.4f}, roll: {c.get("roll",0):.2f}, fx: {fx:.3f}, fy: {fy:.3f}, cx: {c.get("cx",src_w/2):.3f}, cy: {c.get("cy",src_h/2):.3f}, fov_h: {c.get("fov_h",60.98):.4f}, fov_v: {c.get("fov_v",46.66):.4f}}}')
    fit={'success':bool(result.success),'message':result.message,'sample_count':len(samples),'mean_error_deg':round(float(np.mean(errs)),5),'max_error_deg':round(float(np.max(errs)),5),'per_camera':{k:{'count':len(v),'mean_deg':round(float(np.mean(v)),5),'max_deg':round(float(np.max(v)),5)} for k,v in per.items()},'fitted':fitted,'yaml':'\n'.join(yaml)}
    with STATE.lock: STATE.last_fit=fit
    return fit

HTML=r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>彩色相机点击RTK标定</title><style>
body{margin:0;background:#0d1117;color:#eef4ff;font-family:system-ui}.wrap{display:grid;grid-template-columns:minmax(640px,1fr) 560px;gap:14px;padding:14px}.panel{background:#161b22;border:1px solid #303849;border-radius:12px;padding:12px}#box{position:relative;width:100%;aspect-ratio:4/3;background:#05070a}#view{width:100%;height:100%;object-fit:contain}.overlay{position:absolute;inset:0;cursor:crosshair}.line{position:absolute;background:rgba(255,255,0,.55)}.v{top:0;bottom:0;width:1px;left:50%}.h{left:0;right:0;height:1px;top:50%}.mark{position:absolute;width:12px;height:12px;border:2px solid red;border-radius:50%;transform:translate(-50%,-50%)}input,textarea,select{width:100%;box-sizing:border-box;background:#0d1117;color:#fff;border:1px solid #364154;border-radius:8px;padding:7px}button{background:#2d7dff;color:#fff;border:0;border-radius:8px;padding:8px;margin:4px;font-weight:700}.danger{background:#b91c1c}.good{background:#16a34a}pre{background:#090d13;border:1px solid #263044;border-radius:8px;padding:8px;white-space:pre-wrap;max-height:260px;overflow:auto}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}label{font-size:12px;color:#aebbd0}.row{display:flex;gap:8px;flex-wrap:wrap;margin:6px 0}.row button{flex:1;min-width:110px}.live-grid{display:grid;grid-template-columns:1fr;gap:8px}.live-card{background:#0b1018;border:1px solid #33415c;border-radius:10px;padding:10px}.live-card h3{margin:0 0 7px;color:#7dd3fc;font-size:15px}.angles{display:grid;grid-template-columns:repeat(2,1fr);gap:8px}.value{font-size:23px;font-weight:800;color:#facc15}.muted{font-size:12px;color:#93a4bd}.ok{color:#4ade80}.warn{color:#fb923c}.raw{max-height:155px;margin:0;font-size:12px}.cam-table{width:100%;border-collapse:collapse;font-size:12px}.cam-table th,.cam-table td{border:1px solid #303849;padding:5px;text-align:center}.cam-table th{color:#a9bad2;background:#111827}.cam-table input{min-width:64px;padding:6px}.cam-table td:first-child{font-weight:800;color:#7dd3fc;white-space:nowrap}
</style></head><body><div class="wrap"><div class="panel"><h2>彩色相机点击 RTK 标定</h2><div id="box"><img id="view" src="/mjpeg"><div class="overlay" id="ov"></div><div class="line v"></div><div class="line h"></div><div class="mark" id="mk" style="display:none"></div></div><button onclick="fitNow()">拟合安装方位角/俯仰角</button><button class="good" onclick="applyFit()">应用安装角</button><button onclick="copyYaml()">复制YAML</button><button onclick="exportSamples()">导出全部样本</button><button class="danger" onclick="clearSamples()">清空点</button><div style="margin-top:8px"><b>全部相机曝光：</b><button class="good" onclick="setAllExposure(2)">连续自动曝光</button><button onclick="setAllExposure(1)">单次自动曝光</button><button class="danger" onclick="setAllExposure(0)">关闭自动曝光</button></div><div class="muted">每台相机至少 6 点，建议 9–15 点，必须覆盖中心、左右、上下和四角。只拟合安装方位角 yaw 和俯仰角 elevation；内参与畸变系数使用右侧选择的 JSON 并保持固定，roll 保持手工设置。</div><div id="actionMsg" class="live-card muted">按钮操作结果会显示在这里</div><h2>最近一次点击完整结果</h2><pre id="click">等待点击...</pre></div><div class="panel">
<div class="panel"><h2>YOLO 检测与 MQTT 上报</h2><div class="row">
<button id="detBtn" class="danger" onclick="toggleDet()">开启检测</button>
<button id="mqtBtn" class="danger" onclick="toggleMqtt()">开启MQTT上报</button>
</div><div class="grid"><div><label>YOLO 模型</label><select id="detModel"></select></div><div><label>置信度阈值</label><input id="detConf" type="number" min="0.001" max="1" step="0.01"></div><div><label>imgsz</label><input id="detImgsz" type="number" step="32"></div><div><label>检测宽</label><input id="detW" type="number" step="64"></div><div><label>检测高</label><input id="detH" type="number" step="64"></div><div><label>MQTT topic</label><input id="detTopic"></div><div><label>device_id</label><input id="detDevice"></div></div>
<button class="good" onclick="saveDetCfg()">应用检测设置</button><button class="good" onclick="refreshModels()">刷新模型列表</button>
<div id="detMsg" class="live-card muted">检测状态显示在这里</div><h2>实时角度对比</h2><div class="live-grid">
<div class="live-card"><h3>1. MQTT 原始结果</h3><div id="mqttMeta" class="muted">等待 MQTT...</div><pre id="mqttRaw" class="raw">尚未收到报文</pre></div>
<div class="live-card"><h3>2. RTK → ENU 转换结果（真实角度）</h3><div class="angles"><div><div class="muted">方位角 Azimuth</div><div id="trueAz" class="value">--°</div></div><div><div class="muted">俯仰角 Elevation</div><div id="trueEl" class="value">--°</div></div></div><div id="rtkInfo" class="muted"></div></div>
<div class="live-card"><h3>3. 鼠标点击 → 相机模型结果</h3><div class="angles"><div><div class="muted">方位角 Azimuth</div><div id="clickAz" class="value">--°</div></div><div><div class="muted">俯仰角 Elevation</div><div id="clickEl" class="value">--°</div></div></div><div id="clickInfo" class="muted">请在画面中的无人机位置单击</div><div id="errors" class="warn"></div></div>
<h2>镜头内参选择</h2><div class="grid"><div><label>相机</label><select id="intrCam"></select></div><div style="grid-column:span 2"><label>内参 JSON 文件</label><select id="intrFile"></select></div></div><div><button class="good" onclick="applyIntrinsics()">应用到所选相机</button><button onclick="loadIntrinsicsPicker()">刷新内参列表</button></div><div id="intrMsg" class="live-card muted">等待选择内参文件</div>
</div><h2>指南针测量的中心方位角</h2><div class="grid"><div><label>CAM_121（°）</label><input id="yaw121" type="number" min="0" max="360" step="0.01"></div><div><label>CAM_122（°）</label><input id="yaw122" type="number" min="0" max="360" step="0.01"></div><div><label>CAM_123（°）</label><input id="yaw123" type="number" min="0" max="360" step="0.01"></div></div><button class="good" onclick="saveCompassYaw()">应用三个方位角</button><div class="muted">约定：正北 0°，正东 90°，正南 180°，正西 270°。</div><h2>相机标定参数</h2><div style="overflow-x:auto"><table class="cam-table"><thead><tr><th>相机</th><th>方位角°</th><th>俯仰角°</th><th>旋转角°</th><th>水平FOV°</th><th>垂直FOV°</th></tr></thead><tbody><tr><td>CAM_121</td><td><input id="p121_yaw" type="number" step="0.01"></td><td><input id="p121_el" type="number" step="0.01"></td><td><input id="p121_roll" type="number" step="0.01"></td><td><input id="p121_fh" type="number" step="0.01"></td><td><input id="p121_fv" type="number" step="0.01"></td></tr><tr><td>CAM_122</td><td><input id="p122_yaw" type="number" step="0.01"></td><td><input id="p122_el" type="number" step="0.01"></td><td><input id="p122_roll" type="number" step="0.01"></td><td><input id="p122_fh" type="number" step="0.01"></td><td><input id="p122_fv" type="number" step="0.01"></td></tr><tr><td>CAM_123</td><td><input id="p123_yaw" type="number" step="0.01"></td><td><input id="p123_el" type="number" step="0.01"></td><td><input id="p123_roll" type="number" step="0.01"></td><td><input id="p123_fh" type="number" step="0.01"></td><td><input id="p123_fv" type="number" step="0.01"></td></tr></tbody></table></div><button class="good" onclick="saveCamParams()">应用相机参数</button><div class="muted">应用后立即用于点击角度计算；不会改变相机曝光、增益等采集参数。</div><h2>设备位置</h2><div class="grid"><div><label>lat</label><input id="lat"></div><div><label>lon</label><input id="lon"></div><div><label>alt</label><input id="alt"></div></div><button onclick="saveCfg()">保存参数</button><h2>相机参数 JSON（高级）</h2><textarea id="cams" style="height:150px"></textarea><h2>运行状态</h2><pre id="status"></pre><h2>拟合</h2><pre id="fit"></pre><h2>YAML</h2><textarea id="yaml" style="height:180px"></textarea></div></div><script>
const $=id=>document.getElementById(id);let configLoaded=false;
async function api(p,o){let r=await fetch(p,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(o||{})});let d=await r.json();if(!r.ok)throw new Error(d.error||JSON.stringify(d));return d}
function deg(v){return Number.isFinite(Number(v))?Number(v).toFixed(3)+'°':'--°'}
function action(msg,good=true){$('actionMsg').textContent=msg;$('actionMsg').className='live-card '+(good?'ok':'warn')}
let intrinsicsFiles=[];let intrinsicsCams={};
function showIntrinsicsCurrent(){let cid=$('intrCam').value,c=intrinsicsCams[cid]||{};$('intrMsg').textContent=`${cid||'未选相机'} 当前内参：${c.intrinsics_source||'仅使用 FOV 估算'}`}
async function loadIntrinsicsPicker(){try{let d=await(await fetch('/api/intrinsics')).json();intrinsicsFiles=d.files||[];intrinsicsCams=d.cameras||{};let cam=$('intrCam'),oldCam=cam.value;cam.innerHTML='';for(let cid of Object.keys(intrinsicsCams).sort()){let o=document.createElement('option');o.value=cid;o.textContent=cid;cam.appendChild(o)}if(oldCam&&intrinsicsCams[oldCam])cam.value=oldCam;let file=$('intrFile'),oldFile=file.value;file.innerHTML='';for(let item of intrinsicsFiles){let o=document.createElement('option');o.value=item.path;o.textContent=item.label+(item.rms==null?'':` | RMS ${Number(item.rms).toFixed(3)}px`);file.appendChild(o)}if(oldFile&&intrinsicsFiles.some(x=>x.path===oldFile))file.value=oldFile;cam.onchange=showIntrinsicsCurrent;showIntrinsicsCurrent()}catch(e){$('intrMsg').textContent='内参列表读取失败：'+e.message}}
async function applyIntrinsics(){try{let d=await api('/api/intrinsics/apply',{camera_id:$('intrCam').value,path:$('intrFile').value});configLoaded=false;await load();await loadIntrinsicsPicker();action(`${d.camera_id} 已应用内参：${d.intrinsics_source}`)}catch(e){action('内参应用失败：'+e.message,false)}}
function fillCamParams(cams){for(let id of ['121','122','123']){let c=cams['CAM_'+id];if(!c)continue;$('p'+id+'_yaw').value=c.yaw;$('p'+id+'_el').value=c.elevation;$('p'+id+'_roll').value=c.roll??0;$('p'+id+'_fh').value=c.fov_h;$('p'+id+'_fv').value=c.fov_v}}
async function load(){let d=await (await fetch('/api/status')).json();if(!configLoaded){$('lat').value=d.base.lat;$('lon').value=d.base.lon;$('alt').value=d.base.alt;$('yaw121').value=d.cam_cfg.CAM_121?.yaw??'';$('yaw122').value=d.cam_cfg.CAM_122?.yaw??'';$('yaw123').value=d.cam_cfg.CAM_123?.yaw??'';fillCamParams(d.cam_cfg);$('cams').value=JSON.stringify(d.cam_cfg,null,2);configLoaded=true}$('status').textContent=JSON.stringify({mqtt:d.mqtt_status,samples:d.sample_count},null,2);$('yaml').value=d.yaml||'';if(d.last_fit)$('fit').textContent=JSON.stringify(d.last_fit,null,2);$('mqttMeta').textContent=d.latest_mqtt_meta?`${d.latest_mqtt_meta.topic} | ${d.latest_mqtt_meta.bytes} bytes | AGE ${d.latest_mqtt_meta.age_ms} ms`:d.mqtt_status;$('mqttRaw').textContent=d.latest_mqtt_raw?JSON.stringify(d.latest_mqtt_raw,null,2):'尚未收到报文';let r=d.latest_rtk;if(r){$('trueAz').textContent=deg(r.azimuth);$('trueEl').textContent=deg(r.elevation);$('rtkInfo').textContent=`lat ${r.lat} | lon ${r.lon} | alt ${r.alt} m | AGE ${r.age_ms} ms`}else{$('trueAz').textContent='--°';$('trueEl').textContent='--°';$('rtkInfo').textContent='等待可解析的 RTK 坐标'}let c=d.latest_click;if(c){$('clickAz').textContent=deg(c.pred_az);$('clickEl').textContent=deg(c.pred_el);$('clickInfo').textContent=`${c.camera_id} | pixel (${Number(c.u).toFixed(1)}, ${Number(c.v).toFixed(1)}) | ${new Date(c.time_ms).toLocaleTimeString()}`;$('errors').textContent=`与点击时 RTK 对比：方位误差 ${Number(c.az_error).toFixed(3)}°，俯仰误差 ${Number(c.el_error).toFixed(3)}°`;$('click').textContent=JSON.stringify(c,null,2)}}
async function saveCfg(){await api('/api/config',{base:{lat:Number($('lat').value),lon:Number($('lon').value),alt:Number($('alt').value)},cam_cfg:JSON.parse($('cams').value)});await load()}
async function saveCompassYaw(){try{let cams=JSON.parse($('cams').value);for(let id of ['121','122','123']){let value=Number($('yaw'+id).value);if(!Number.isFinite(value)||value<0||value>=360)throw new Error(`CAM_${id} 必须输入 0（含）到 360（不含）之间的方位角`);if(!cams['CAM_'+id])throw new Error(`缺少 CAM_${id} 参数`);cams['CAM_'+id].yaw=value}$('cams').value=JSON.stringify(cams,null,2);await api('/api/config',{cam_cfg:cams});action(`三个指南针方位角已应用：CAM_121=${cams.CAM_121.yaw}°，CAM_122=${cams.CAM_122.yaw}°，CAM_123=${cams.CAM_123.yaw}°`);await load()}catch(e){action('方位角应用失败：'+e.message,false)}}
async function saveCamParams(){try{let cams=JSON.parse($('cams').value);for(let id of ['121','122','123']){let cid='CAM_'+id,c=cams[cid];if(!c)throw new Error(`缺少 ${cid} 参数`);let yaw=Number($('p'+id+'_yaw').value),el=Number($('p'+id+'_el').value),roll=Number($('p'+id+'_roll').value),fh=Number($('p'+id+'_fh').value),fv=Number($('p'+id+'_fv').value);if(!Number.isFinite(yaw)||yaw<0||yaw>=360)throw new Error(`${cid} 方位角应为 0≤yaw<360`);if(!Number.isFinite(el)||el<-90||el>90)throw new Error(`${cid} 俯仰角应为 -90～90`);if(!Number.isFinite(roll))throw new Error(`${cid} 旋转角无效`);if(!Number.isFinite(fh)||fh<=0||fh>=180||!Number.isFinite(fv)||fv<=0||fv>=180)throw new Error(`${cid} 视场角应为 0～180`);let fx=2048/(2*Math.tan(fh*Math.PI/360)),fy=1500/(2*Math.tan(fv*Math.PI/360));Object.assign(c,{yaw,elevation:el,roll,fov_h:fh,fov_v:fv,fx,fy});if(!Number.isFinite(Number(c.cx)))c.cx=1024;if(!Number.isFinite(Number(c.cy)))c.cy=750}$('cams').value=JSON.stringify(cams,null,2);$('yaw121').value=cams.CAM_121.yaw;$('yaw122').value=cams.CAM_122.yaw;$('yaw123').value=cams.CAM_123.yaw;await api('/api/config',{cam_cfg:cams});action('三台相机标定参数已应用，后续点击立即使用新参数。');await load()}catch(e){action('相机参数应用失败：'+e.message,false)}}
async function setAllExposure(mode){try{let d=await api('/api/exposure_all',{mode});let names=d.results.map(x=>x.camera).join('、');action(`${names} 已${mode===2?'开启连续自动曝光':mode===1?'执行单次自动曝光':'关闭自动曝光'}`)}catch(e){action('自动曝光设置失败：'+e.message,false)}}
$('ov').onclick=async e=>{try{await saveCfg();let r=$('ov').getBoundingClientRect();let x=(e.clientX-r.left)/r.width*1280;let y=(e.clientY-r.top)/r.height*960;$('mk').style.display='block';$('mk').style.left=(e.clientX-r.left)+'px';$('mk').style.top=(e.clientY-r.top)+'px';let d=await api('/api/click',{canvas_x:x,canvas_y:y});$('click').textContent=JSON.stringify(d,null,2);await load()}catch(err){alert(err.message)}};
async function fitNow(){try{action('正在拟合…');let d=await api('/api/fit',{});$('fit').textContent=JSON.stringify(d,null,2);$('yaml').value=d.yaml||'';action(`拟合完成：${d.sample_count} 个点，平均误差 ${d.mean_error_deg}°，最大误差 ${d.max_error_deg}°`)}catch(e){action('拟合失败：'+e.message,false)}}
async function applyFit(){try{await api('/api/apply_fit',{});configLoaded=false;await load();action('安装方位角和俯仰角已应用；后续点击立即使用，重启后仍保留。')}catch(e){action('应用失败：'+e.message,false)}}
async function clearSamples(){if(!confirm('确定清空全部点击样本？此操作不能撤销。'))return;try{await api('/api/clear',{});$('click').textContent='等待点击...';$('clickAz').textContent='--°';$('clickEl').textContent='--°';$('clickInfo').textContent='请在画面中的无人机位置单击';$('errors').textContent='';$('fit').textContent='';$('mk').style.display='none';await load();action('点击样本和拟合结果已清空。')}catch(e){action('清空失败：'+e.message,false)}}
async function copyYaml(){let text=$('yaml').value;try{if(navigator.clipboard&&window.isSecureContext){await navigator.clipboard.writeText(text)}else{$('yaml').focus();$('yaml').select();if(!document.execCommand('copy'))throw new Error('浏览器拒绝复制')}action('YAML 已复制到剪贴板。')}catch(e){action('自动复制失败，请在右侧 YAML 文本框中按 Ctrl+C：'+e.message,false)}}load();loadIntrinsicsPicker();setInterval(load,500)
function detMsg(msg,good=true){$('detMsg').textContent=msg;$('detMsg').className='live-card '+(good?'ok':'warn')}
async function refreshModels(){try{let d=await(await fetch('/api/models')).json();let sel=$('detModel');sel.innerHTML='';for(let m of d.models){let o=document.createElement('option');o.value=m;o.textContent=m.split('/').pop();if(m===d.current)o.selected=true;sel.appendChild(o)}detMsg('模型列表已刷新')}catch(e){detMsg('刷新模型失败：'+e.message,false)}}
function fillDetCfg(c){$('detConf').value=c.conf;$('detImgsz').value=c.imgsz;$('detW').value=c.det_w;$('detH').value=c.det_h;$('detTopic').value=c.mqtt_topic;$('detDevice').value=c.device_id;$('detBtn').textContent=c.enabled?'关闭检测':'开启检测';$('detBtn').className=c.enabled?'good':'danger';$('mqtBtn').textContent=c.mqtt_enabled?'关闭MQTT上报':'开启MQTT上报';$('mqtBtn').className=c.mqtt_enabled?'good':'danger'}
async function detLoad(){try{let d=await(await fetch('/api/det_status')).json();fillDetCfg(d.cfg);let st=`检测: ${d.status} | 推理 ${Number(d.fps).toFixed(1)} FPS | MQTT: ${d.mqtt_status}`;if(d.error)st+=' | 错误: '+d.error;let last=Object.entries(d.latest);if(last.length)st+=' | 最近: '+last.map(([ip,v])=>`${v.camera}×${v.count}`).join(' ');detMsg(st,d.status==='running'||d.status==='model loaded'||!d.error)}catch(e){detMsg('检测状态获取失败：'+e.message,false)}}
async function toggleDet(){try{let d=await(await fetch('/api/det_status')).json();await api('/api/det_config',{enabled:!d.cfg.enabled});detMsg('检测已'+(d.cfg.enabled?'关闭':'开启，正在加载模型...'));await refreshModels();await detLoad()}catch(e){detMsg('操作失败：'+e.message,false)}}
async function toggleMqtt(){try{let d=await(await fetch('/api/det_status')).json();await api('/api/det_config',{mqtt_enabled:!d.cfg.mqtt_enabled});await detLoad()}catch(e){detMsg('操作失败：'+e.message,false)}}
async function saveDetCfg(){try{let m=$('detModel').value;if(!m){detMsg('请先选择模型',false);return}await api('/api/det_config',{model:m,conf:Number($('detConf').value),imgsz:Number($('detImgsz').value),det_w:Number($('detW').value),det_h:Number($('detH').value),mqtt_topic:$('detTopic').value,device_id:$('detDevice').value});detMsg('检测设置已应用');await detLoad()}catch(e){detMsg('应用失败：'+e.message,false)}}
refreshModels();detLoad();setInterval(detLoad,1000)

function exportSamples(){action('正在导出全部点击样本…');window.location.href='/api/samples/export';setTimeout(()=>action('样本导出请求已发送，请查看浏览器下载目录。'),500)}
</script></body></html>'''

class Handler(BaseHTTPRequestHandler):
    def send_json(self,code,obj):
        data=json.dumps(obj,ensure_ascii=False,default=lambda o: float(o) if isinstance(o,np.floating) else str(o)).encode('utf-8')
        self.send_response(code); self.send_header('Content-Type','application/json; charset=utf-8'); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
    def send_text(self,code,text,ctype='text/html; charset=utf-8'):
        data=text.encode('utf-8'); self.send_response(code); self.send_header('Content-Type',ctype); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
    def send_download_json(self,obj):
        data=json.dumps(obj,ensure_ascii=False,indent=2,default=lambda o: float(o) if isinstance(o,np.floating) else str(o)).encode('utf-8')
        filename=f'color_click_samples_{time.strftime("%Y%m%d_%H%M%S")}.json'
        self.send_response(200); self.send_header('Content-Type','application/json; charset=utf-8'); self.send_header('Content-Disposition',f'attachment; filename="{filename}"'); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        path=urlparse(self.path).path
        if path in ('/','/index.html'): return self.send_text(200,HTML)
        if path=='/api/status': return self.send_json(200,self.status())
        if path=='/api/intrinsics':
            with STATE.lock: cameras=json.loads(json.dumps(STATE.cam_cfg))
            return self.send_json(200,{'files':list_intrinsics_files(),'cameras':cameras})
        if path=='/api/models':
            models=list_models()
            with STATE.lock: cur=STATE.det_cfg_defaults.get('model','')
            return self.send_json(200,{'models':models,'current':cur})
        if path=='/api/det_status':
            return self.send_json(200,self.det_status())
        if path=='/api/samples':
            with STATE.lock: samples=list(STATE.samples)
            return self.send_json(200,{'count':len(samples),'samples':samples})
        if path=='/api/samples/export':
            with STATE.lock:
                export={'exported_at_ms':int(time.time()*1000),'base':dict(STATE.base),'cam_cfg':json.loads(json.dumps(STATE.cam_cfg)),'sample_count':len(STATE.samples),'samples':list(STATE.samples),'last_fit':STATE.last_fit}
            return self.send_download_json(export)
        if path=='/mjpeg': return self.mjpeg()
        return self.send_text(404,'not found','text/plain')
    def read_json(self):
        n=int(self.headers.get('Content-Length','0')); return json.loads(self.rfile.read(n).decode('utf-8') or '{}')
    def do_POST(self):
        try:
            path=urlparse(self.path).path; b=self.read_json()
            if path=='/api/config': return self.handle_config(b)
            if path=='/api/intrinsics/apply': return self.send_json(200,apply_intrinsics_file(str(b.get('camera_id','')),str(b.get('path',''))))
            if path=='/api/exposure_all': return self.handle_exposure_all(b)
            if path=='/api/click': return self.handle_click(b)
            if path=='/api/fit': return self.send_json(200,fit_samples())
            if path=='/api/apply_fit': return self.apply_fit()
            if path=='/api/clear':
                with STATE.lock: STATE.samples.clear(); STATE.last_fit=None; STATE.latest_click=None
                if os.path.exists(SAMPLE_FILE): os.remove(SAMPLE_FILE)
                return self.send_json(200,{'ok':True})
            if path=='/api/det_config': return self.handle_det_config(b)
            self.send_json(404,{'error':'not found'})
        except Exception as e: self.send_json(400,{'error':str(e)})
    def det_status(self):
        with STATE.lock:
            det=dict(STATE.det_cfg_defaults); status=STATE.det_status; error=STATE.det_error; fps=STATE.det_fps
            latest={ip:{'ts':v[0],'camera':v[1],'count':len(v[2]),'detections':v[2]} for ip,v in STATE.latest_det.items()}
            mqtt_status=STATE.mqtt_status
        return {'cfg':det,'status':status,'error':error,'fps':fps,'latest':latest,'mqtt_status':mqtt_status}
    def handle_det_config(self,b):
        with STATE.lock:
            for k in ('enabled','model','conf','imgsz','det_w','det_h','mqtt_enabled','mqtt_topic','device_id'):
                if k in b:
                    if k=='enabled' or k=='mqtt_enabled': STATE.det_cfg_defaults[k]=bool(b[k])
                    elif k in ('conf',): STATE.det_cfg_defaults[k]=float(b[k])
                    elif k in ('imgsz','det_w','det_h'): STATE.det_cfg_defaults[k]=int(b[k])
                    else: STATE.det_cfg_defaults[k]=str(b[k])
        save_runtime_config()
        self.send_json(200,{'ok':True})
    def status(self):
        ray,rtk=current_true_ray()
        if rtk: rtk['age_ms']=int(time.time()*1000)-int(rtk.get('recv_ms',int(time.time()*1000)))
        with STATE.lock:
            mqtt_meta=dict(STATE.latest_mqtt_meta) if STATE.latest_mqtt_meta else None
            if mqtt_meta: mqtt_meta['age_ms']=int(time.time()*1000)-int(mqtt_meta.get('recv_ms',int(time.time()*1000)))
            yaml=['color_calibration:','  cameras:']
            for cid,c in sorted(STATE.cam_cfg.items()):
                fx=float(c.get('fx') or f_from_fov(STATE.src_w,float(c.get('fov_h',60.98))))
                fy=float(c.get('fy') or f_from_fov(STATE.src_h,float(c.get('fov_v',46.66))))
                yaml.append(f'    "{cid}": {{yaw: {c["yaw"]:.4f}, elevation: {c["elevation"]:.4f}, roll: {c.get("roll",0):.2f}, fx: {fx:.3f}, fy: {fy:.3f}, cx: {c.get("cx",STATE.src_w/2):.3f}, cy: {c.get("cy",STATE.src_h/2):.3f}, fov_h: {c.get("fov_h",60.98):.4f}, fov_v: {c.get("fov_v",46.66):.4f}}}')
            return {'base':STATE.base,'cam_cfg':STATE.cam_cfg,'mqtt_status':STATE.mqtt_status,
                    'latest_mqtt_raw':STATE.latest_mqtt_raw,'latest_mqtt_meta':mqtt_meta,
                    'latest_rtk':rtk,'latest_click':STATE.latest_click,'sample_count':len(STATE.samples),
                    'last_fit':STATE.last_fit,'yaml':'\n'.join(yaml)}
    def handle_config(self,b):
        with STATE.lock:
            if 'base' in b: STATE.base.update({k:float(v) for k,v in b['base'].items()})
            if 'cam_cfg' in b: STATE.cam_cfg=b['cam_cfg']
        save_runtime_config()
        self.send_json(200,{'ok':True})
    def handle_exposure_all(self,b):
        mode=int(b.get('mode',2))
        if mode not in (0,1,2): raise ValueError('自动曝光模式只能是 0、1、2')
        if not STATE.cameras: raise RuntimeError('当前没有已打开的相机')
        results=[]; errors=[]
        for cam in STATE.cameras:
            try:
                cam.set_auto_exposure(mode)
                results.append({'camera':cam.cam_id,'ip':cam.ip,'mode':mode,'ok':True})
            except Exception as exc:
                errors.append(str(exc))
        if errors: raise RuntimeError('；'.join(errors))
        self.send_json(200,{'ok':True,'mode':mode,'results':results})
    def handle_click(self,b):
        x=float(b['canvas_x']); y=float(b['canvas_y']); col=int(x//STATE.cell_w); row=int(y//STATE.cell_h); idx=row*STATE.grid_cols+col
        if idx>=len(STATE.display_order): raise ValueError('点击在空白区域')
        ip=STATE.display_order[idx]
        cam=next((item for item in STATE.cameras if item.ip==ip),None)
        cid=(cam.cam_id if cam else next((k for k,v in STATE.cam_cfg.items() if v.get('ip')==ip),None))
        if not cid or cid not in STATE.cam_cfg: raise ValueError(f'找不到 {ip} 对应的相机标定参数')
        lx=x-col*STATE.cell_w; ly=y-row*STATE.cell_h
        with STATE.lock: cfg=dict(STATE.cam_cfg[cid]); src_w=STATE.src_w; src_h=STATE.src_h
        u=lx/STATE.cell_w*src_w; v=ly/STATE.cell_h*src_h
        if cid in STATE.rotate_ccw90:
            # Display image is rotated CCW from source. Convert display-local back to source coordinates.
            u_src=ly/STATE.cell_h*src_w
            v_src=(1.0-lx/STATE.cell_w)*src_h
            u,v=u_src,v_src
        pred=ray_from_image(u,v,cfg,src_w,src_h); paz,pel=az_el_from_ray(pred); true,rtk=current_true_ray()
        if true is None: raise ValueError('还没有收到 RTK MQTT')
        taz,tel=rtk['azimuth'],rtk['elevation']; sample={'time_ms':int(time.time()*1000),'camera_id':cid,'u':u,'v':v,'pred_az':paz,'pred_el':pel,'true_az':taz,'true_el':tel,'az_error':wrap180(taz-paz),'el_error':tel-pel,'true_ray':true.tolist(),'rtk':rtk}
        public_sample={k:(round(v,4) if isinstance(v,float) else v) for k,v in sample.items() if k!='true_ray'}
        with STATE.lock: STATE.samples.append(sample); STATE.latest_click=public_sample
        append_sample(sample)
        self.send_json(200,public_sample)
    def apply_fit(self):
        with STATE.lock:
            if not STATE.last_fit: raise ValueError('还没有拟合结果')
            for cid,c in STATE.last_fit['fitted'].items():
                if cid in STATE.cam_cfg:
                    for key in ('yaw','elevation','fx','fy','cx','cy','fov_h','fov_v'):
                        if key in c: STATE.cam_cfg[cid][key]=float(c[key])
        save_runtime_config()
        self.send_json(200,{'ok':True})
    def mjpeg(self):
        self.send_response(200); self.send_header('Content-Type','multipart/x-mixed-replace; boundary=frame'); self.end_headers()
        while STATE.running:
            with STATE.lock: jpg=STATE.jpeg
            if jpg:
                try:
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(jpg)).encode()+b'\r\n\r\n'+jpg+b'\r\n')
                except (BrokenPipeError,ConnectionResetError):
                    break
            time.sleep(0.08)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--host',default='0.0.0.0'); ap.add_argument('--port',type=int,default=8894); ap.add_argument('--camera-ips',default='192.168.1.121,192.168.1.122,192.168.1.123'); ap.add_argument('--mqtt-host',default='106.52.252.194'); ap.add_argument('--mqtt-port',type=int,default=1883); ap.add_argument('--mqtt-topic',default='detection/rtk1')
    args=ap.parse_args(); STATE.target_ips=[x.strip() for x in args.camera_ips.split(',') if x.strip()]; STATE.display_order=[ip for ip in STATE.display_order if ip in STATE.target_ips] or list(STATE.target_ips)
    STATE.mqtt_host=args.mqtt_host; STATE.mqtt_port=args.mqtt_port
    start_mqtt(args.mqtt_host,args.mqtt_port,args.mqtt_topic)
    STATE.cameras=scan_cameras()
    for cam in STATE.cameras: threading.Thread(target=camera_worker,args=(cam,),daemon=True).start()
    threading.Thread(target=canvas_worker,daemon=True).start()
    threading.Thread(target=detection_worker,daemon=True).start()
    print(f'Color camera click calibration UI: http://192.168.137.149:{args.port}/',flush=True)
    try: ThreadingHTTPServer((args.host,args.port),Handler).serve_forever()
    finally:
        STATE.running=False
        for c in STATE.cameras: c.close()
if __name__=='__main__': main()
