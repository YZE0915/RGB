import sys
import threading
import time
import cv2
import numpy as np
import torch
import os
import subprocess
import shutil
from queue import Queue, Empty
from ctypes import *
from ultralytics import YOLO
import yaml
import json
import socket
import math
import webbrowser
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
import tkinter as tk
from tkinter import ttk
from tkinter import font as tkfont
from PIL import Image, ImageTk
try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None
try:
    from zmq_detection_bridge import ZmqDetectionBridge
except ImportError:
    ZmqDetectionBridge = None
from rtk_calibration import (CalibrationManager, extract_rtk_points,
                             pixel_to_world_ray, ray_to_angles)
from fixed_background_suppression import FixedBackgroundSuppressor
from mqtt_text_logger import MqttTextLogger

APP_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_MVIMPORT = os.path.join(APP_DIR, 'MvImport')

def configure_linux_mvs_sdk():
    """Use the bundled Python wrapper with an installed Linux Hikrobot MVS SDK."""
    if os.name == 'nt':
        raise RuntimeError('This Linux package is intended for Ubuntu 22.04, not Windows')
    required_modules = (
        'MvCameraControl_class.py', 'CameraParams_header.py',
        'CameraParams_const.py', 'PixelType_header.py', 'MvErrorDefine_const.py',
    )
    missing = [name for name in required_modules if not os.path.isfile(os.path.join(LOCAL_MVIMPORT, name))]
    if missing:
        raise RuntimeError(f'Project MvImport SDK is incomplete: {", ".join(missing)}')
    sys.path.insert(0, LOCAL_MVIMPORT)

    lib_candidates = []
    configured_runtime = os.getenv('MVCAM_COMMON_RUNENV', '').strip()
    if configured_runtime:
        lib_candidates.append(configured_runtime)
    lib_candidates.extend([
        '/opt/MVS/lib/aarch64',
        '/opt/MVS/lib/64',
        '/opt/MVS/lib',
        '/usr/local/MVS/lib/64',
        '/usr/local/MVS/lib',
    ])
    sdk_lib_dir = next(
        (path for path in lib_candidates
         if os.path.isfile(os.path.join(path, 'libMvCameraControl.so'))
         or os.path.isfile(os.path.join(path, 'libMvCameraControl.so.5.0.0'))),
        None,
    )
    if sdk_lib_dir is None:
        raise RuntimeError(
            'libMvCameraControl.so was not found. Install the Hikrobot MVS Linux SDK '
            'and start this program through run_color_linux.sh so LD_LIBRARY_PATH is set.'
        )
    # The vendor wrapper appends the architecture directory itself (for example
    # /64/libMvCameraControl.so), so it expects the parent `lib` directory here.
    sdk_lib_root = os.path.dirname(sdk_lib_dir) if os.path.basename(sdk_lib_dir) in ('32', '64', 'aarch64', 'arm-none', 'armhf') else sdk_lib_dir
    os.environ['MVCAM_COMMON_RUNENV'] = sdk_lib_root
    print(f'[SDK] Python wrapper: {LOCAL_MVIMPORT}')
    print(f'[SDK] Linux runtime: {sdk_lib_dir}')


configure_linux_mvs_sdk()

from MvCameraControl_class import *

CONFIG_PATH = os.path.join(APP_DIR, '0824_color_three_config.yaml')
with open(CONFIG_PATH, encoding='utf-8') as f:
    yaml_config = yaml.safe_load(f)


def cfg(section, default=None):
    value = yaml_config.get(section, default if default is not None else {})
    return value if value is not None else (default if default is not None else {})


MODEL_CONFIG = cfg('model')
DETECTION_CONFIG = cfg('detection')
CAMERA_CONFIG = cfg('camera_settings')
MQTT_CONFIG = cfg('mqtt')
ZMQ_CONFIG = cfg('zmq')
COMMUNICATION_CONFIG = cfg('communication')
COMMUNICATION_MODE = str(COMMUNICATION_CONFIG.get('mode', 'mqtt')).strip().lower()
if COMMUNICATION_MODE not in ('mqtt', 'zmq'):
    raise ValueError('communication.mode must be mqtt or zmq')
DEVICE_LOCATION = cfg('device_location')
DEBUG_CONFIG = cfg('debug')
CALIBRATION_CONFIG = cfg('calibration')

IDENTITY_CONFIG = cfg('camera_identity')
AUTO_FORCE_IP = bool(IDENTITY_CONFIG.get('auto_force_ip', True))
CAMERA_ROLES = IDENTITY_CONFIG.get('roles', [
    {'role': 'c1', 'name': 'front_camera', 'user_names': [], 'serial': '', 'ip': '192.168.1.121', 'azimuth_deg': 0.0, 'elevation_deg': 0.0},
    {'role': 'c2', 'name': 'rear_camera', 'user_names': [], 'serial': '', 'ip': '192.168.1.122', 'azimuth_deg': 180.0, 'elevation_deg': 0.0},
])
MIN_CAMERAS = 1
CONFIGURED_CAMERA_COUNT = int(IDENTITY_CONFIG.get('camera_count', 2))
if CONFIGURED_CAMERA_COUNT not in (1, 2, 3, 4):
    raise ValueError('camera_identity.camera_count must be 1, 2, 3, or 4')
MAX_CAMERAS = min(
    4,
    CONFIGURED_CAMERA_COUNT,
    int(IDENTITY_CONFIG.get('max_cameras', 4)),
    len(CAMERA_ROLES),
)
CAMERA_ROLES = CAMERA_ROLES[:MAX_CAMERAS]
if len({str(x.get('ip', '')) for x in CAMERA_ROLES}) != len(CAMERA_ROLES):
    raise ValueError('Camera roles must have different fixed IP addresses')
if len({str(x.get('camera_id', '')) for x in CAMERA_ROLES}) != len(CAMERA_ROLES) or any(not str(x.get('camera_id', '')).strip() for x in CAMERA_ROLES):
    raise ValueError('Each camera requires a unique, non-empty camera_id')
IDENTITY_MAP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 IDENTITY_CONFIG.get('mapping_file', 'camera_mapping.json'))
def app_path(value):
    value = os.path.expandvars(os.path.expanduser(str(value)))
    return value if os.path.isabs(value) else os.path.join(APP_DIR, value)


MODEL_PATH = app_path(MODEL_CONFIG.get('path', 'best_14000_0730.pt'))
# Hikvision/MVS pixel format values
PIXEL_BAYER_GR8 = 0x01080009
BAYER_CONVERT_CODES = {
    'COLOR_BAYER_RG2BGR': cv2.COLOR_BAYER_RG2BGR,
    'COLOR_BAYER_GR2BGR': cv2.COLOR_BAYER_GR2BGR,
    'COLOR_BAYER_GB2BGR': cv2.COLOR_BAYER_GB2BGR,
    'COLOR_BAYER_BG2BGR': cv2.COLOR_BAYER_BG2BGR,
    'COLOR_BAYER_RG2RGB': cv2.COLOR_BAYER_RG2RGB,
    'COLOR_BAYER_GR2RGB': cv2.COLOR_BAYER_GR2RGB,
    'COLOR_BAYER_GB2RGB': cv2.COLOR_BAYER_GB2RGB,
    'COLOR_BAYER_BG2RGB': cv2.COLOR_BAYER_BG2RGB,
}

LENS_FOV_PRESETS = {
    '12mm': {'model': 'MVL-KF1228M-12MPE', 'hfov_deg': 60.98, 'vfov_deg': 46.66,
             'dfov_deg': 72.26},
    # IMX304 + 16 mm lens: use the confirmed effective horizontal/vertical FOV.
    '16mm': {'model': '16mm', 'hfov_deg': 46.3, 'vfov_deg': 35.6,
             'dfov_deg': 56.266242},
    '50mm': {'model': 'MVL-KF5024M-25MP', 'hfov_deg': 16.09, 'vfov_deg': 11.82,
             'dfov_deg': 19.87},
}


def letterbox_dimensions(source_width, source_height, target_width, target_height):
    if source_width <= 0 or source_height <= 0:
        raise ValueError('Source frame dimensions must be positive')
    scale = min(float(target_width) / source_width, float(target_height) / source_height)
    resized_width = max(1, min(int(target_width), int(round(source_width * scale))))
    resized_height = max(1, min(int(target_height), int(round(source_height * scale))))
    pad_x = (int(target_width) - resized_width) // 2
    pad_y = (int(target_height) - resized_height) // 2
    return resized_width, resized_height, pad_x, pad_y, scale


def letterbox_frame(image, target_width, target_height, pad_value=0):
    """Downsample a complete camera frame without cropping or changing its aspect ratio."""
    source_height, source_width = image.shape[:2]
    resized_width, resized_height, pad_x, pad_y, scale = letterbox_dimensions(
        source_width, source_height, target_width, target_height)
    info = {
        'source_width': source_width,
        'source_height': source_height,
        'active_width': resized_width,
        'active_height': resized_height,
        'pad_x': pad_x,
        'pad_y': pad_y,
        'scale': scale,
    }
    # The normal 2048x1500 configuration already matches the detection canvas.
    # Avoid a no-op resize plus a full-frame allocation/copy on every camera.
    if (source_width == int(target_width) and source_height == int(target_height)
            and resized_width == source_width and resized_height == source_height
            and pad_x == 0 and pad_y == 0):
        return image, info
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    canvas = np.full(
        (int(target_height), int(target_width), image.shape[2]),
        int(pad_value),
        dtype=image.dtype,
    )
    canvas[pad_y:pad_y + resized_height, pad_x:pad_x + resized_width] = resized
    return canvas, info


def decode_ip(n):
    return '.'.join(str((int(n) >> shift) & 0xFF) for shift in (24, 16, 8, 0))


def encode_ip(value):
    parts = [int(x) for x in value.split('.')]
    if len(parts) != 4 or any(x < 0 or x > 255 for x in parts):
        raise ValueError(f'Invalid IPv4 address: {value}')
    return (parts[0] << 24) | (parts[1] << 16) | (parts[2] << 8) | parts[3]


def decode_c_string(value):
    return bytes(value).split(b'\0', 1)[0].decode(errors='ignore').strip()


class ColorCameraDevice:
    def __init__(self, st_device, cam_id, cam_ip, settings):
        self.handle = MvCamera()
        self.st_device = st_device
        self.cam_id = cam_id
        self.cam_ip = cam_ip
        self.settings = settings
        self.is_opened = False
        self.handle_created = False
        self.device_opened = False
        self.grabbing = False
        self.payload_size = 0
        self.data_buf = None
        self.width = 0
        self.height = 0
        self.current_exposure = 5000.0
        self.current_gain = 0.0
        self.control_lock = threading.Lock()

    def set_exposure_auto(self, mode):
        mode = int(mode)
        with self.control_lock:
            ret = self.handle.MV_CC_SetEnumValue('ExposureAuto', mode)
        if ret == 0:
            labels = {0: 'OFF', 1: 'ONCE', 2: 'CONTINUOUS'}
            print(f'[{self.cam_id}] ExposureAuto -> {labels.get(mode, mode)}')
        else:
            print(f'[{self.cam_id}] Set ExposureAuto={mode} failed ret={ret}')
        return ret

    def open(self):
        success = False
        try:
            ret = self.handle.MV_CC_CreateHandle(self.st_device)
            if ret != 0:
                print(f'[{self.cam_id}] MV_CC_CreateHandle failed, ret=0x{int(ret) & 0xffffffff:08x}')
                return False
            self.handle_created = True
            ret = self.handle.MV_CC_OpenDevice(MV_ACCESS_Control, 0)
            if ret != 0:
                code = int(ret) & 0xffffffff
                reason = '（相机正被其他程序或残留进程占用）' if code in (0x80000203, 0x80000204) else ''
                print(f'[{self.cam_id}] MV_CC_OpenDevice failed, ret=0x{code:08x}{reason}')
                return False
            self.device_opened = True

            # Use the largest packet size verified by the MVS SDK. At four
            # Bayer cameras, leaving every stream at small packets wastes a
            # large amount of CPU and Ethernet bandwidth.
            configured_packet_size = self.settings.get('gev_packet_size', 'auto')
            packet_size = 0
            if str(configured_packet_size).strip().lower() == 'auto':
                detected_packet_size = int(self.handle.MV_CC_GetOptimalPacketSize())
                if 576 <= detected_packet_size <= 16384:
                    packet_size = detected_packet_size
            else:
                packet_size = int(configured_packet_size)
            if packet_size:
                ret = self.handle.MV_CC_SetIntValue('GevSCPSPacketSize', packet_size)
                if ret == 0:
                    print(f'[{self.cam_id}] GevSCPSPacketSize={packet_size}')
                else:
                    print(f'[{self.cam_id}] Set GevSCPSPacketSize={packet_size} warning, ret={ret}')

            width = int(self.settings.get('width', 2048))
            height = int(self.settings.get('height', 1500))
            decimation_h = int(self.settings.get('decimation_horizontal', 2))
            decimation_v = int(self.settings.get('decimation_vertical', 2))
            # Width/Height alone are ROI nodes. Decimation reduces the complete
            # sensor instead, preserving the lens field of view while reducing
            # the GigE payload. Reset persisted ROI offsets before configuring it.
            for name in ('OffsetX', 'OffsetY'):
                ret = self.handle.MV_CC_SetIntValue(name, 0)
                if ret != 0:
                    print(f'[{self.cam_id}] Set {name}=0 warning, ret={ret}')

            # Make the current ROI small enough before increasing decimation;
            # otherwise some GenICam implementations reject the decimation node
            # because the previous Width/Height would exceed its new maximum.
            for name, value in [('Width', width), ('Height', height)]:
                ret = self.handle.MV_CC_SetIntValue(name, value)
                if ret != 0:
                    print(f'[{self.cam_id}] Prepare {name} failed, ret={ret}')
                    return False

            for name, value in (
                    ('DecimationHorizontal', decimation_h),
                    ('DecimationVertical', decimation_v)):
                ret = self.handle.MV_CC_SetIntValue(name, value)
                if ret != 0:
                    # Some camera XML files expose the same feature as Enum.
                    ret = self.handle.MV_CC_SetEnumValue(name, value)
                if ret != 0:
                    print(f'[{self.cam_id}] Set {name}={value} failed, ret={ret}')
                    return False

            for name, value in [('Width', width), ('Height', height)]:
                ret = self.handle.MV_CC_SetIntValue(name, value)
                if ret != 0:
                    print(f'[{self.cam_id}] Final Set {name} failed, ret={ret}')
                    return False

            actual_dimensions = {}
            for name in (
                    'Width', 'Height', 'OffsetX', 'OffsetY',
                    'DecimationHorizontal', 'DecimationVertical'):
                node = MVCC_INTVALUE()
                ret = self.handle.MV_CC_GetIntValue(name, node)
                if ret == 0:
                    actual_dimensions[name] = int(node.nCurValue)
                elif name.startswith('Decimation'):
                    enum_node = MVCC_ENUMVALUE()
                    ret = self.handle.MV_CC_GetEnumValue(name, enum_node)
                    if ret == 0:
                        actual_dimensions[name] = int(enum_node.nCurValue)
            actual_width = actual_dimensions.get('Width', width)
            actual_height = actual_dimensions.get('Height', height)
            if actual_width != width or actual_height != height:
                print(f'[{self.cam_id}] Decimated full-frame request was not applied: '
                      f'requested={width}x{height} actual={actual_width}x{actual_height}')
                return False
            actual_decimation_h = actual_dimensions.get('DecimationHorizontal', decimation_h)
            actual_decimation_v = actual_dimensions.get('DecimationVertical', decimation_v)
            if actual_decimation_h != decimation_h or actual_decimation_v != decimation_v:
                print(f'[{self.cam_id}] Decimation readback mismatch: '
                      f'requested={decimation_h}x{decimation_v} '
                      f'actual={actual_decimation_h}x{actual_decimation_v}')
                return False
            self.width = actual_width
            self.height = actual_height
            print(f'[{self.cam_id}] Full-FOV decimation={actual_decimation_h}x{actual_decimation_v} '
                  f'output={actual_width}x{actual_height} '
                  f'OffsetX={actual_dimensions.get("OffsetX", "?")} '
                  f'OffsetY={actual_dimensions.get("OffsetY", "?")}')

            pixel_format = int(self.settings.get('pixel_format', PIXEL_BAYER_GR8))
            ret = self.handle.MV_CC_SetEnumValue('PixelFormat', pixel_format)
            if ret != 0:
                print(f'[{self.cam_id}] Set PixelFormat failed, ret={ret}')

            ret = self.handle.MV_CC_SetEnumValue('TriggerMode', MV_TRIGGER_MODE_OFF)
            if ret != 0:
                print(f'[{self.cam_id}] Set TriggerMode failed, ret={ret}')

            ret = self.handle.MV_CC_SetBoolValue('AcquisitionFrameRateEnable', True)
            if ret != 0:
                print(f'[{self.cam_id}] Set AcquisitionFrameRateEnable failed, ret={ret}')
            ret = self.handle.MV_CC_SetFloatValue('AcquisitionFrameRate', float(self.settings.get('acquisition_fps', 9.0)))
            if ret != 0:
                print(f'[{self.cam_id}] Set AcquisitionFrameRate failed, ret={ret}')
            ret = self.handle.MV_CC_SetIntValue('GevSCPD', int(self.settings.get('gev_scpd', 3500)))
            if ret != 0:
                print(f'[{self.cam_id}] Set GevSCPD failed, ret={ret}')
            ret = self.handle.MV_CC_SetEnumValue('StreamBufferHandlingMode', int(self.settings.get('stream_buffer_handling_mode', 2)))
            if ret != 0:
                print(f'[{self.cam_id}] Set StreamBufferHandlingMode failed, ret={ret}')

            for exp_auto in self.settings.get('exposure_auto_modes', [2, 1]):
                ret = self.handle.MV_CC_SetEnumValue('ExposureAuto', exp_auto)
                print(f'[{self.cam_id}] Set ExposureAuto={exp_auto} ret={ret}')
                if ret == 0:
                    break
            exposure_upper = float(self.settings.get('auto_exposure_upper_us', 8000.0))
            upper_set = False
            for node_name in ('AutoExposureTimeUpperLimit', 'AutoExposureTimeUpper'):
                ret = self.handle.MV_CC_SetFloatValue(node_name, exposure_upper)
                if ret == 0:
                    print(f'[{self.cam_id}] Set {node_name}={exposure_upper:.0f}us ret=0')
                    upper_set = True
                    break
            if not upper_set:
                print(f'[{self.cam_id}] Auto exposure upper limit is not supported; requested={exposure_upper:.0f}us')
            for gain_auto in self.settings.get('gain_auto_modes', [2, 1]):
                ret = self.handle.MV_CC_SetEnumValue('GainAuto', gain_auto)
                print(f'[{self.cam_id}] Set GainAuto={gain_auto} ret={ret}')
                if ret == 0:
                    break
            ret = self.handle.MV_CC_SetEnumValue('BalanceWhiteAuto', int(self.settings.get('balance_white_auto', 0)))
            if ret != 0:
                print(f'[{self.cam_id}] Set BalanceWhiteAuto=Off failed, ret={ret}')
            ret = self.handle.MV_CC_SetIntValue('BlackLevel', int(self.settings.get('black_level', 240)))
            if ret != 0:
                print(f'[{self.cam_id}] Set BlackLevel failed, ret={ret}')

            payload_size = MVCC_INTVALUE()
            ret = self.handle.MV_CC_GetIntValue('PayloadSize', payload_size)
            if ret != 0:
                print(f'[{self.cam_id}] Get PayloadSize failed, ret={ret}')
                return False
            self.payload_size = payload_size.nCurValue
            self.data_buf = (c_ubyte * self.payload_size)()

            ret = self.handle.MV_CC_StartGrabbing()
            if ret != 0:
                print(f'[{self.cam_id}] MV_CC_StartGrabbing failed, ret={ret}')
                return False
            self.grabbing = True
            self.is_opened = True
            success = True
            print(f'[{self.cam_id}] Color opened, IP: {self.cam_ip}, payload={self.payload_size}')
            return True
        except Exception as exc:
            print(f'[{self.cam_id}] Exception in open(): {exc}')
            import traceback
            traceback.print_exc()
            return False
        finally:
            # Any failure after CreateHandle/OpenDevice must release the SDK
            # resources. Otherwise the next retry sees our own leaked handle
            # as an occupied camera.
            if not success:
                self.close()

    def get_bgr_frame(self):
        if not self.is_opened:
            return None
        try:
            info = MV_FRAME_OUT_INFO_EX()
            ret = self.handle.MV_CC_GetOneFrameTimeout(self.data_buf, self.payload_size, info, 200)
            if ret != 0:
                return None
            raw = np.frombuffer(self.data_buf, dtype=np.uint8)[:info.nFrameLen]
            raw = raw.reshape((info.nHeight, info.nWidth))
            convert_name = self.settings.get('bayer_convert', 'COLOR_BAYER_RG2BGR')
            convert_code = BAYER_CONVERT_CODES.get(convert_name, cv2.COLOR_BAYER_RG2BGR)
            bgr = cv2.cvtColor(raw, convert_code)
            if bool(self.settings.get('swap_rb_after_demosaic', True)):
                bgr = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return bgr
        except Exception as exc:
            print(f'[{self.cam_id}] get_bgr_frame failed: {exc}')
            return None

    def close(self):
        if self.grabbing:
            self.handle.MV_CC_StopGrabbing()
            self.grabbing = False
        if self.device_opened:
            self.handle.MV_CC_CloseDevice()
            self.device_opened = False
        if self.handle_created:
            self.handle.MV_CC_DestroyHandle()
            self.handle_created = False
        self.is_opened = False


class DebugControlWindow:
    def __init__(self, app):
        self.app = app
        self.root = tk.Tk()
        available = {name.casefold(): name for name in tkfont.families(self.root)}
        # Prefer a standalone TTF. Some Tk/X11 versions select the wrong face
        # from the multi-language Noto CJK TTC collection when bold is used.
        preferred = ('Droid Sans Fallback', 'Noto Sans CJK SC', 'AR PL UMing CN',
                     'Microsoft YaHei UI', 'WenQuanYi Bitmap Song', 'Song')
        self.ui_font_family = next(
            (available[name.casefold()] for name in preferred if name.casefold() in available), 'fixed')
        print(f'[UI] Chinese font: {self.ui_font_family}')
        for name in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont', 'TkHeadingFont', 'TkTooltipFont'):
            try:
                tkfont.nametofont(name, self.root).configure(family=self.ui_font_family, size=11)
            except tk.TclError:
                pass
        self.root.option_add('*Font', (self.ui_font_family, 11))
        self.configure_theme()
        self.root.title('智能视觉检测 · 实时监控')
        self.root.geometry(f'{app.debug_width}x{app.debug_height + 150}')
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.images = {}
        self.image_labels = {}
        self.status_vars = {}
        self.build()

    def configure_theme(self):
        self.root.configure(background='#08111f')
        style = ttk.Style(self.root)
        try:
            style.theme_use('clam')
        except tk.TclError:
            pass
        style.configure('.', font=(self.ui_font_family, 10), background='#08111f', foreground='#edf5ff')
        style.configure('TFrame', background='#08111f')
        style.configure('Card.TFrame', background='#111d30')
        style.configure('TLabel', background='#08111f', foreground='#edf5ff')
        style.configure('Card.TLabel', background='#111d30', foreground='#edf5ff')
        style.configure('Camera.TLabel', background='#060b13', foreground='#edf5ff')
        style.configure('TButton', background='#20344f', foreground='#edf5ff', borderwidth=0, padding=(11, 8))
        style.map('TButton', background=[('active', '#2d4b70')])
        style.configure('Accent.TButton', background='#22c6d7', foreground='#041216', padding=(11, 8))
        style.map('Accent.TButton', background=[('active', '#5ee0e7')])

    def build(self):
        header = tk.Frame(self.root, background='#101d31', padx=18, pady=14)
        header.pack(fill='x')
        tk.Label(header, text='实时视觉监控', background='#101d31', foreground='#edf5ff',
                 font=(self.ui_font_family, 17, 'bold')).pack(side='left')
        tk.Label(header, text='YOLO 检测运行中', background='#101d31', foreground='#36d399',
                 font=(self.ui_font_family, 10, 'bold')).pack(side='right')
        body = ttk.Frame(self.root, padding=12)
        body.pack(fill='both', expand=True)
        count = len(self.app.cameras)
        cols = 1 if count == 1 else 2
        rows = (count + cols - 1) // cols
        for col in range(cols):
            body.columnconfigure(col, weight=1)
        for row in range(rows):
            body.rowconfigure(row, weight=1)
        for index, cam in enumerate(self.app.cameras):
            row, col = divmod(index, cols)
            card = ttk.Frame(body, style='Card.TFrame', padding=10)
            card.grid(row=row, column=col, sticky='nsew', padx=5, pady=5)
            title = ttk.Frame(card, style='Card.TFrame')
            title.pack(fill='x', pady=(0, 8))
            ttk.Label(title, text=f'在线  {cam.cam_id}', style='Card.TLabel',
                      foreground='#36d399', font=(self.ui_font_family, 12, 'bold')).pack(side='left')
            ttk.Label(title, text=cam.cam_ip, style='Card.TLabel', foreground='#8fa5c2').pack(side='right')
            label = ttk.Label(card, anchor='center', style='Camera.TLabel')
            label.pack(fill='both', expand=True)
            controls = ttk.Frame(card, style='Card.TFrame')
            controls.pack(fill='x', pady=(6, 0))
            status = tk.StringVar(value='等待图像...')
            ttk.Label(controls, textvariable=status, style='Card.TLabel', foreground='#8fa5c2').pack(side='left', fill='x', expand=True)
            ttk.Button(controls, text='连续自动曝光',
                       command=lambda c=cam: self.set_exposure(c, 2), style='Accent.TButton').pack(side='right', padx=2)
            ttk.Button(controls, text='单次自动曝光',
                       command=lambda c=cam: self.set_exposure(c, 1)).pack(side='right', padx=2)
            ttk.Button(controls, text='关闭自动曝光',
                       command=lambda c=cam: self.set_exposure(c, 0)).pack(side='right', padx=2)
            self.image_labels[cam.cam_ip] = label
            self.status_vars[cam.cam_ip] = status
        self.root.after(30, self.refresh)

    def set_exposure(self, cam, mode):
        ret = cam.set_exposure_auto(mode)
        labels = {0: '关闭', 1: '单次', 2: '连续'}
        result = '成功' if ret == 0 else f'失败 0x{int(ret):08X}'
        self.status_vars[cam.cam_ip].set(f'自动曝光：{labels[mode]}，{result}')

    def refresh(self):
        if not self.app.running:
            self.root.destroy()
            return
        frames = self.app.render_debug_views()
        for ip, (frame, status) in frames.items():
            label = self.image_labels.get(ip)
            if label is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = ImageTk.PhotoImage(Image.fromarray(rgb))
            label.configure(image=image)
            self.images[ip] = image
            self.status_vars[ip].set(status)
        self.root.after(30, self.refresh)

    def close(self):
        self.app.running = False
        self.root.destroy()

    def run(self):
        self.root.mainloop()


class RuntimeWebControl:
    """Browser-based replacement for the legacy Tk debug window."""
    def __init__(self, app, host='127.0.0.1', port=8766):
        self.app, self.host, self.port = app, host, port
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def send_bytes(self, body, content_type, status=200):
                self.send_response(status)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate')
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                parsed = urlparse(self.path)
                if parsed.path == '/':
                    return self.send_bytes(owner.page().encode('utf-8'), 'text/html; charset=utf-8')
                if parsed.path == '/api/status':
                    statuses = owner.app.runtime_camera_statuses()
                    calibration_status = owner.app.calibration.status()
                    calibration_status['rtk_log'] = owner.app.rtk_log_status()
                    calibration_status['rtk_mqtt'] = owner.app.calibration_rtk_status()
                    cameras = []
                    for ip, status in statuses.items():
                        raw_width, raw_height = owner.app.raw_camera_size(ip)
                        optical_center = owner.app.optical_center_marker(ip)
                        cameras.append({
                            'ip': ip,
                            'name': next((c.cam_id for c in owner.app.cameras
                                          if c.cam_ip == ip), ip),
                            'role': owner.app.ip_to_role.get(ip, ''),
                            'status': status,
                            'saving': owner.app.is_image_saving(ip),
                            'saved': owner.app.image_saved_counts.get(ip, 0),
                            'raw_width': raw_width,
                            'raw_height': raw_height,
                            'optical_center': optical_center,
                            'detections': owner.app.runtime_camera_markers(ip),
                        })
                    data = {'running': owner.app.running,
                            'detection_enabled': owner.app.detection_enabled.is_set(),
                            'image_save_fps': owner.app.image_save_fps,
                            'calibration': calibration_status,
                            'communication': owner.app.communication_report_status(),
                            'cameras': cameras}
                    return self.send_bytes(json.dumps(data, ensure_ascii=False).encode(), 'application/json; charset=utf-8')
                if parsed.path == '/api/frame':
                    ip = parse_qs(parsed.query).get('ip', [''])[0]
                    item = owner.app.render_debug_view(ip)
                    if not item:
                        return self.send_bytes(b'', 'image/jpeg', 404)
                    ok, encoded = cv2.imencode('.jpg', item[0], [cv2.IMWRITE_JPEG_QUALITY, 75])
                    return self.send_bytes(encoded.tobytes() if ok else b'', 'image/jpeg', 200 if ok else 500)
                if parsed.path == '/api/raw-frame':
                    ip = parse_qs(parsed.query).get('ip', [''])[0]
                    frame = owner.app.raw_camera_frame(ip)
                    if frame is None:
                        return self.send_bytes(b'', 'image/jpeg', 404)
                    ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
                    return self.send_bytes(encoded.tobytes() if ok else b'', 'image/jpeg',
                                           200 if ok else 500)
                if parsed.path == '/api/calibration/rtk-log':
                    filename, body = owner.app.rtk_log_snapshot()
                    if not body:
                        return self.send_bytes(b'RTK log is empty', 'text/plain; charset=utf-8', 404)
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/x-ndjson; charset=utf-8')
                    self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
                    self.send_header('Content-Length', str(len(body)))
                    self.send_header('Cache-Control', 'no-store')
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if parsed.path == '/api/calibration/error-log':
                    filename, body = owner.app.calibration.error_log_snapshot()
                    if not body:
                        return self.send_bytes(b'Angle error log is empty',
                                               'text/plain; charset=utf-8', 404)
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/x-ndjson; charset=utf-8')
                    self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
                    self.send_header('Content-Length', str(len(body)))
                    self.send_header('Cache-Control', 'no-store')
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if parsed.path == '/api/calibration/samples':
                    role = parse_qs(parsed.query).get('role', [''])[0]
                    try:
                        export = owner.app.calibration.export_samples(role)
                    except (TypeError, ValueError) as exc:
                        return self.send_bytes(str(exc).encode('utf-8'),
                                               'text/plain; charset=utf-8', 400)
                    body = json.dumps(export, ensure_ascii=False, indent=2).encode('utf-8')
                    safe_role = ''.join(ch for ch in role if ch.isalnum() or ch in '-_') or 'camera'
                    filename = f'rtk_calibration_{safe_role}_{datetime.now():%Y%m%d_%H%M%S}.json'
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json; charset=utf-8')
                    self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
                    self.send_header('Content-Length', str(len(body)))
                    self.send_header('Cache-Control', 'no-store')
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_bytes(b'not found', 'text/plain', 404)

            def do_POST(self):
                parsed = urlparse(self.path)
                if parsed.path == '/api/exposure':
                    args = parse_qs(parsed.query)
                    ip, mode = args.get('ip', [''])[0], int(args.get('mode', ['2'])[0])
                    cameras = (list(owner.app.cameras) if ip == 'all' else
                               [c for c in owner.app.cameras if c.cam_ip == ip])
                    if not cameras or mode not in (0, 1, 2):
                        return self.send_bytes(b'{"ok":false}', 'application/json', 400)
                    results = {cam.cam_ip: int(cam.set_exposure_auto(mode)) for cam in cameras}
                    return self.send_bytes(json.dumps({
                        'ok': all(ret == 0 for ret in results.values()),
                        'mode': mode, 'results': results,
                    }).encode(), 'application/json')
                if parsed.path == '/api/image-save':
                    args = parse_qs(parsed.query)
                    ip = args.get('ip', ['all'])[0]
                    action = args.get('action', ['start'])[0]
                    if action not in ('start', 'stop'):
                        return self.send_bytes(b'{"ok":false}', 'application/json', 400)
                    owner.app.set_image_saving(ip, action == 'start')
                    result = json.dumps({'ok': True, 'directory': owner.app.image_save_session_dir},
                                        ensure_ascii=False).encode('utf-8')
                    return self.send_bytes(result, 'application/json; charset=utf-8')
                if parsed.path == '/api/image-save-rate':
                    args = parse_qs(parsed.query)
                    fps = float(args.get('fps', ['1'])[0])
                    owner.app.set_image_save_fps(fps)
                    result = json.dumps({'ok': True, 'fps': owner.app.image_save_fps}).encode()
                    return self.send_bytes(result, 'application/json')
                if parsed.path == '/api/calibration/control':
                    args = parse_qs(parsed.query)
                    action = args.get('action', [''])[0]
                    try:
                        if action == 'start':
                            owner.app.calibration.start(
                                args.get('mode', ['manual'])[0], args.get('role', [''])[0])
                        elif action == 'stop':
                            owner.app.calibration.stop()
                        elif action == 'reset':
                            owner.app.calibration.reset()
                        else:
                            return self.send_bytes(b'{"ok":false}', 'application/json', 400)
                    except (TypeError, ValueError) as exc:
                        return self.send_bytes(str(exc).encode('utf-8'),
                                               'text/plain; charset=utf-8', 400)
                    return self.send_bytes(b'{"ok":true}', 'application/json')
                if parsed.path == '/api/calibration/fit':
                    role = parse_qs(parsed.query).get('role', [''])[0]
                    try:
                        result = owner.app.calibration.fit(role)
                    except (RuntimeError, TypeError, ValueError) as exc:
                        return self.send_bytes(str(exc).encode('utf-8'),
                                               'text/plain; charset=utf-8', 400)
                    return self.send_bytes(json.dumps(
                        {'ok': True, 'fit': result}, ensure_ascii=False).encode('utf-8'),
                        'application/json; charset=utf-8')
                if parsed.path == '/api/calibration/apply-fit':
                    role = parse_qs(parsed.query).get('role', [''])[0]
                    try:
                        correction = owner.app.calibration.apply_fit(role)
                    except (TypeError, ValueError) as exc:
                        return self.send_bytes(str(exc).encode('utf-8'),
                                               'text/plain; charset=utf-8', 400)
                    return self.send_bytes(json.dumps(
                        {'ok': True, 'correction': correction},
                        ensure_ascii=False).encode('utf-8'),
                        'application/json; charset=utf-8')
                if parsed.path == '/api/calibration/clear-samples':
                    role = parse_qs(parsed.query).get('role', [''])[0]
                    try:
                        removed = owner.app.calibration.clear_samples(role)
                    except (TypeError, ValueError) as exc:
                        return self.send_bytes(str(exc).encode('utf-8'),
                                               'text/plain; charset=utf-8', 400)
                    return self.send_bytes(json.dumps(
                        {'ok': True, 'removed': removed}).encode('utf-8'),
                        'application/json; charset=utf-8')
                if parsed.path == '/api/calibration/observer':
                    args = parse_qs(parsed.query)
                    try:
                        observer = owner.app.set_camera_observer(
                            args.get('role', [''])[0],
                            args.get('lat', [''])[0],
                            args.get('lon', [''])[0],
                            args.get('alt', [''])[0],
                        )
                    except (OSError, TypeError, ValueError) as exc:
                        return self.send_bytes(str(exc).encode('utf-8'),
                                               'text/plain; charset=utf-8', 400)
                    return self.send_bytes(json.dumps(
                        {'ok': True, 'observer': observer}, ensure_ascii=False).encode('utf-8'),
                        'application/json; charset=utf-8')
                if parsed.path == '/api/calibration/device-observer':
                    args = parse_qs(parsed.query)
                    try:
                        observer = owner.app.set_device_observer(
                            args.get('lat', [''])[0],
                            args.get('lon', [''])[0],
                            args.get('alt', [''])[0],
                        )
                    except (OSError, TypeError, ValueError) as exc:
                        return self.send_bytes(str(exc).encode('utf-8'),
                                               'text/plain; charset=utf-8', 400)
                    return self.send_bytes(json.dumps(
                        {'ok': True, 'device_observer': observer},
                        ensure_ascii=False).encode('utf-8'),
                        'application/json; charset=utf-8')
                if parsed.path == '/api/calibration/device-heading':
                    args = parse_qs(parsed.query)
                    try:
                        heading = owner.app.set_device_heading(
                            args.get('heading', [''])[0])
                    except (OSError, TypeError, ValueError) as exc:
                        return self.send_bytes(str(exc).encode('utf-8'),
                                               'text/plain; charset=utf-8', 400)
                    return self.send_bytes(json.dumps(
                        {'ok': True, 'device_heading_deg': heading}).encode('utf-8'),
                        'application/json; charset=utf-8')
                if parsed.path == '/api/calibration/capture-center':
                    role = parse_qs(parsed.query).get('role', [''])[0]
                    try:
                        result = owner.app.capture_camera_center_orientation(role)
                    except (OSError, TypeError, ValueError) as exc:
                        return self.send_bytes(str(exc).encode('utf-8'),
                                               'text/plain; charset=utf-8', 400)
                    return self.send_bytes(json.dumps(
                        {'ok': True, 'calibration': result},
                        ensure_ascii=False).encode('utf-8'),
                        'application/json; charset=utf-8')
                if parsed.path == '/api/calibration/apply-error':
                    args = parse_qs(parsed.query)
                    try:
                        correction = owner.app.apply_calibration_error(
                            args.get('role', [''])[0],
                            args.get('azimuth_error', [''])[0],
                            args.get('elevation_error', [''])[0],
                        )
                    except (OSError, TypeError, ValueError) as exc:
                        return self.send_bytes(str(exc).encode('utf-8'),
                                               'text/plain; charset=utf-8', 400)
                    return self.send_bytes(json.dumps(
                        {'ok': True, 'manual_correction': correction},
                        ensure_ascii=False).encode('utf-8'),
                        'application/json; charset=utf-8')
                if parsed.path == '/api/calibration/rtk-mqtt':
                    try:
                        length = int(self.headers.get('Content-Length', '0'))
                        if length <= 0 or length > 65536:
                            raise ValueError('RTK MQTT 配置请求无效')
                        payload = json.loads(self.rfile.read(length).decode('utf-8'))
                        status = owner.app.set_calibration_rtk_config(payload)
                    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
                        return self.send_bytes(str(exc).encode('utf-8'),
                                               'text/plain; charset=utf-8', 400)
                    return self.send_bytes(json.dumps(
                        {'ok': True, 'rtk_mqtt': status}, ensure_ascii=False).encode('utf-8'),
                        'application/json; charset=utf-8')
                if parsed.path == '/api/calibration/click':
                    args = parse_qs(parsed.query)
                    ip = args.get('ip', [''])[0]
                    role = owner.app.ip_to_role.get(ip)
                    spec = next((x for x in CAMERA_ROLES if str(x['role']) == role), None)
                    if spec is None:
                        return self.send_bytes(b'{"ok":false}', 'application/json', 400)
                    if 'nx' in args and 'ny' in args:
                        raw_nx = float(args['nx'][0])
                        raw_ny = float(args['ny'][0])
                        pixel_x, pixel_y = owner.app.raw_normalized_to_detection(
                            ip, raw_nx, raw_ny)
                    else:
                        pixel_x, pixel_y = float(args['x'][0]), float(args['y'][0])
                        raw_nx, raw_ny = owner.app.detection_to_raw_normalized(
                            ip, pixel_x, pixel_y)
                    try:
                        measurement = owner.app.calibration.measure_pixel(
                            role, pixel_x, pixel_y, spec['intrinsics'], 'manual')
                        state = owner.app.calibration.status()
                        pairing_message = ('视觉测角完成；已匹配新鲜 RTK，误差已保存，未加入标定样本'
                                           if measurement.get('rtk_matched') else
                                           '视觉测角完成；当前无新鲜 RTK，仍可独立显示和上报角度')
                        if (state.get('active') and state.get('selected_role') == role
                                and state.get('mode') in ('manual', 'measure')):
                            try:
                                recorded = owner.app.calibration.add_pixel_sample(
                                    role, pixel_x, pixel_y, spec['intrinsics'], 'manual')
                                if isinstance(recorded, dict):
                                    measurement = recorded
                                pairing_message = '已匹配新鲜 RTK，并加入标定样本'
                            except ValueError as exc:
                                if 'fresh RTK' not in str(exc):
                                    raise
                                pairing_message = (
                                    f'视觉测角完成；RTK 超过 {owner.app.calibration.max_rtk_age_s:g} 秒'
                                    '或尚未到达，本次不加入标定样本')
                    except ValueError as exc:
                        return self.send_bytes(str(exc).encode('utf-8'),
                                               'text/plain; charset=utf-8', 400)
                    intrinsics = spec['intrinsics']
                    relative_azimuth = math.degrees(math.atan2(
                        pixel_x - float(intrinsics['cx']), float(intrinsics['fx'])))
                    relative_elevation = math.degrees(math.atan2(
                        float(intrinsics['cy']) - pixel_y, float(intrinsics['fy'])))
                    result = {
                        'ok': True, 'nx': raw_nx, 'ny': raw_ny,
                        'x': pixel_x, 'y': pixel_y,
                        'dx': pixel_x - float(intrinsics['cx']),
                        'dy': float(intrinsics['cy']) - pixel_y,
                        'relative_azimuth_deg': relative_azimuth,
                        'relative_elevation_deg': relative_elevation,
                        'reported_azimuth_deg': measurement['reported_azimuth'],
                        'reported_elevation_deg': measurement['reported_elevation'],
                        'rtk_matched': bool(measurement.get('rtk_matched')),
                        'sample_recorded': bool(measurement.get('sample_recorded')),
                        'theoretical_azimuth_deg': measurement.get('theoretical_azimuth'),
                        'theoretical_elevation_deg': measurement.get('theoretical_elevation'),
                        'azimuth_error_deg': measurement.get('azimuth_error_deg'),
                        'elevation_error_deg': measurement.get('elevation_error_deg'),
                        'pairing_message': pairing_message,
                    }
                    return self.send_bytes(json.dumps(result).encode('utf-8'),
                                           'application/json; charset=utf-8')
                if parsed.path == '/api/detection':
                    action = parse_qs(parsed.query).get('action', ['preview'])[0]
                    if action == 'start':
                        owner.app.set_detection_enabled(True, 'web')
                    elif action == 'preview':
                        owner.app.set_detection_enabled(False, 'web')
                    else:
                        return self.send_bytes(b'{"ok":false}', 'application/json', 400)
                    return self.send_bytes(b'{"ok":true}', 'application/json')
                if parsed.path == '/api/stop':
                    owner.app.running = False
                    return self.send_bytes(b'{"ok":true}', 'application/json')
                self.send_bytes(b'{"ok":false}', 'application/json', 404)

        self.server = ThreadingHTTPServer((host, port), Handler)

    def page(self):
        runtime_page = os.path.join(APP_DIR, 'web', 'runtime.html')
        try:
            with open(runtime_page, encoding='utf-8') as stream:
                return stream.read()
        except OSError as exc:
            print(f'[WEB] cannot load {runtime_page}: {exc}; using embedded fallback', flush=True)
        return '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>实时视觉监控</title><style>
*{box-sizing:border-box}body{margin:0;background:#07101d;color:#edf5ff;font-family:"Noto Sans CJK SC","Microsoft YaHei",sans-serif}header{min-height:76px;background:#0d1a2c;border-bottom:1px solid #213650;display:flex;align-items:center;justify-content:space-between;padding:12px 25px}h1{font-size:20px;margin:0}header span{color:#35d28c;font-size:12px}header label{color:#8fa5c0;font-size:12px;margin-left:12px}header select{background:#12263d;color:#edf5ff;border:1px solid #2c4968;border-radius:7px;padding:7px}.calbar{display:flex;align-items:center;gap:8px;padding:10px 25px;background:#0a1626;border-bottom:1px solid #203650}.calbar strong{font-size:12px;color:#34d5e5;margin-right:5px}.calbar span{font:11px monospace;color:#8fa5c0;margin-right:auto}.calbar button{border:1px solid #294661;background:#13273e;color:#edf5ff;padding:8px 11px;border-radius:7px;cursor:pointer}.calbar button.active{border-color:#35d28c;color:#35d28c}.calbar button.danger{border-color:#713341;color:#ff8290}main{padding:18px;display:grid;grid-template-columns:repeat(2,minmax(400px,1fr));gap:15px}.card{background:#101e31;border:1px solid #223b58;border-radius:13px;overflow:hidden;box-shadow:0 16px 45px #0004}.title{display:flex;justify-content:space-between;padding:14px 16px}.title b{color:#35d28c}.title small{color:#8499b5}.frame{display:block;width:100%;aspect-ratio:4/3;object-fit:contain;background:#03070d}.frame.clickable{cursor:crosshair;outline:2px solid #34d5e5;outline-offset:-2px}.foot{display:flex;align-items:center;gap:7px;padding:12px 14px;flex-wrap:wrap}.status{color:#879cb7;font:11px monospace;margin-right:auto}.foot button,header button{border:0;border-radius:7px;padding:8px 11px;background:#203852;color:#eaf4ff;cursor:pointer}.foot button.primary,header button.save{background:#34d5e5;color:#041317}.foot button.saving{background:#35d28c;color:#04140d}header button{background:#ff6b78;color:#240509;margin-left:6px}.modebar{display:flex;gap:8px;padding:10px 25px;background:#101e31;border-bottom:1px solid #203650}.modebar button{border:1px solid #2a4562;background:#14283f;color:#9bb0c8;padding:9px 18px;border-radius:7px;cursor:pointer}.modebar button.active{background:#34d5e5;color:#041317;border-color:#34d5e5}@media(max-width:850px){main{grid-template-columns:1fr}}</style></head><body><header><h1>LIGHT VISION · 实时视觉监控</h1><div><span>检测服务运行中</span><label>保存帧率 <select id="saveFps" onchange="setSaveFps(this.value)"><option value="0.5">0.5 FPS</option><option value="1">1 FPS</option><option value="2">2 FPS</option><option value="5">5 FPS</option><option value="10">10 FPS</option></select></label><button class="save" onclick="saveImages('all','start')">一键全部保存</button><button onclick="saveImages('all','stop')">全部暂停</button><button onclick="stopApp()">停止程序</button></div></header><div class="modebar"><button id="previewBtn" onclick="detectionMode('preview')">只显示画面</button><button id="detectBtn" onclick="detectionMode('start')">开启 YOLO 检测</button></div><div class="calbar"><strong>RTK 角度标定</strong><span id="calStatus">等待 RTK...</span><button id="manualBtn" onclick="calControl('start','manual')">鼠标点击标定</button><button id="autoBtn" onclick="calControl('start','auto')">YOLO 自动标定</button><button onclick="calControl('stop')">停止并保存</button><button class="danger" onclick="calControl('reset')">清除修正</button></div><main id="grid"></main><script>
let cameras=[],fpsReady=false,calibration={};async function refresh(){try{let r=await fetch('/api/status');let s=await r.json();if(!s.running)return;if(!fpsReady){document.querySelector('#saveFps').value=String(s.image_save_fps);fpsReady=true}document.querySelector('#previewBtn').classList.toggle('active',!s.detection_enabled);document.querySelector('#detectBtn').classList.toggle('active',s.detection_enabled);calibration=s.calibration||{};let rtk=calibration.latest_rtk;document.querySelector('#calStatus').textContent=rtk?`RTK 方位 ${rtk.azimuth_deg.toFixed(2)}° 俯仰 ${rtk.elevation_deg.toFixed(2)}° 距离 ${rtk.distance_m.toFixed(1)}m`:'未收到 RTK（请先配置设备经纬高和 RTK MQTT）';document.querySelector('#manualBtn').classList.toggle('active',calibration.active&&calibration.mode==='manual');document.querySelector('#autoBtn').classList.toggle('active',calibration.active&&calibration.mode==='auto');cameras=s.cameras;let g=document.querySelector('#grid');if(g.children.length!==cameras.length)g.innerHTML=cameras.map((c,i)=>`<section class="card"><div class="title"><b>在线 · ${c.name}</b><small id="cal${i}">${c.ip}</small></div><img class="frame" id="f${i}" onclick="calClick(event,'${c.ip}')"><div class="foot"><span class="status" id="s${i}">${c.status}</span><button id="save${i}" onclick="saveImages('${c.ip}','start')">保存图片</button><button onclick="saveImages('${c.ip}','stop')">暂停保存</button><button onclick="exp('${c.ip}',0)">关闭曝光</button><button onclick="exp('${c.ip}',1)">单次曝光</button><button class="primary" onclick="exp('${c.ip}',2)">连续曝光</button></div></section>`).join('');cameras.forEach((c,i)=>{let corr=calibration.corrections?.[c.role]||{};document.querySelector('#cal'+i).textContent=`${c.ip} | 修正 A ${Number(corr.azimuth_deg||0).toFixed(2)}° E ${Number(corr.elevation_deg||0).toFixed(2)}° | ${corr.samples||0}点`;document.querySelector('#s'+i).textContent=c.status+' | 已保存 '+c.saved+'张';let b=document.querySelector('#save'+i);b.textContent=c.saving?'正在保存':'保存图片';b.classList.toggle('saving',c.saving);let img=document.querySelector('#f'+i);img.classList.toggle('clickable',calibration.active&&calibration.mode==='manual');img.src='/api/frame?ip='+encodeURIComponent(c.ip)+'&t='+Date.now()})}catch(e){}}async function exp(ip,mode){await fetch('/api/exposure?ip='+encodeURIComponent(ip)+'&mode='+mode,{method:'POST'})}async function saveImages(ip,action){await fetch('/api/image-save?ip='+encodeURIComponent(ip)+'&action='+action,{method:'POST'});refresh()}async function setSaveFps(fps){await fetch('/api/image-save-rate?fps='+encodeURIComponent(fps),{method:'POST'})}async function detectionMode(action){await fetch('/api/detection?action='+action,{method:'POST'});refresh()}async function calControl(action,mode=''){let r=await fetch('/api/calibration/control?action='+action+'&mode='+mode,{method:'POST'});if(!r.ok)alert('标定操作失败');refresh()}async function calClick(e,ip){if(!calibration.active||calibration.mode!=='manual')return;let rect=e.currentTarget.getBoundingClientRect(),nx=(e.clientX-rect.left)/rect.width,ny=(e.clientY-rect.top)/rect.height;let r=await fetch('/api/calibration/click?ip='+encodeURIComponent(ip)+'&nx='+nx+'&ny='+ny,{method:'POST'});if(!r.ok){let text=await r.text();alert('标定点失败，请确认 RTK 数据已到达\n'+text)}refresh()}async function stopApp(){await fetch('/api/stop',{method:'POST'});window.close()}setInterval(refresh,100);refresh();</script></body></html>'''

    def run(self):
        url = f'http://{self.host}:{self.port}'
        print(f'[WEB] 实时监控：{url}', flush=True)
        self.server.timeout = 0.5
        try:
            while self.app.running:
                self.server.handle_request()
        finally:
            self.server.server_close()


class Color3YoloSaveApp:
    def __init__(self):
        self.cameras = []
        self.running = True
        self.latest_frame_lock = threading.Lock()
        self.latest_frames = {}
        self.latest_raw_frames = {}
        self.latest_frame_seq = {}
        self.camera_fps_last_ts = {}
        self.camera_fps_times = {}
        self.detection_lock = threading.Lock()
        self.latest_detections = {}
        self.active_ips = []
        self.inference_fps = 0.0
        self.communication_mode = COMMUNICATION_MODE
        self.mqtt_client = None
        self.mqtt_connected = False
        self.mqtt_publish_failures = 0
        self.zmq_bridge = None
        self.report_lock = threading.Lock()
        self.report_sequence = 0
        self.report_history = deque(maxlen=30)
        self.start_event = threading.Event()
        self.detection_enabled = threading.Event()
        self.start_mode = os.getenv('LIGHT_START_MODE', '').strip().lower()
        if self.communication_mode != 'zmq' and self.start_mode != 'preview':
            self.detection_enabled.set()
        self.restart_requested = False
        self.workers_started = False
        self.mqtt_host = str(MQTT_CONFIG.get('host', '127.0.0.1'))
        self.mqtt_port = int(MQTT_CONFIG.get('port', 1883))
        publish_topics = MQTT_CONFIG.get('publish_topics', {})
        self.mqtt_detection_topic = str(publish_topics.get('detection', MQTT_CONFIG.get('detection_topic', 'color_detector/detections')))
        self.mqtt_subscribe_topics = [str(x) for x in MQTT_CONFIG.get('subscribe_topics', []) if str(x).strip()]
        self.mqtt_qos = int(MQTT_CONFIG.get('qos', 1))
        self.publish_empty = bool(MQTT_CONFIG.get('publish_empty_detections', False))
        self.mqtt_report_logger = MqttTextLogger(
            app_path(MQTT_CONFIG.get('log_dir', 'mqtt_logs')),
            enabled=bool(MQTT_CONFIG.get('log_enabled', True)),
            filename_prefix=str(MQTT_CONFIG.get(
                'log_filename_prefix', 'mqtt_reports')),
        )
        print(
            f'[MQTT_LOG] enabled={self.mqtt_report_logger.enabled} '
            f'dir={self.mqtt_report_logger.directory}', flush=True)
        self.debug_display = bool(DEBUG_CONFIG.get('display', True))
        self.debug_width = int(DEBUG_CONFIG.get('window_width', 1280))
        self.debug_height = int(DEBUG_CONFIG.get('window_height', 720))
        self.debug_window_name = str(DEBUG_CONFIG.get('window_name', 'Color Detector Debug'))
        self.target_fps = float(CAMERA_CONFIG.get('acquisition_fps', 10.0))
        self.video_save_lock = threading.Lock()
        self.video_save_base = app_path(cfg('video_save', {}).get('base_dir', 'video_captures_color3'))
        self.video_save_current_root = None
        self.video_save_sessions = {}
        self.video_saved_frames = 0
        self.video_save_dropped = 0
        self.video_save_w = int(DETECTION_CONFIG.get('width', 1920))
        self.video_save_h = int(DETECTION_CONFIG.get('height', 1080))
        self.save_cmd_file = app_path(cfg('video_save', {}).get('command_file', 'color3_save_cmd.txt'))
        self.save_cmd_last_mtime = 0.0
        self.save_key_to_cam = {}

        configured_device = MODEL_CONFIG.get('device', 'cuda:0')
        self.device = configured_device if torch.cuda.is_available() else 'cpu'
        self.conf_thresh = float(MODEL_CONFIG.get('confidence_threshold', 0.1))
        self.detector_imgsz = int(MODEL_CONFIG.get('imgsz', 1088))
        self.inference_target_fps = max(0.1, float(MODEL_CONFIG.get('inference_fps', 10.0)))
        self.inference_interval = 1.0 / self.inference_target_fps
        fp_config = cfg('false_positive_suppression', {})
        self.fixed_background_suppressor = FixedBackgroundSuppressor.from_config(
            fp_config)
        self.fp_suppression_log_times = {}
        self.fp_suppressed_total = 0
        self.fp_suppressed_by_role = {}
        print(
            '[FP_SUPPRESS] '
            f'enabled={self.fixed_background_suppressor.enabled} '
            f'radius={self.fixed_background_suppressor.match_radius_px:.1f}px '
            f'hits={self.fixed_background_suppressor.min_hits} '
            f'duration={self.fixed_background_suppressor.min_duration_sec:.1f}s '
            f'hold={self.fixed_background_suppressor.hold_time_sec:.1f}s '
            f'confidence<={self.fixed_background_suppressor.suppress_confidence_below:.2f}',
            flush=True,
        )
        self.det_w = int(DETECTION_CONFIG.get('width', 1920))
        self.det_h = int(DETECTION_CONFIG.get('height', 1080))
        self.resize_mode = str(DETECTION_CONFIG.get('resize_mode', 'letterbox')).strip().lower()
        if self.resize_mode not in ('letterbox', 'stretch'):
            raise ValueError('detection.resize_mode must be letterbox or stretch')
        self.resize_pad_value = int(DETECTION_CONFIG.get('pad_value', 0))
        self.resize_log_lock = threading.Lock()
        self.resize_logged_cameras = set()
        source_width = int(CAMERA_CONFIG.get('width', 2048))
        source_height = int(CAMERA_CONFIG.get('height', 1500))
        if self.resize_mode == 'letterbox':
            active_width, active_height, pad_x, pad_y, _ = letterbox_dimensions(
                source_width, source_height, self.det_w, self.det_h)
        else:
            active_width, active_height, pad_x, pad_y = self.det_w, self.det_h, 0, 0
        self.active_image_width = active_width
        self.active_image_height = active_height
        self.active_pad_x = pad_x
        self.active_pad_y = pad_y
        for spec in CAMERA_ROLES:
            role = str(spec.get('role', '?'))
            lens = spec.get('lens')
            if not isinstance(lens, dict) or str(lens.get('type', '')).strip() not in ('12mm', '16mm', '50mm'):
                raise ValueError(
                    f'Camera {role} has no valid lens calibration. '
                    'Open open_config_gui.sh, select the actual lens, then save the configuration.')
            lens_type = str(lens['type']).strip()
            # Lens type is the source of truth. This prevents stale H/V values
            # from a previously selected lens affecting angle calculations.
            lens.update(LENS_FOV_PRESETS[lens_type])
            try:
                hfov = float(lens['hfov_deg'])
                vfov = float(lens['vfov_deg'])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f'Camera {role} lens H/V FOV must be valid numbers')
            if not (0.01 <= hfov < 179.0 and 0.01 <= vfov < 179.0):
                raise ValueError(f'Camera {role} lens H/V FOV must be between 0.01 and 179 degrees')
            intrinsics = spec.setdefault('intrinsics', {})
            intrinsics['fx'] = active_width / (2.0 * math.tan(math.radians(hfov) / 2.0))
            intrinsics['fy'] = active_height / (2.0 * math.tan(math.radians(vfov) / 2.0))
            intrinsics.setdefault('cx', self.det_w / 2.0)
            intrinsics.setdefault('cy', self.det_h / 2.0)
            intrinsics['width'] = self.det_w
            intrinsics['height'] = self.det_h
            cx = float(intrinsics['cx'])
            cy = float(intrinsics['cy'])
            if not (0.0 <= cx <= self.det_w and 0.0 <= cy <= self.det_h):
                raise ValueError(f'Camera {role} principal point must be inside the detection canvas')
            print(
                f'[CALIB] {role} lens={lens["type"]} H={hfov:.4f} V={vfov:.4f} '
                f'active={active_width}x{active_height} pad=({pad_x},{pad_y}) '
                f'fx={intrinsics["fx"]:.4f} fy={intrinsics["fy"]:.4f} cx={cx:.2f} cy={cy:.2f}')
        self.model = YOLO(MODEL_PATH)
        print(f'[MODEL] loaded {MODEL_PATH} device={self.device} conf={self.conf_thresh}')

        self.cam_to_save_key = {}
        self.image_save_lock = threading.Lock()
        self.image_saving_ips = set()
        self.image_saved_counts = {}
        self.image_save_last_seq = {}
        image_save_config = cfg('image_save', {})
        configured_save_fps = float(image_save_config.get(
            'fps', 1.0 / max(0.001, float(image_save_config.get('interval_seconds', 1.0)))))
        self.image_save_fps = max(0.1, min(configured_save_fps, self.target_fps))
        self.image_save_interval = 1.0 / self.image_save_fps
        self.image_save_base = app_path(cfg('image_save', {}).get('base_dir', 'image_captures'))
        self.image_save_session_dir = ''
        observer = (
            float(DEVICE_LOCATION.get('latitude_deg', 0.0)),
            float(DEVICE_LOCATION.get('longitude_deg', 0.0)),
            float(DEVICE_LOCATION.get('altitude_m', 0.0)),
        )
        self.calibration = CalibrationManager(
            observer, CAMERA_ROLES,
            app_path(CALIBRATION_CONFIG.get('result_file', 'camera_calibration.json')),
            min_samples=int(CALIBRATION_CONFIG.get('min_samples', 5)),
            max_rtk_age_s=float(CALIBRATION_CONFIG.get('max_rtk_age_s', 1.5)),
            error_log_dir=app_path(CALIBRATION_CONFIG.get(
                'error_log_dir', 'rtk_error_logs')),
            device_heading_deg=float(CALIBRATION_CONFIG.get('device_heading_deg', 0.0)),
        )
        self.calibration_mqtt_client = None
        self.calibration_mqtt_connected = False
        self.calibration_mqtt_state = 'disabled'
        self.calibration_mqtt_error = ''
        self.rtk_log_lock = threading.Lock()
        self.rtk_log_count = 0
        self.rtk_log_path = ''
        self.rtk_latest_record = None
        self.rtk_log_dir = app_path(CALIBRATION_CONFIG.get('rtk_log_dir', 'rtk_logs'))
        self.ip_to_role = {}

    def append_rtk_log(self, record):
        """Persist every received RTK MQTT message as one JSONL record."""
        with self.rtk_log_lock:
            self.rtk_latest_record = {
                'received_at': record.get('received_at'),
                'received_at_iso': record.get('received_at_iso'),
                'mqtt_topic': record.get('mqtt_topic'),
                'mqtt_qos': record.get('mqtt_qos'),
                'mqtt_retain': record.get('mqtt_retain'),
                'raw_payload': str(record.get('raw_payload', ''))[:8000],
                'error': record.get('error', ''),
            }
            if not self.rtk_log_path:
                os.makedirs(self.rtk_log_dir, exist_ok=True)
                stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
                self.rtk_log_path = os.path.join(
                    self.rtk_log_dir, f'rtk_{stamp}_{os.getpid()}.jsonl')
            with open(self.rtk_log_path, 'a', encoding='utf-8') as stream:
                stream.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')
            self.rtk_log_count += 1

    def rtk_log_status(self):
        with self.rtk_log_lock:
            return {
                'count': self.rtk_log_count,
                'path': self.rtk_log_path,
                'filename': os.path.basename(self.rtk_log_path) if self.rtk_log_path else '',
                'latest': dict(self.rtk_latest_record) if self.rtk_latest_record else None,
            }

    def rtk_log_snapshot(self):
        with self.rtk_log_lock:
            if not self.rtk_log_path or not os.path.isfile(self.rtk_log_path):
                return '', b''
            with open(self.rtk_log_path, 'rb') as stream:
                return os.path.basename(self.rtk_log_path), stream.read()

    def set_camera_observer(self, role, latitude_deg, longitude_deg, altitude_m):
        """Update one camera's RTK origin in memory and in the YAML config."""
        role = str(role)
        previous = self.calibration.observers.get(role)
        observer = self.calibration.set_observer(role, latitude_deg, longitude_deg, altitude_m)
        try:
            with open(CONFIG_PATH, encoding='utf-8') as stream:
                current = yaml.safe_load(stream)
            roles = current.get('camera_identity', {}).get('roles', [])
            target = next((item for item in roles if str(item.get('role')) == role), None)
            if target is None:
                raise ValueError(f'Camera role not found in config: {role}')
            target['location'] = {
                'latitude_deg': observer[0],
                'longitude_deg': observer[1],
                'altitude_m': observer[2],
            }
            temp_path = CONFIG_PATH + '.observer.tmp'
            with open(temp_path, 'w', encoding='utf-8', newline='\n') as stream:
                yaml.safe_dump(current, stream, allow_unicode=True, sort_keys=False)
            os.replace(temp_path, CONFIG_PATH)
            spec = next((item for item in CAMERA_ROLES if str(item.get('role')) == role), None)
            if spec is not None:
                spec['location'] = dict(target['location'])
            print(f'[CALIB] observer {role}=({observer[0]:.9f}, {observer[1]:.9f}, '
                  f'{observer[2]:.3f}m)', flush=True)
            return observer
        except Exception:
            if previous is not None:
                with self.calibration.lock:
                    self.calibration.observers[role] = previous
            raise

    def set_device_observer(self, latitude_deg, longitude_deg, altitude_m):
        """Persist the shared main-device RTK origin used by all cameras."""
        previous = tuple(self.calibration.device_observer)
        observer = self.calibration.set_device_observer(
            latitude_deg, longitude_deg, altitude_m)
        try:
            with open(CONFIG_PATH, encoding='utf-8') as stream:
                current = yaml.safe_load(stream) or {}
            location = current.setdefault('device_location', {})
            location.update({
                'latitude_deg': observer[0],
                'longitude_deg': observer[1],
                'altitude_m': observer[2],
            })
            temp_path = CONFIG_PATH + '.device-observer.tmp'
            with open(temp_path, 'w', encoding='utf-8', newline='\n') as stream:
                yaml.safe_dump(current, stream, allow_unicode=True, sort_keys=False)
            os.replace(temp_path, CONFIG_PATH)
            DEVICE_LOCATION.update(location)
            print(f'[CALIB] main device=({observer[0]:.9f}, {observer[1]:.9f}, '
                  f'{observer[2]:.3f}m)', flush=True)
            return observer
        except Exception:
            with self.calibration.lock:
                self.calibration.device_observer = previous
            self.calibration.save()
            raise

    def set_device_heading(self, heading_deg):
        previous = float(self.calibration.device_heading_deg)
        heading = self.calibration.set_device_heading(heading_deg)
        try:
            with open(CONFIG_PATH, encoding='utf-8') as stream:
                current = yaml.safe_load(stream) or {}
            current.setdefault('calibration', {})['device_heading_deg'] = heading
            temp_path = CONFIG_PATH + '.device-heading.tmp'
            with open(temp_path, 'w', encoding='utf-8', newline='\n') as stream:
                yaml.safe_dump(current, stream, allow_unicode=True, sort_keys=False)
            os.replace(temp_path, CONFIG_PATH)
            CALIBRATION_CONFIG['device_heading_deg'] = heading
            return heading
        except Exception:
            with self.calibration.lock:
                self.calibration.device_heading_deg = previous
            self.calibration.save()
            raise

    def capture_camera_center_orientation(self, role):
        role = str(role)
        spec = next((item for item in CAMERA_ROLES
                     if str(item.get('role')) == role), None)
        if spec is None:
            raise ValueError(f'未知的标定相机：{role}')
        previous = {
            'azimuth_deg': spec.get('azimuth_deg', 0.0),
            'elevation_deg': spec.get('elevation_deg', 0.0),
            'correction': self.calibration.correction(role),
            'manual': dict(self.calibration.manual_corrections.get(role, {})),
            'manual_history': list(
                self.calibration.manual_correction_history.get(role, [])),
            'fit': self.calibration.fit_results.get(role),
            'center': self.calibration.center_calibrations.get(role),
        }
        result = self.calibration.capture_center_orientation(role)
        try:
            with open(CONFIG_PATH, encoding='utf-8') as stream:
                current = yaml.safe_load(stream) or {}
            roles = current.get('camera_identity', {}).get('roles', [])
            target = next((item for item in roles
                           if str(item.get('role')) == role), None)
            if target is None:
                raise ValueError(f'Camera role not found in config: {role}')
            target['azimuth_deg'] = result['fixed_azimuth_deg']
            target['elevation_deg'] = result['fixed_elevation_deg']
            target['center_calibrated_at'] = result['calibrated_at']
            temp_path = CONFIG_PATH + '.center-calibration.tmp'
            with open(temp_path, 'w', encoding='utf-8', newline='\n') as stream:
                yaml.safe_dump(current, stream, allow_unicode=True, sort_keys=False)
            os.replace(temp_path, CONFIG_PATH)
            return result
        except Exception:
            with self.calibration.lock:
                spec['azimuth_deg'] = previous['azimuth_deg']
                spec['elevation_deg'] = previous['elevation_deg']
                self.calibration.corrections[role] = previous['correction']
                self.calibration.manual_corrections[role] = previous['manual']
                self.calibration.manual_correction_history[role] = previous['manual_history']
                self.calibration.fit_results[role] = previous['fit']
                self.calibration.center_calibrations[role] = previous['center']
            self.calibration.save()
            raise

    def apply_calibration_error(self, role, azimuth_error_deg, elevation_error_deg):
        return self.calibration.apply_manual_error(
            role, azimuth_error_deg, elevation_error_deg)

    def calibration_rtk_status(self):
        config = CALIBRATION_CONFIG.get('rtk_mqtt', {})
        return {
            'enabled': bool(config.get('enabled', False)),
            'host': str(config.get('host', '127.0.0.1')),
            'port': int(config.get('port', 1883)),
            'topic': str(config.get('topic', 'detection/rtk')),
            'username': str(config.get('username', '')),
            'qos': int(config.get('qos', 0)),
            'connected': bool(self.calibration_mqtt_connected),
            'state': self.calibration_mqtt_state,
            'error': self.calibration_mqtt_error,
        }

    def set_calibration_rtk_config(self, values):
        """Persist RTK MQTT subscription settings and reconnect immediately."""
        if not isinstance(values, dict):
            raise ValueError('RTK MQTT 配置必须是对象')
        enabled = bool(values.get('enabled', False))
        host = str(values.get('host', '')).strip()
        topic = str(values.get('topic', '')).strip()
        port = int(values.get('port', 1883))
        qos = int(values.get('qos', 0))
        username = str(values.get('username', '')).strip()
        password = str(values.get('password', ''))
        if enabled and (not host or not topic):
            raise ValueError('启用 RTK MQTT 时，服务器地址和订阅主题不能为空')
        if not 1 <= port <= 65535:
            raise ValueError('RTK MQTT 端口必须在 1～65535 之间')
        if qos not in (0, 1, 2):
            raise ValueError('RTK MQTT QoS 只能是 0、1 或 2')
        with open(CONFIG_PATH, encoding='utf-8') as stream:
            current = yaml.safe_load(stream)
        target = current.setdefault('calibration', {}).setdefault('rtk_mqtt', {})
        if not password:
            password = str(target.get('password', ''))
        target.update({'enabled': enabled, 'host': host, 'port': port, 'topic': topic,
                       'username': username, 'password': password, 'qos': qos})
        temp_path = CONFIG_PATH + '.rtk.tmp'
        with open(temp_path, 'w', encoding='utf-8', newline='\n') as stream:
            yaml.safe_dump(current, stream, allow_unicode=True, sort_keys=False)
        os.replace(temp_path, CONFIG_PATH)
        CALIBRATION_CONFIG.setdefault('rtk_mqtt', {}).update(target)
        old_client = self.calibration_mqtt_client
        self.calibration_mqtt_client = None
        self.calibration_mqtt_connected = False
        self.calibration_mqtt_state = 'disabled' if not enabled else 'connecting'
        self.calibration_mqtt_error = ''
        if old_client is not None:
            try:
                old_client.loop_stop()
                old_client.disconnect()
            except Exception as exc:
                print(f'[CALIB-RTK] old client close warning: {exc}', flush=True)
        if enabled:
            try:
                self.init_calibration_rtk()
            except Exception as exc:
                self.calibration_mqtt_state = 'error'
                self.calibration_mqtt_error = str(exc)
                raise
        print(f'[CALIB-RTK] config saved enabled={enabled} {host}:{port} topic={topic}',
              flush=True)
        return self.calibration_rtk_status()

    def set_image_save_fps(self, fps):
        fps = float(fps)
        if not 0.1 <= fps <= self.target_fps:
            raise ValueError(f'Image save FPS must be between 0.1 and {self.target_fps:g}')
        with self.image_save_lock:
            self.image_save_fps = fps
            self.image_save_interval = 1.0 / fps
        print(f'[IMAGE_SAVE] rate={fps:g} FPS', flush=True)

    def is_image_saving(self, ip):
        with self.image_save_lock:
            return ip in self.image_saving_ips

    def set_image_saving(self, ip, enabled):
        targets = set(self.active_ips if ip == 'all' else [ip])
        targets.intersection_update(self.active_ips)
        if not targets:
            raise ValueError(f'Unknown camera IP: {ip}')
        with self.image_save_lock:
            if enabled:
                if not self.image_save_session_dir:
                    self.image_save_session_dir = self.image_save_base
                os.makedirs(self.image_save_session_dir, exist_ok=True)
                for target in targets:
                    self.image_saving_ips.add(target)
                    self.image_saved_counts.setdefault(target, 0)
                print(f'[IMAGE_SAVE] start={sorted(targets)} root={self.image_save_session_dir}', flush=True)
            else:
                self.image_saving_ips.difference_update(targets)
                print(f'[IMAGE_SAVE] pause={sorted(targets)}', flush=True)

    def image_save_worker(self):
        last_saved_at = {}
        while self.running:
            now = time.monotonic()
            with self.image_save_lock:
                targets = set(self.image_saving_ips)
                session_dir = self.image_save_session_dir
            if not targets or not session_dir:
                time.sleep(0.1)
                continue
            with self.latest_frame_lock:
                # Save the camera's original decoded output, before detection
                # resize/letterbox and before any web JPEG compression.
                frames = {ip: self.latest_raw_frames.get(ip) for ip in targets}
                sequences = {ip: self.latest_frame_seq.get(ip, 0) for ip in targets}
            for ip, item in frames.items():
                if item is None or now - last_saved_at.get(ip, 0.0) < self.image_save_interval:
                    continue
                seq = sequences[ip]
                if seq == self.image_save_last_seq.get(ip):
                    continue
                cam_id, frame, _frame_ts = item
                safe_camera = ''.join(
                    ch if ch.isalnum() or ch in '-_' else '_' for ch in str(cam_id)) or 'camera'
                stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
                path = os.path.join(
                    session_dir, f'{safe_camera}_{stamp}_{seq:08d}.png')
                # PNG keeps the decoded camera pixels lossless and needs no
                # user-facing image-quality setting. Compression level 1
                # favors write speed while preserving identical pixels.
                ok = cv2.imwrite(path, frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                if ok:
                    self.image_save_last_seq[ip] = seq
                    self.image_saved_counts[ip] = self.image_saved_counts.get(ip, 0) + 1
                    last_saved_at[ip] = now
                else:
                    print(f'[IMAGE_SAVE] write failed: {path}', flush=True)
            time.sleep(0.03)

    def _enumerate_gige(self):
        device_list = MV_CC_DEVICE_INFO_LIST()
        ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE, device_list)
        if ret != 0:
            raise RuntimeError(f'MV_CC_EnumDevices failed ret={ret}')
        devices = []
        seen = set()
        duplicate_count = 0
        for i in range(device_list.nDeviceNum):
            device_ptr = cast(device_list.pDeviceInfo[i], POINTER(MV_CC_DEVICE_INFO))
            sdk_st = device_ptr.contents
            if sdk_st.nTLayerType != MV_GIGE_DEVICE:
                continue
            # The SDK owns the enumeration buffer and may replace it during the
            # next enumeration. Keep an independent copy for CreateHandle.
            st = MV_CC_DEVICE_INFO()
            memmove(byref(st), device_ptr, sizeof(MV_CC_DEVICE_INFO))
            info = st.SpecialInfo.stGigEInfo
            serial = decode_c_string(info.chSerialNumber)
            # Some MVS/network combinations expose the same physical camera
            # once per interface/route. Serial is the stable identity; MAC is
            # used for cameras whose serial field is empty.
            identity = ('serial', serial) if serial else (
                'mac', int(st.nMacAddrHigh), int(st.nMacAddrLow))
            if identity in seen:
                duplicate_count += 1
                continue
            seen.add(identity)
            devices.append({
                'st': st,
                'ip': decode_ip(info.nCurrentIp),
                'serial': serial,
                'user': decode_c_string(info.chUserDefinedName),
                'model': decode_c_string(info.chModelName),
            })
        if duplicate_count:
            print(f'[scan] ignored {duplicate_count} duplicate SDK device record(s)')
        return devices

    def _load_identity_map(self):
        try:
            with open(IDENTITY_MAP_PATH, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_identity_map(self, assignments):
        data = {role: dev['serial'] for role, dev in assignments.items() if dev.get('serial')}
        try:
            with open(IDENTITY_MAP_PATH, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            print(f'[scan] camera mapping saved: {IDENTITY_MAP_PATH}')
        except OSError as exc:
            print(f'[scan] warning: cannot save camera mapping: {exc}')

    def _assign_camera_roles(self, devices):
        if len(devices) < MAX_CAMERAS:
            raise RuntimeError(
                f'Configured for {MAX_CAMERAS} cameras, but only {len(devices)} unique GigE cameras were found')
        role_specs = CAMERA_ROLES[:min(len(devices), MAX_CAMERAS, len(CAMERA_ROLES))]
        if len(devices) > len(role_specs):
            print(f'[scan] warning: found {len(devices)} cameras; only {len(role_specs)} will be used')
        saved = self._load_identity_map()
        unused = list(devices)
        assignments = {}

        def take(role, predicate):
            matches = [d for d in unused if predicate(d)]
            if len(matches) == 1:
                dev = matches[0]
                assignments[role] = dev
                unused.remove(dev)
                return True
            return False

        # Priority: explicit YAML serial -> user-defined name -> saved serial mapping.
        for spec in role_specs:
            role = str(spec['role'])
            serial = str(spec.get('serial', '')).strip()
            if serial:
                take(role, lambda d, value=serial: d['serial'] == value)
        for spec in role_specs:
            role = str(spec['role'])
            if role in assignments:
                continue
            names = {str(x).strip().upper() for x in spec.get('user_names', []) if str(x).strip()}
            if names:
                take(role, lambda d, values=names: d['user'].upper() in values)
        for spec in role_specs:
            role = str(spec['role'])
            if role not in assignments and saved.get(role):
                take(role, lambda d, value=saved[role]: d['serial'] == value)

        # Brand-new unnamed cameras: stable serial-number ordering.
        remaining_roles = [str(x['role']) for x in role_specs if str(x['role']) not in assignments]
        for role, dev in zip(remaining_roles, sorted(unused, key=lambda d: (d['serial'], d['user'], d['ip']))):
            assignments[role] = dev
        if len(assignments) != len(role_specs):
            raise RuntimeError('Could not assign all camera roles')
        return assignments

    def _force_camera_ip(self, dev, target_ip):
        if dev['ip'] == target_ip:
            return True
        cam = MvCamera()
        ret = cam.MV_CC_CreateHandle(dev['st'])
        if ret != 0:
            print(f'[scan] CreateHandle for ForceIP failed serial={dev["serial"]} ret={ret}')
            return False
        try:
            ret = cam.MV_GIGE_ForceIpEx(encode_ip(target_ip), encode_ip('255.255.255.0'), 0)
            if ret != 0:
                print(f'[scan] ForceIP failed serial={dev["serial"]} {dev["ip"]}->{target_ip} ret={ret}')
                return False
            print(f'[scan] ForceIP serial={dev["serial"]} {dev["ip"]}->{target_ip}')
            return True
        finally:
            cam.MV_CC_DestroyHandle()

    def scan_and_init(self):
        # A previous partial attempt may have opened only some cameras. Release
        # all of them before re-enumerating, so retries never occupy themselves.
        for camera in self.cameras:
            camera.close()
        self.cameras.clear()
        self.active_ips = []
        self.ip_to_role = {}
        try:
            found = self._enumerate_gige()
            print(f'[scan] found {len(found)} GigE devices')
            for dev in found:
                print(f'[scan] ip={dev["ip"]} model={dev["model"]} user={dev["user"]} serial={dev["serial"]}')
            assignments = self._assign_camera_roles(found)
            role_specs = {str(x['role']): x for x in CAMERA_ROLES}
            if AUTO_FORCE_IP:
                # Move every camera whose address must change to a genuinely
                # unused staging address first.  The old 200+role algorithm
                # could select another camera's final/current address and fail
                # with MV_E_UDP_RECV_DATA or MV_E_IP_CONFLICT.
                staged = {}
                occupied_ips = {str(d['ip']) for d in found}
                final_ips = {str(role_specs[role]['ip']) for role in assignments}
                reserved_ips = occupied_ips | final_ips
                for role, dev in assignments.items():
                    target_ip = str(role_specs[role]['ip'])
                    if dev['ip'] == target_ip:
                        staged[role] = dev
                        continue
                    target_prefix = '.'.join(str(role_specs[role]['ip']).split('.')[:3])
                    staging_ip = next(
                        (f'{target_prefix}.{host}' for host in range(254, 239, -1)
                         if f'{target_prefix}.{host}' not in reserved_ips),
                        None,
                    )
                    if staging_ip is None:
                        raise RuntimeError(f'No unused staging IP is available in {target_prefix}.0/24')
                    reserved_ips.add(staging_ip)
                    if not self._force_camera_ip(dev, staging_ip):
                        return False
                    staged[role] = dict(dev, ip=staging_ip)
                time.sleep(1.0)
                refreshed = {d['serial']: d for d in self._enumerate_gige()}
                missing = [dev['serial'] for dev in staged.values() if dev['serial'] not in refreshed]
                if missing:
                    raise RuntimeError(f'Cameras disappeared after staging IP update: {missing}')
                staged = {role: refreshed[dev['serial']] for role, dev in staged.items()}
                for role, dev in staged.items():
                    target_ip = str(role_specs[role]['ip'])
                    if not self._force_camera_ip(dev, target_ip):
                        return False
                time.sleep(1.0)
                refreshed = {d['serial']: d for d in self._enumerate_gige()}
                missing = [dev['serial'] for dev in assignments.values() if dev['serial'] not in refreshed]
                if missing:
                    raise RuntimeError(f'Cameras disappeared after final IP update: {missing}')
                assignments = {role: refreshed[dev['serial']] for role, dev in assignments.items()}
            self._save_identity_map(assignments)
        except Exception as exc:
            print(f'[scan] automatic camera assignment failed: {exc}')
            return False

        opened_roles = []
        for role in [str(x['role']) for x in CAMERA_ROLES if str(x['role']) in assignments]:
            spec = role_specs[role]
            ip = str(spec['ip'])
            dev = assignments[role]
            st = dev['st']
            cam_id = str(spec.get('name') or role)
            if not MvCamera.MV_CC_IsDeviceAccessible(st, MV_ACCESS_Control):
                print(f'[scan] {cam_id} serial={dev.get("serial", "")} ip={dev.get("ip", ip)} '
                      '不可控制：相机被其他进程/MVS 客户端占用，或网络不可达', flush=True)
                continue
            cam = ColorCameraDevice(st, cam_id, ip, CAMERA_CONFIG)
            if cam.open():
                self.cameras.append(cam)
                opened_roles.append(role)
            else:
                print(f'[scan] {cam_id} open failed; SDK resources have been released', flush=True)
        if len(self.cameras) != len(assignments):
            print(f'[scan] only opened {len(self.cameras)}/{len(assignments)} cameras; '
                  'closing the partial set and retrying all cameras', flush=True)
            for camera in self.cameras:
                camera.close()
            self.cameras.clear()
            self.active_ips = []
            self.ip_to_role = {}
            return False
        self.active_ips = [cam.cam_ip for cam in self.cameras]
        self.ip_to_role = {str(role_specs[role]['ip']): role for role in opened_roles}
        self.cam_to_save_key = {str(role_specs[role].get('name') or role): role for role in opened_roles}
        print(f'[scan] opened {len(self.cameras)}/{len(assignments)} color cameras roles={opened_roles}')
        return bool(self.cameras)

    def toggle_camera_save(self, key):
        key = key.lower()
        cam_id = self.save_key_to_cam.get(key)
        if cam_id is None:
            return False
        with self.video_save_lock:
            session = self.video_save_sessions.get(cam_id)
            if session and session.get('active'):
                elapsed = int(time.monotonic() - session['start'])
                session['active'] = False
                writer = session.get('writer')
                if writer is not None:
                    writer.release()
                    session['writer'] = None
                print(f'[VIDEO_SAVE] {key}=CAM_{cam_id} OFF elapsed={elapsed}s frames={session.get("frames", 0)} file={session.get("path")}')
                if not any(s.get('active') for s in self.video_save_sessions.values()):
                    print(f'[VIDEO_SAVE] session closed root={self.video_save_current_root}')
                    self.video_save_current_root = None
            else:
                if not any(s.get('active') for s in self.video_save_sessions.values()) or not self.video_save_current_root:
                    stamp = time.strftime('%Y%m%d_%H%M%S')
                    self.video_save_current_root = os.path.join(self.video_save_base, stamp)
                    os.makedirs(self.video_save_current_root, exist_ok=True)
                    print(f'[VIDEO_SAVE] new session root={self.video_save_current_root}')
                root = self.video_save_current_root
                cam_dir = os.path.join(root, cam_id)
                os.makedirs(cam_dir, exist_ok=True)
                path = os.path.join(cam_dir, f'CAM_{cam_id}_{time.strftime("%Y%m%d_%H%M%S")}.mp4')
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(path, fourcc, float(self.target_fps), (self.video_save_w, self.video_save_h), True)
                if not writer.isOpened():
                    print(f'[VIDEO_SAVE] failed to open writer: {path}', flush=True)
                    return True
                self.video_save_sessions[cam_id] = {'active': True, 'root': root, 'start': time.monotonic(), 'frames': 0, 'path': path, 'writer': writer}
                print(f'[VIDEO_SAVE] {key}=CAM_{cam_id} ON file={path} fps={self.target_fps} size={self.video_save_w}x{self.video_save_h}')
        return True

    def active_save_summary(self):
        with self.video_save_lock:
            active = [cam for cam, s in self.video_save_sessions.items() if s.get('active')]
        return ','.join(sorted(active)) if active else 'OFF'

    def handle_save_command(self, cmd):
        tokens = [t.strip().lower() for t in cmd.replace(',', ' ').replace('，', ' ').split() if t.strip()]
        if not tokens:
            return False
        if tokens in (['h'], ['help'], ['savehelp']):
            mapping = ', '.join(f'{key}=CAM_{cam}' for key, cam in sorted(self.save_key_to_cam.items()))
            keys = ' '.join(sorted(self.save_key_to_cam))
            print(f'[VIDEO_SAVE] commands: {mapping}')
            print(f'[VIDEO_SAVE] multi: {keys} | all/saveall=start all | stopall/offall=stop all')
            print(f'[VIDEO_SAVE] active={self.active_save_summary()}')
            return True
        if tokens in (['all'], ['saveall']):
            active = set(cam for cam, s in self.video_save_sessions.items() if s.get('active'))
            for key, cam_id in sorted(self.save_key_to_cam.items()):
                if cam_id not in active:
                    self.toggle_camera_save(key)
            print(f'[VIDEO_SAVE] active={self.active_save_summary()}')
            return True
        if tokens in (['stopall'], ['offall']):
            active = [cam for cam, s in self.video_save_sessions.items() if s.get('active')]
            for cam_id in active:
                self.toggle_camera_save(self.cam_to_save_key.get(cam_id, cam_id))
            print(f'[VIDEO_SAVE] active={self.active_save_summary()}')
            return True
        if all(t in self.save_key_to_cam for t in tokens):
            for t in tokens:
                self.toggle_camera_save(t)
            print(f'[VIDEO_SAVE] active={self.active_save_summary()}')
            return True
        return False

    def write_video_frame(self, cam_id, frame):
        normalized = str(cam_id).replace('CAM_', '')
        with self.video_save_lock:
            session = self.video_save_sessions.get(normalized)
            if not session or not session.get('active'):
                return 0
            writer = session.get('writer')
            if writer is None:
                return 0
            try:
                writer.write(frame)
                session['frames'] = session.get('frames', 0) + 1
                self.video_saved_frames += 1
                return int(session['frames'])
            except Exception as exc:
                self.video_save_dropped += 1
                print(f'[VIDEO_SAVE] write failed CAM_{normalized}: {exc}', flush=True)
                return 0

    def release_all_video_writers(self):
        with self.video_save_lock:
            for cam_id, session in self.video_save_sessions.items():
                writer = session.get('writer')
                if writer is not None:
                    writer.release()
                    session['writer'] = None
                    session['active'] = False
                    print(f'[VIDEO_SAVE] released CAM_{cam_id} frames={session.get("frames", 0)} file={session.get("path")}', flush=True)

    def single_camera_worker(self, cam):
        print(f'Camera worker started: {cam.cam_ip}')
        while self.running:
            bgr = cam.get_bgr_frame()
            if bgr is not None:
                ts = time.perf_counter()
                if self.resize_mode == 'letterbox':
                    det_frame, resize_info = letterbox_frame(
                        bgr, self.det_w, self.det_h, self.resize_pad_value)
                else:
                    det_frame = cv2.resize(bgr, (self.det_w, self.det_h), interpolation=cv2.INTER_AREA)
                    resize_info = {
                        'source_width': bgr.shape[1], 'source_height': bgr.shape[0],
                        'active_width': self.det_w, 'active_height': self.det_h,
                        'pad_x': 0, 'pad_y': 0,
                    }
                with self.resize_log_lock:
                    if cam.cam_ip not in self.resize_logged_cameras:
                        self.resize_logged_cameras.add(cam.cam_ip)
                        print(
                            f'[RESIZE] {cam.cam_id} mode={self.resize_mode} '
                            f'source={resize_info["source_width"]}x{resize_info["source_height"]} '
                            f'active={resize_info["active_width"]}x{resize_info["active_height"]} '
                            f'canvas={self.det_w}x{self.det_h} '
                            f'pad=({resize_info["pad_x"]},{resize_info["pad_y"]})',
                            flush=True,
                        )
                with self.latest_frame_lock:
                    last_ts = self.camera_fps_last_ts.get(cam.cam_ip)
                    if last_ts is not None and ts > last_ts:
                        intervals = self.camera_fps_times.setdefault(cam.cam_ip, [])
                        intervals.append(ts - last_ts)
                        if len(intervals) > 30:
                            intervals.pop(0)
                    self.camera_fps_last_ts[cam.cam_ip] = ts
                    self.latest_raw_frames[cam.cam_ip] = (cam.cam_id, bgr, ts)
                    self.latest_frames[cam.cam_ip] = (cam.cam_id, det_frame, ts)
                    self.latest_frame_seq[cam.cam_ip] = self.latest_frame_seq.get(cam.cam_ip, 0) + 1
            time.sleep(0.001)

    def detection_worker(self):
        last_sequences = {}
        output_times = []
        last_inference_at = 0.0
        while self.running:
            if not self.detection_enabled.is_set():
                time.sleep(0.05)
                continue
            remaining = self.inference_interval - (time.perf_counter() - last_inference_at)
            if remaining > 0:
                time.sleep(min(remaining, 0.01))
                continue
            batch = []
            batch_info = []
            with self.latest_frame_lock:
                for ip in self.active_ips:
                    item = self.latest_frames.get(ip)
                    seq = self.latest_frame_seq.get(ip, 0)
                    if item is None or seq == last_sequences.get(ip, -1):
                        continue
                    cam_id, det_frame, frame_ts = item
                    batch.append(det_frame.copy())
                    batch_info.append((cam_id, ip, seq, frame_ts))
                    last_sequences[ip] = seq
            if not batch:
                time.sleep(0.005)
                continue
            try:
                last_inference_at = time.perf_counter()
                results = self.model(batch, conf=self.conf_thresh, verbose=False, device=self.device, imgsz=self.detector_imgsz)
                output_times.append(time.perf_counter())
                if len(output_times) > 30:
                    output_times.pop(0)
                if len(output_times) >= 2:
                    self.inference_fps = (len(output_times) - 1) / max(1e-6, output_times[-1] - output_times[0])
                dets = {}
                for i, result in enumerate(results):
                    cam_id, ip, seq, frame_ts = batch_info[i]
                    overlays = []
                    detections = []
                    role = self.cam_to_save_key.get(cam_id, cam_id)
                    spec = next((x for x in CAMERA_ROLES if str(x['role']) == role), {})
                    intrinsics = spec.get('intrinsics', {})
                    if result.boxes is not None and len(result.boxes) > 0:
                        xyxy = result.boxes.xyxy.cpu().numpy()
                        confs = result.boxes.conf.cpu().numpy()
                        classes = result.boxes.cls.cpu().numpy()
                        for j in range(len(xyxy)):
                            class_id = int(classes[j])
                            class_name = str(result.names.get(class_id, class_id))
                            overlays.append((j + 1, tuple(map(int, xyxy[j])),
                                             round(float(confs[j]), 3), class_name))
                            fx = float(intrinsics.get('fx', 0.0))
                            fy = float(intrinsics.get('fy', 0.0))
                            cx = float(intrinsics.get('cx', self.det_w / 2.0))
                            cy = float(intrinsics.get('cy', self.det_h / 2.0))
                            if fx <= 0 or fy <= 0:
                                raise ValueError(f'Camera {role} intrinsics fx/fy must be positive')
                            target_x = (float(xyxy[j][0]) + float(xyxy[j][2])) / 2.0
                            target_y = (float(xyxy[j][1]) + float(xyxy[j][3])) / 2.0
                            orientation = self.calibration.camera_orientation(role)
                            target_ray = pixel_to_world_ray(
                                target_x, target_y, intrinsics,
                                orientation['azimuth_deg'], orientation['elevation_deg'],
                                orientation['roll_deg'],
                            )
                            target_azimuth, target_elevation = ray_to_angles(target_ray)
                            detections.append({
                                'target_id': j + 1,
                                'class_id': class_id,
                                'class_name': class_name,
                                'confidence': round(float(confs[j]), 4),
                                'bbox': [int(x) for x in xyxy[j]],
                                'azimuth_deg': round(target_azimuth, 4),
                                'elevation_deg': round(target_elevation, 4),
                            })
                    detections, suppressed = self.fixed_background_suppressor.filter(
                        role, detections)
                    kept_target_ids = {
                        int(detection['target_id']) for detection in detections}
                    overlays = [
                        overlay for overlay in overlays
                        if int(overlay[0]) in kept_target_ids]
                    if suppressed:
                        self.fp_suppressed_total += len(suppressed)
                        self.fp_suppressed_by_role[role] = (
                            self.fp_suppressed_by_role.get(role, 0) + len(suppressed))
                        now = time.monotonic()
                        if now - self.fp_suppression_log_times.get(role, 0.0) >= 5.0:
                            item = suppressed[0]
                            detection = item['detection']
                            print(
                                f'[FP_SUPPRESS] {role} fixed background '
                                f'center=({item["center_x"]:.1f},{item["center_y"]:.1f}) '
                                f'conf={float(detection.get("confidence", 0.0)):.3f} '
                                f'hits={item["hits"]} duration={item["duration_sec"]:.1f}s '
                                f'filtered_now={len(suppressed)} '
                                f'total={self.fp_suppressed_by_role[role]}',
                                flush=True,
                            )
                            self.fp_suppression_log_times[role] = now
                    for detection in detections:
                        bbox = detection['bbox']
                        target_x = (float(bbox[0]) + float(bbox[2])) / 2.0
                        target_y = (float(bbox[1]) + float(bbox[3])) / 2.0
                        # Only retained detections enter angle comparison/calibration.
                        # RTK freshness controls pairing, not visual angle calculation.
                        self.calibration.measure_pixel(
                            role, target_x, target_y, intrinsics, 'auto')
                    calibration_status = self.calibration.status()
                    if (calibration_status['active'] and calibration_status['mode'] == 'auto'
                            and role == calibration_status.get('selected_role')):
                        auto_class = str(CALIBRATION_CONFIG.get('auto_class_name', '')).strip().casefold()
                        candidates = [d for d in detections
                                      if not auto_class or str(d['class_name']).casefold() == auto_class]
                        if len(candidates) == 1:
                            bbox = candidates[0]['bbox']
                            try:
                                self.calibration.add_pixel_sample(
                                    role, (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0,
                                    spec['intrinsics'], 'auto')
                            except ValueError as exc:
                                if 'fresh RTK' not in str(exc):
                                    print(f'[CALIB] auto sample skipped: {exc}', flush=True)
                    dets[ip] = (seq, time.monotonic(), overlays)
                    if detections or self.publish_empty:
                        correction = self.calibration.correction(role)
                        orientation = self.calibration.camera_orientation(role)
                        manual = self.calibration.manual_corrections.get(role, {})
                        payload = {
                            'type': 'detection', 'device_id': str(DEVICE_LOCATION.get('device_id', '')),
                            'camera': role, 'camera_id': str(spec.get('camera_id', '')),
                            'camera_name': cam_id, 'camera_ip': ip,
                            'lens': spec.get('lens', {}),
                            'orientation': {
                                'azimuth_deg': orientation['azimuth_deg'],
                                'elevation_deg': orientation['elevation_deg'],
                                'device_heading_deg': self.calibration.device_heading_deg,
                                'fit_correction': correction,
                                'manual_correction': manual,
                            },
                            'device_location': DEVICE_LOCATION,
                            'timestamp': time.time(), 'frame_timestamp': frame_ts,
                            'count': len(detections), 'detections': detections,
                        }
                        self.publish_detection(payload)
                with self.detection_lock:
                    self.latest_detections.update(dets)
            except Exception as exc:
                print(f'[DET] inference failed: {exc}', flush=True)
                time.sleep(0.05)

    def _runtime_status(self, ip, frame_ts, intervals):
        camera_fps = (len(intervals) / sum(intervals)) if intervals and sum(intervals) > 0 else 0.0
        age_ms = int((time.perf_counter() - frame_ts) * 1000) if frame_ts else -1
        if self.communication_mode == 'mqtt':
            communication_status = f'MQTT {"在线" if self.mqtt_connected else "离线"}'
        else:
            if self.zmq_bridge and self.zmq_bridge.reporting_enabled:
                communication_status = 'ZMQ 上报中'
            elif self.zmq_bridge and self.zmq_bridge.ready:
                communication_status = 'ZMQ 等待START'
            else:
                communication_status = 'ZMQ 未启动'
        fp_count = self.fp_suppressed_by_role.get(self.ip_to_role.get(ip, ''), 0)
        return (f'采集 {camera_fps:.1f} FPS | 推理 {self.inference_fps:.1f} FPS | '
                f'延迟 {age_ms}ms | 固定虚警过滤 {fp_count} | {communication_status}')

    def runtime_camera_statuses(self):
        """Return lightweight status text without copying or resizing images."""
        with self.latest_frame_lock:
            timestamps = {ip: (self.latest_frames.get(ip) or (None, None, None))[2]
                          for ip in self.active_ips}
            fps_data = {ip: list(values) for ip, values in self.camera_fps_times.items()}
        return {ip: self._runtime_status(ip, timestamps.get(ip), fps_data.get(ip, []))
                for ip in self.active_ips}

    def record_report(self, protocol, endpoint, payload):
        """Keep a small, thread-safe snapshot of messages actually handed to a transport."""
        reported_at = time.time()
        if protocol == 'mqtt':
            target_count = int(payload.get('count', 0)) if isinstance(payload, dict) else 0
        else:
            body = payload.get('payload', {}) if isinstance(payload, dict) else {}
            target_count = int(body.get('count', 0)) if isinstance(body, dict) else 0
        with self.report_lock:
            self.report_sequence += 1
            self.report_history.appendleft({
                'sequence': self.report_sequence,
                'protocol': str(protocol).upper(),
                'endpoint': str(endpoint),
                'reported_at': reported_at,
                'reported_at_iso': datetime.fromtimestamp(reported_at).astimezone().isoformat(
                    timespec='milliseconds'),
                'target_count': target_count,
                'payload': payload,
            })

    def communication_report_status(self):
        with self.report_lock:
            messages = list(self.report_history)
        if self.communication_mode == 'mqtt':
            state = 'online' if self.mqtt_connected else 'offline'
            endpoint = f'mqtt://{self.mqtt_host}:{self.mqtt_port}/{self.mqtt_detection_topic}'
            failures = self.mqtt_publish_failures
            reporting = self.detection_enabled.is_set() and self.mqtt_connected
            mqtt_log = self.mqtt_report_logger.status()
        else:
            bridge = self.zmq_bridge
            endpoint = bridge.pub_endpoint if bridge is not None else ''
            failures = bridge.send_failures if bridge is not None else 0
            reporting = bool(bridge and bridge.reporting_enabled)
            state = ('reporting' if reporting else 'waiting' if bridge and bridge.ready else 'offline')
            mqtt_log = {'enabled': False, 'count': 0, 'path': '', 'filename': ''}
        return {
            'mode': self.communication_mode,
            'state': state,
            'reporting': reporting,
            'endpoint': endpoint,
            'failures': failures,
            'total_reported': self.report_sequence,
            'mqtt_log': mqtt_log,
            'messages': messages,
        }

    def render_debug_view(self, ip):
        """Render only the requested camera; web requests must not process all four."""
        if ip not in self.active_ips:
            return None
        with self.latest_frame_lock:
            item = self.latest_frames.get(ip)
            intervals = list(self.camera_fps_times.get(ip, []))
        with self.detection_lock:
            detection = self.latest_detections.get(ip)

        preview_w = max(320, int(DEBUG_CONFIG.get('preview_width', 640)))
        preview_h = max(240, int(DEBUG_CONFIG.get('preview_height', 480)))
        if item is None:
            fitted = np.zeros((preview_h, preview_w, 3), dtype=np.uint8)
            frame_ts = None
            source_h, source_w = self.det_h, self.det_w
        else:
            _cam_id, source, frame_ts = item
            source_h, source_w = source.shape[:2]
            # Browser preview is intentionally small. Resize before drawing so
            # no full-resolution frame copy is needed for UI-only work.
            fitted = cv2.resize(source, (preview_w, preview_h), interpolation=cv2.INTER_AREA)
        if detection and time.monotonic() - detection[1] <= 2.0:
            scale_x = preview_w / max(1, source_w)
            scale_y = preview_h / max(1, source_h)
            for det_id, bbox, confidence, class_name in detection[2]:
                x1, y1, x2, y2 = bbox
                x1, x2 = int(x1 * scale_x), int(x2 * scale_x)
                y1, y2 = int(y1 * scale_y), int(y2 * scale_y)
                cv2.rectangle(fitted, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f'{class_name} #{det_id} {confidence:.2f}'
                cv2.putText(fitted, label, (x1, max(20, y1 - 7)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        status = self._runtime_status(ip, frame_ts, intervals)
        return fitted, status

    def raw_camera_frame(self, ip):
        """Return the selected camera's unannotated acquisition frame."""
        if ip not in self.active_ips:
            return None
        with self.latest_frame_lock:
            item = self.latest_raw_frames.get(ip)
        return item[1] if item is not None else None

    def raw_camera_size(self, ip):
        with self.latest_frame_lock:
            item = self.latest_raw_frames.get(ip)
        if item is not None:
            height, width = item[1].shape[:2]
            return int(width), int(height)
        cam = next((camera for camera in self.cameras if camera.cam_ip == ip), None)
        return (int(cam.width), int(cam.height)) if cam is not None else (0, 0)

    def raw_normalized_to_detection(self, ip, nx, ny):
        """Map a click on the raw camera frame into the detection canvas."""
        nx = min(1.0, max(0.0, float(nx)))
        ny = min(1.0, max(0.0, float(ny)))
        raw_w, raw_h = self.raw_camera_size(ip)
        raw_w = raw_w or int(CAMERA_CONFIG.get('width', self.det_w))
        raw_h = raw_h or int(CAMERA_CONFIG.get('height', self.det_h))
        if self.resize_mode == 'letterbox':
            active_w, active_h, pad_x, pad_y, _scale = letterbox_dimensions(
                raw_w, raw_h, self.det_w, self.det_h)
            return pad_x + nx * active_w, pad_y + ny * active_h
        return nx * self.det_w, ny * self.det_h

    def detection_to_raw_normalized(self, ip, x, y):
        """Map a detection-canvas point back onto the raw camera image."""
        raw_w, raw_h = self.raw_camera_size(ip)
        raw_w = raw_w or int(CAMERA_CONFIG.get('width', self.det_w))
        raw_h = raw_h or int(CAMERA_CONFIG.get('height', self.det_h))
        if self.resize_mode == 'letterbox':
            active_w, active_h, pad_x, pad_y, _scale = letterbox_dimensions(
                raw_w, raw_h, self.det_w, self.det_h)
            nx = (float(x) - pad_x) / max(1, active_w)
            ny = (float(y) - pad_y) / max(1, active_h)
        else:
            nx = float(x) / max(1, self.det_w)
            ny = float(y) / max(1, self.det_h)
        return min(1.0, max(0.0, nx)), min(1.0, max(0.0, ny))

    def optical_center_marker(self, ip):
        role = self.ip_to_role.get(ip)
        spec = next((item for item in CAMERA_ROLES if str(item.get('role')) == role), {})
        intrinsics = spec.get('intrinsics', {})
        x = float(intrinsics.get('cx', self.det_w / 2.0))
        y = float(intrinsics.get('cy', self.det_h / 2.0))
        nx, ny = self.detection_to_raw_normalized(ip, x, y)
        raw_w, raw_h = self.raw_camera_size(ip)
        return {'nx': nx, 'ny': ny, 'x': nx * raw_w, 'y': ny * raw_h,
                'detection_x': x, 'detection_y': y}

    def runtime_camera_markers(self, ip):
        """Return recent YOLO centers in raw-image normalized coordinates."""
        with self.detection_lock:
            detection = self.latest_detections.get(ip)
        if not detection or time.monotonic() - detection[1] > 2.0:
            return []
        role = self.ip_to_role.get(ip)
        spec = next((item for item in CAMERA_ROLES if str(item.get('role')) == role), {})
        intrinsics = spec.get('intrinsics', {})
        fx = float(intrinsics.get('fx', 0.0))
        fy = float(intrinsics.get('fy', 0.0))
        cx = float(intrinsics.get('cx', self.det_w / 2.0))
        cy = float(intrinsics.get('cy', self.det_h / 2.0))
        markers = []
        for target_id, bbox, confidence, class_name in detection[2]:
            x = (float(bbox[0]) + float(bbox[2])) / 2.0
            y = (float(bbox[1]) + float(bbox[3])) / 2.0
            nx, ny = self.detection_to_raw_normalized(ip, x, y)
            markers.append({
                'target_id': target_id, 'class_name': class_name,
                'confidence': confidence, 'nx': nx, 'ny': ny,
                'dx': x - cx, 'dy': cy - y,
                'relative_azimuth_deg': math.degrees(math.atan2(x - cx, fx)) if fx > 0 else 0.0,
                'relative_elevation_deg': math.degrees(math.atan2(cy - y, fy)) if fy > 0 else 0.0,
            })
        return markers

    def render_debug_views(self):
        # Kept for the legacy Tk helper; the HTML endpoints use one-camera
        # rendering above so four simultaneous previews do not multiply work.
        return {ip: item for ip in self.active_ips
                if (item := self.render_debug_view(ip)) is not None}

    def init_mqtt(self):
        if mqtt is None:
            raise RuntimeError('paho-mqtt is not installed. Run: pip install -r requirements.txt')
        try:
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                                 client_id=str(MQTT_CONFIG.get('client_id', socket.gethostname())))
        except (AttributeError, TypeError):
            client = mqtt.Client(client_id=str(MQTT_CONFIG.get('client_id', socket.gethostname())))
        username = str(MQTT_CONFIG.get('username', '')).strip()
        if username:
            client.username_pw_set(username, str(MQTT_CONFIG.get('password', '')))
        client.reconnect_delay_set(min_delay=1, max_delay=30)
        client.on_connect = lambda _c, _u, _f, reason, *args: self._mqtt_connection_changed(reason)
        client.on_disconnect = lambda _c, _u, *args: setattr(self, 'mqtt_connected', False)
        client.on_message = self._on_mqtt_message
        client.connect_async(self.mqtt_host, self.mqtt_port, keepalive=30)
        client.loop_start()
        self.mqtt_client = client
        print(f'[MQTT] connecting {self.mqtt_host}:{self.mqtt_port}')

    def _mqtt_connection_changed(self, reason):
        try:
            self.mqtt_connected = int(reason) == 0
        except (TypeError, ValueError):
            self.mqtt_connected = reason == 0
        print(f'[MQTT] connected={self.mqtt_connected} reason={reason}')
        if self.mqtt_connected:
            for topic in self.mqtt_subscribe_topics:
                self.mqtt_client.subscribe(topic, qos=self.mqtt_qos)
                print(f'[MQTT] subscribed topic={topic} qos={self.mqtt_qos}')

    def _on_mqtt_message(self, _client, _userdata, message):
        payload = message.payload.decode('utf-8', errors='replace')
        print(f'[MQTT] received topic={message.topic} payload={payload}')

    def publish_mqtt(self, topic, payload, retain=False):
        if self.mqtt_client is None:
            return False
        payload_text = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
        result = self.mqtt_client.publish(topic, payload_text,
                                          qos=self.mqtt_qos, retain=retain)
        if result.rc != mqtt.MQTT_ERR_SUCCESS:
            self.mqtt_publish_failures += 1
            return False
        self.record_report('mqtt', topic, payload)
        try:
            previous_count = self.mqtt_report_logger.count
            path = self.mqtt_report_logger.append(topic, payload_text, retain)
            if path and previous_count == 0:
                print(f'[MQTT_LOG] saving reports to {path}', flush=True)
        except OSError as exc:
            print(f'[MQTT_LOG] write failed: {exc}', flush=True)
        return True

    def init_zmq(self):
        if ZmqDetectionBridge is None:
            raise RuntimeError('pyzmq is not installed. Run: pip install -r requirements_linux.txt')
        self.zmq_bridge = ZmqDetectionBridge(
            ZMQ_CONFIG, on_command=self._on_zmq_command,
            on_publish=lambda frame: self.record_report('zmq', self.zmq_bridge.pub_endpoint, frame))
        self.zmq_bridge.start()

    def _on_zmq_command(self, command):
        name = str(command.get('cmd', '')).strip().lower()
        if name == 'shutdown':
            self.set_detection_enabled(False, 'zmq shutdown')
            print('[ZMQ-CMD] detection stopped; camera preview remains active', flush=True)
        elif name == 'start':
            self.start_event.set()
            self.set_detection_enabled(True, 'zmq start')
            print('[ZMQ-CMD] start accepted; YOLO detection enabled', flush=True)
        elif name == 'reset':
            self.set_detection_enabled(False, 'zmq reset')
            self.calibration.reset()
            self.fixed_background_suppressor.clear()
            self.fp_suppressed_total = 0
            self.fp_suppressed_by_role.clear()
            print('[ZMQ-CMD] reset accepted; detection and calibration cleared', flush=True)
        else:
            print(f'[ZMQ-CMD] unknown command: {name or command}', flush=True)

    def set_detection_enabled(self, enabled, source='local'):
        if enabled:
            self.detection_enabled.set()
            if self.zmq_bridge is not None:
                self.zmq_bridge.start_reporting()
        else:
            self.detection_enabled.clear()
            with self.detection_lock:
                self.latest_detections.clear()
            if self.zmq_bridge is not None:
                self.zmq_bridge.stop_reporting(source)
        print(f'[APP] detection={"ON" if enabled else "OFF"} source={source}', flush=True)

    def init_communication(self):
        if self.communication_mode == 'mqtt':
            self.init_mqtt()
        else:
            self.init_zmq()

    def init_calibration_rtk(self):
        rtk_config = CALIBRATION_CONFIG.get('rtk_mqtt', {})
        if not bool(rtk_config.get('enabled', False)):
            self.calibration_mqtt_connected = False
            self.calibration_mqtt_state = 'disabled'
            print('[CALIB] RTK MQTT disabled', flush=True)
            return
        if mqtt is None:
            raise RuntimeError('paho-mqtt is required for RTK calibration')
        host = str(rtk_config.get('host', '127.0.0.1'))
        port = int(rtk_config.get('port', 1883))
        topic = str(rtk_config.get('topic', 'detection/rtk'))
        client_id = f'color-calibration-{socket.gethostname()}-{os.getpid()}'
        try:
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
        except (AttributeError, TypeError):
            client = mqtt.Client(client_id=client_id)
        username = str(rtk_config.get('username', '')).strip()
        if username:
            client.username_pw_set(username, str(rtk_config.get('password', '')))

        def connected(c, _u, _f, reason, *_args):
            try:
                ok = int(reason) == 0
            except (TypeError, ValueError):
                ok = reason == 0
            if self.calibration_mqtt_client is c:
                self.calibration_mqtt_connected = ok
                self.calibration_mqtt_state = 'connected' if ok else 'error'
                self.calibration_mqtt_error = '' if ok else str(reason)
            if ok:
                c.subscribe(topic, qos=int(rtk_config.get('qos', 0)))
            print(f'[CALIB-RTK] connected={ok} topic={topic}', flush=True)

        def disconnected(c, _u, *args):
            if self.calibration_mqtt_client is c:
                self.calibration_mqtt_connected = False
                self.calibration_mqtt_state = 'disconnected'
                self.calibration_mqtt_error = str(args[-1]) if args else ''

        def received(_c, _u, message):
            received_at = time.time()
            raw_text = message.payload.decode('utf-8', errors='replace')
            record = {
                'received_at': received_at,
                'received_at_iso': datetime.fromtimestamp(received_at).astimezone().isoformat(
                    timespec='milliseconds'),
                'mqtt_topic': message.topic,
                'mqtt_qos': int(message.qos),
                'mqtt_retain': bool(message.retain),
                'raw_payload': raw_text,
                'payload': None,
                'points': [],
            }
            try:
                payload = json.loads(raw_text)
                record['payload'] = payload
                for point in extract_rtk_points(payload):
                    results = self.calibration.update_rtk(point)
                    record['points'].append({'input': point, 'by_role': results})
                    selected = self.calibration.status().get('selected_role')
                    result = results.get(selected) or next(iter(results.values()))
                    print(f'[CALIB-RTK] camera={selected} az={result["azimuth_deg"]:.3f} '
                          f'el={result["elevation_deg"]:.3f} dist={result["distance_m"]:.1f}m',
                          flush=True)
            except Exception as exc:
                record['error'] = str(exc)
                print(f'[CALIB-RTK] invalid packet: {exc}', flush=True)
            finally:
                try:
                    self.append_rtk_log(record)
                except Exception as exc:
                    print(f'[CALIB-RTK] log write failed: {exc}', flush=True)

        client.on_connect = connected
        client.on_disconnect = disconnected
        client.on_message = received
        self.calibration_mqtt_client = client
        self.calibration_mqtt_connected = False
        self.calibration_mqtt_state = 'connecting'
        self.calibration_mqtt_error = ''
        client.connect_async(host, port, keepalive=30)
        client.loop_start()
        print(f'[CALIB-RTK] connecting {host}:{port} topic={topic}', flush=True)

    def publish_detection(self, payload):
        if self.communication_mode == 'mqtt':
            return self.publish_mqtt(self.mqtt_detection_topic, payload)
        if self.zmq_bridge is None:
            return False
        self.zmq_bridge.publish_detections(payload.get('detections', []))
        return True

    def cmd_listener(self):
        mapping = ', '.join(f'{key}=CAM_{cam}' for key, cam in sorted(self.save_key_to_cam.items()))
        print(f'[VIDEO_SAVE] Manual video save enabled: {mapping}, all, stopall, h=help', flush=True)
        print(f'[VIDEO_SAVE] background command file: {self.save_cmd_file}', flush=True)
        print('[VIDEO_SAVE] write commands into color3_save_cmd.txt when running headless', flush=True)
        stdin_eof = False
        while self.running:
            # 1) Foreground interactive command, when launched in a real terminal.
            if not stdin_eof:
                try:
                    import select
                    readable, _, _ = select.select([sys.stdin], [], [], 0.1)
                    if readable:
                        cmd = sys.stdin.readline()
                        if cmd == '':
                            stdin_eof = True
                        else:
                            cmd = cmd.strip()
                            if cmd:
                                if cmd.lower() in ('q', 'quit', 'exit'):
                                    self.running = False
                                    break
                                if not self.handle_save_command(cmd):
                                    print(f'[CMD] unknown command: {cmd}. Type h for help.', flush=True)
                except Exception:
                    stdin_eof = True
            else:
                time.sleep(0.1)

            # 2) Background-safe command file. Last non-empty line is executed once.
            try:
                if os.path.exists(self.save_cmd_file):
                    mtime = os.path.getmtime(self.save_cmd_file)
                    if mtime > self.save_cmd_last_mtime:
                        self.save_cmd_last_mtime = mtime
                        with open(self.save_cmd_file, 'r', encoding='utf-8', errors='ignore') as f:
                            lines = [x.strip() for x in f.readlines() if x.strip()]
                        if lines:
                            cmd = lines[-1]
                            print(f'[VIDEO_SAVE] file command: {cmd}', flush=True)
                            if cmd.lower() in ('q', 'quit', 'exit'):
                                self.running = False
                                break
                            if not self.handle_save_command(cmd):
                                print(f'[CMD] unknown file command: {cmd}. Type h for help.', flush=True)
            except Exception as exc:
                print(f'[VIDEO_SAVE] command file error: {exc}', flush=True)
                time.sleep(0.5)

    def start_mediamtx(self):
        # Reuse existing MediaMTX if already running, otherwise start our bundled one.
        if os.name != 'nt':
            try:
                r = subprocess.run(['pgrep', '-f', '[m]ediamtx'], capture_output=True, text=True)
                if r.returncode == 0 and r.stdout.strip():
                    print(f'MediaMTX already running pid={r.stdout.strip()}')
                    return
            except Exception:
                pass
        if not os.path.exists(MEDIAMTX_PATH):
            print(f'MediaMTX not found: {MEDIAMTX_PATH}')
            return
        print('Starting MediaMTX...')
        log_path = app_path(STREAM_CONFIG.get('mediamtx_log_file', os.path.join('logs', 'mediamtx_color3.log')))
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        log = open(log_path, 'a')
        cmd = [MEDIAMTX_PATH]
        if os.path.exists(MEDIAMTX_YML):
            cmd.append(MEDIAMTX_YML)
        self.mediamtx_proc = subprocess.Popen(cmd, stdout=log, stderr=log)
        time.sleep(1.0)
        print(f'MediaMTX started pid={self.mediamtx_proc.pid}')

    def init_ffmpeg_pipeline(self):
        print(f'Initializing ffmpeg pipeline -> {PUSH_RTSP_URL}')
        configured_ffmpeg = FFMPEG_CONFIG.get('path', os.path.join('tools', 'ffmpeg.exe' if os.name == 'nt' else 'ffmpeg'))
        ffmpeg_exe = app_path(configured_ffmpeg)
        if not os.path.exists(ffmpeg_exe):
            ffmpeg_exe = shutil.which('ffmpeg')
        if not ffmpeg_exe:
            raise FileNotFoundError('FFmpeg not found. Install ffmpeg or configure ffmpeg.path')
        command = [
            ffmpeg_exe, '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo',
            '-pix_fmt', 'bgr24', '-s', f'{self.total_w}x{self.total_h}',
            '-framerate', f'{self.target_fps}', '-use_wallclock_as_timestamps', '1',
            '-fflags', 'nobuffer', '-i', '-',
            '-c:v', 'libx264',
            '-preset', FFMPEG_CONFIG.get('preset', 'ultrafast'),
            '-tune', FFMPEG_CONFIG.get('tune', 'zerolatency'),
            '-b:v', FFMPEG_CONFIG.get('bitrate', '20M'),
            '-maxrate', FFMPEG_CONFIG.get('maxrate', '30M'),
            '-bufsize', FFMPEG_CONFIG.get('bufsize', '6M'),
            '-g', str(int(self.target_fps)), '-bf', '0', '-flags', 'low_delay',
            '-fps_mode', 'cfr', '-r', f'{self.target_fps}', '-pix_fmt', 'yuv420p',
            '-loglevel', FFMPEG_CONFIG.get('loglevel', 'warning'),
            '-flush_packets', '1', '-max_delay', '0',
            '-f', 'rtsp', '-rtsp_transport', 'tcp', '-muxdelay', '0', PUSH_RTSP_URL,
        ]
        ffmpeg_log_path = app_path(FFMPEG_CONFIG.get('log_file', os.path.join('logs', 'ffmpeg_color3.log')))
        os.makedirs(os.path.dirname(ffmpeg_log_path), exist_ok=True)
        self.ffmpeg_log = open(ffmpeg_log_path, 'a')
        self.pipe = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=self.ffmpeg_log)

    def run(self):
        if self.communication_mode == 'mqtt' and mqtt is None:
            print('[ERROR] paho-mqtt is not installed. Run: pip install -r requirements.txt')
            return
        if self.communication_mode == 'zmq' and ZmqDetectionBridge is None:
            print('[ERROR] pyzmq is not installed. Run: pip install -r requirements_linux.txt')
            return
        try:
            self.init_communication()
        except Exception as exc:
            # Camera preview is a local core capability. A broker/socket
            # failure must not take the cameras and web preview down with it.
            print(f'[WARN] {self.communication_mode.upper()} unavailable; '
                  f'camera preview will continue: {exc}', flush=True)
        try:
            self.init_calibration_rtk()
        except Exception as exc:
            print(f'[WARN] RTK calibration input unavailable; preview will continue: {exc}', flush=True)
        # Keep the RTK/configuration page available while cameras are offline.
        # Camera discovery continues in the main thread and the page fills in
        # live video automatically when configured devices become available.
        threading.Thread(target=RuntimeWebControl(self).run, daemon=True).start()
        if self.communication_mode == 'zmq':
            print('[APP] ZMQ listener ready; camera preview starts immediately, YOLO waits for start', flush=True)
        while self.running and not self.scan_and_init():
            print('[scan] no target cameras available; retrying in 3 seconds...', flush=True)
            time.sleep(3.0)
        if not self.running:
            self.shutdown()
            return
        if not self.running:
            self.shutdown()
            self._restart_if_requested()
            return
        for cam in self.cameras:
            threading.Thread(target=self.single_camera_worker, args=(cam,), daemon=True).start()
        threading.Thread(target=self.detection_worker, daemon=True).start()
        threading.Thread(target=self.image_save_worker, daemon=True).start()
        self.workers_started = True
        mode = 'debug display' if self.debug_display else 'headless'
        print(f'[APP] cameras={len(self.cameras)} mode={mode}; no recording or streaming')
        try:
            while self.running:
                time.sleep(0.1)
        except KeyboardInterrupt:
            print('Interrupted')
        finally:
            self.shutdown()
            self._restart_if_requested()

    def _restart_if_requested(self):
        if not self.restart_requested:
            return
        executable = sys.executable
        argv = [executable] + sys.argv
        print(f'[APP] restarting: {argv}', flush=True)
        os.execv(executable, argv)

    def shutdown(self):
        self.running = False
        time.sleep(0.5)
        for cam in self.cameras:
            cam.close()
        if self.mqtt_client:
            self.mqtt_client.loop_stop()
            self.mqtt_client.disconnect()
        if self.calibration_mqtt_client:
            self.calibration_mqtt_client.loop_stop()
            self.calibration_mqtt_client.disconnect()
        if self.zmq_bridge:
            self.zmq_bridge.stop()
        print('Shutdown complete')


if __name__ == '__main__':
    Color3YoloSaveApp().run()
