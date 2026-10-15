import copy
import ipaddress
import math
import os
import shutil
import subprocess
import sys
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

import yaml


APP_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(APP_DIR, '0824_color_three_config.yaml')
PROGRAM_PATH = os.path.join(APP_DIR, 'RGB.py')
SENSOR_NATIVE_WIDTH = 4096
SENSOR_NATIVE_HEIGHT = 3000

LENS_12MM = '12mm'
LENS_16MM = '16mm'
LENS_50MM = '50mm'
LENS_PRESETS = {
    LENS_12MM: {
        'label': 'MVL-KF1228M-12MPE（12mm）',
        'model': 'MVL-KF1228M-12MPE',
        'hfov_deg': 60.98,
        'vfov_deg': 46.66,
        'dfov_deg': 72.26,
        'editable': False,
    },
    LENS_16MM: {
        'label': '16mm',
        'model': '16mm',
        'hfov_deg': 46.3,
        'vfov_deg': 35.6,
        'dfov_deg': 56.266242,
        'editable': False,
    },
    LENS_50MM: {
        'label': 'MVL-KF5024M-25MP（50mm）',
        'model': 'MVL-KF5024M-25MP',
        'hfov_deg': 16.09,
        'vfov_deg': 11.82,
        'dfov_deg': 19.87,
        'editable': False,
    },
}


def fov_to_focal_pixels(image_size, fov_deg):
    return float(image_size) / (2.0 * math.tan(math.radians(float(fov_deg)) / 2.0))


def focal_pixels_to_fov(image_size, focal_pixels):
    return math.degrees(2.0 * math.atan(float(image_size) / (2.0 * float(focal_pixels))))


def diagonal_fov(hfov_deg, vfov_deg):
    half_h = math.tan(math.radians(float(hfov_deg)) / 2.0)
    half_v = math.tan(math.radians(float(vfov_deg)) / 2.0)
    return math.degrees(2.0 * math.atan(math.hypot(half_h, half_v)))


def detection_active_size(source_width, source_height, target_width, target_height, resize_mode):
    if resize_mode == 'stretch':
        return int(target_width), int(target_height)
    scale = min(float(target_width) / float(source_width), float(target_height) / float(source_height))
    active_width = max(1, min(int(target_width), int(round(float(source_width) * scale))))
    active_height = max(1, min(int(target_height), int(round(float(source_height) * scale))))
    return active_width, active_height


class ConfigEditor(tk.Tk):
    def __init__(self):
        super().__init__()
        self.ui_font_family = self.configure_chinese_fonts()
        self.title('智能视觉检测 · 配置中心')
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        window_width = max(640, min(980, screen_width - 40))
        window_height = max(520, min(880, screen_height - 100))
        self.geometry(f'{window_width}x{window_height}')
        self.minsize(min(820, window_width), min(600, window_height))
        self.protocol('WM_DELETE_WINDOW', self.on_close)
        self.configure(background='#0b1220')
        self.configure_theme()
        self.original = self.load_config()
        self.fields = {}
        self.lens_fov_entries = {}
        self.scroll_canvases = []
        self.active_scroll_canvas = None
        self.loading_values = False
        self.dirty = False
        self.build_ui()
        self.bind_all('<MouseWheel>', self.on_mousewheel, add='+')
        self.bind_all('<Button-4>', self.on_mousewheel, add='+')
        self.bind_all('<Button-5>', self.on_mousewheel, add='+')
        self.load_values()

    def configure_theme(self):
        """A dependency-free, high-contrast industrial dashboard theme."""
        style = ttk.Style(self)
        try:
            style.theme_use('clam')
        except tk.TclError:
            pass
        bg, panel, field = '#0b1220', '#111c2e', '#18263b'
        text, muted, accent = '#eef4ff', '#91a4bf', '#26c6da'
        style.configure('.', font=(self.ui_font_family, 11), background=bg, foreground=text)
        style.configure('TFrame', background=bg)
        style.configure('Panel.TFrame', background=panel)
        style.configure('TLabel', background=bg, foreground=text)
        style.configure('Panel.TLabel', background=panel, foreground=text)
        style.configure('Muted.TLabel', background=bg, foreground=muted)
        style.configure('Status.TLabel', background='#0e1828', foreground=muted, padding=(12, 8))
        style.configure('TEntry', fieldbackground=field, foreground=text, insertcolor=text,
                        bordercolor='#2b3e58', lightcolor='#2b3e58', darkcolor='#2b3e58', padding=7)
        style.map('TEntry', bordercolor=[('focus', accent)])
        style.configure('TCombobox', fieldbackground=field, foreground=text, arrowcolor=accent,
                        bordercolor='#2b3e58', padding=6)
        style.map('TCombobox', fieldbackground=[('readonly', field)], foreground=[('readonly', text)])
        style.configure('TButton', background='#21324a', foreground=text, borderwidth=0, padding=(14, 9))
        style.map('TButton', background=[('active', '#2d4565'), ('pressed', '#17263b')])
        style.configure('Primary.TButton', background=accent, foreground='#061217', padding=(16, 10))
        style.map('Primary.TButton', background=[('active', '#5ce1e6'), ('pressed', '#18a9bc')])
        style.configure('Success.TButton', background='#22c55e', foreground='#06150b', padding=(16, 10))
        style.map('Success.TButton', background=[('active', '#4ade80')])
        style.configure('TNotebook', background=bg, borderwidth=0, tabmargins=(0, 0, 0, 0))
        style.configure('TNotebook.Tab', background='#111c2e', foreground=muted,
                        borderwidth=0, padding=(18, 11))
        style.map('TNotebook.Tab', background=[('selected', '#1a2a42'), ('active', '#16243a')],
                  foreground=[('selected', accent), ('active', text)])
        style.configure('TRadiobutton', background=bg, foreground=text, padding=4)
        style.map('TRadiobutton', background=[('active', bg)], foreground=[('active', accent)])

    def configure_chinese_fonts(self):
        """Select an X11/Tk font that contains Simplified Chinese glyphs."""
        available = {name.casefold(): name for name in tkfont.families(self)}
        # Droid Sans Fallback is a standalone TTF and is more reliable in Tk/X11
        # than multi-face Noto CJK TTC files (which can resolve to the JP face).
        preferred = (
            'Droid Sans Fallback', 'Noto Sans CJK SC', 'AR PL UMing CN',
            'Microsoft YaHei UI', 'WenQuanYi Bitmap Song', 'Song',
        )
        family = next((available[name.casefold()] for name in preferred if name.casefold() in available), 'fixed')
        print(f'[UI] Chinese font: {family}')
        for name in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont', 'TkHeadingFont', 'TkTooltipFont'):
            try:
                tkfont.nametofont(name, self).configure(family=family, size=11)
            except tk.TclError:
                pass
        # Some ttk widgets do not consistently inherit Tk's named fonts on
        # Linux, so also set the application-wide fallback explicitly.
        self.option_add('*Font', (family, 11))
        ttk.Style(self).configure('.', font=(family, 11))
        return family

    def load_config(self):
        try:
            with open(CONFIG_PATH, 'r', encoding='utf-8') as stream:
                data = yaml.safe_load(stream)
            if not isinstance(data, dict):
                raise ValueError('配置文件根节点必须是对象')
            roles = data.get('camera_identity', {}).get('roles', [])
            if len(roles) < 4:
                raise ValueError('配置文件必须包含四个相机参数槽位')
            return data
        except Exception as exc:
            messagebox.showerror('无法读取配置', f'{CONFIG_PATH}\n\n{exc}')
            self.destroy()
            raise SystemExit(1)

    def add_field(self, parent, row, label, key, width=28, secret=False):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky='e', padx=(12, 8), pady=6)
        var = tk.StringVar()
        var.trace_add('write', lambda *_: self.mark_dirty())
        entry = ttk.Entry(parent, textvariable=var, width=width, show='*' if secret else '')
        entry.grid(row=row, column=1, sticky='ew', padx=(0, 12), pady=6)
        self.fields[key] = var
        return entry

    def build_ui(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        header = tk.Frame(self, background='#111c2e', padx=22, pady=16)
        header.grid(row=0, column=0, sticky='ew')
        tk.Label(header, text='智能视觉检测配置中心', background='#111c2e', foreground='#eef4ff',
                 font=(self.ui_font_family, 18, 'bold')).pack(anchor='w')
        tk.Label(header, text='管理设备、镜头、检测模型与通信参数', background='#111c2e', foreground='#91a4bf',
                 font=(self.ui_font_family, 10)).pack(
            anchor='w', pady=(4, 0))

        footer = ttk.Frame(self, padding=(18, 10, 18, 14))
        footer.grid(row=2, column=0, sticky='ew')
        self.status = tk.StringVar(value=f'配置文件：{CONFIG_PATH}')
        ttk.Label(footer, textvariable=self.status, style='Status.TLabel').pack(side='left', fill='x', expand=True)
        ttk.Button(footer, text='重新载入', command=self.reload).pack(side='right', padx=4)
        ttk.Button(footer, text='校验参数', command=self.validate_action).pack(side='right', padx=4)
        ttk.Button(footer, text='保存配置', command=self.save, style='Primary.TButton').pack(side='right', padx=4)
        ttk.Button(footer, text='▶  保存并启动', command=self.save_and_start, style='Success.TButton').pack(side='right', padx=4)

        self.notebook = ttk.Notebook(self)
        self.notebook.grid(row=1, column=0, sticky='nsew', padx=18, pady=(14, 4))
        self.make_device_tab(self.notebook)
        for index in range(4):
            self.make_camera_tab(self.notebook, index, f'相机 {index + 1}')
        self.make_communication_tab(self.notebook)
        self.make_system_tab(self.notebook)
        self.notebook.bind('<<NotebookTabChanged>>', self.on_main_tab_changed)
        self.after_idle(self.on_main_tab_changed)

    def section(self, notebook, title):
        container = ttk.Frame(notebook)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(0, weight=1)
        notebook.add(container, text=title)

        background = '#0b1220'
        canvas = tk.Canvas(container, highlightthickness=0, borderwidth=0, background=background)
        scrollbar = ttk.Scrollbar(container, orient='vertical', command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.grid(row=0, column=0, sticky='nsew')
        scrollbar.grid(row=0, column=1, sticky='ns')

        frame = ttk.Frame(canvas, padding=18)
        frame.columnconfigure(1, weight=1)
        window_id = canvas.create_window((0, 0), window=frame, anchor='nw')
        frame.bind('<Configure>', lambda _event, c=canvas: c.configure(scrollregion=c.bbox('all')))
        canvas.bind('<Configure>', lambda event, c=canvas, item=window_id: c.itemconfigure(item, width=event.width))
        for widget in (container, canvas, frame):
            widget.bind('<Enter>', lambda _event, c=canvas: self.set_active_scroll_canvas(c), add='+')
        self.scroll_canvases.append(canvas)
        return frame

    def set_active_scroll_canvas(self, canvas):
        self.active_scroll_canvas = canvas

    def on_main_tab_changed(self, _event=None):
        if not self.scroll_canvases or not hasattr(self, 'notebook'):
            return
        try:
            index = self.notebook.index('current')
        except tk.TclError:
            return
        if 0 <= index < len(self.scroll_canvases):
            self.active_scroll_canvas = self.scroll_canvases[index]

    def on_mousewheel(self, event):
        canvas = self.active_scroll_canvas
        if canvas is None or not canvas.winfo_ismapped():
            return None
        bbox = canvas.bbox('all')
        if not bbox or bbox[3] <= canvas.winfo_height():
            return None
        if getattr(event, 'num', None) == 4:
            units = -3
        elif getattr(event, 'num', None) == 5:
            units = 3
        else:
            delta = getattr(event, 'delta', 0)
            units = -3 if delta > 0 else 3
        canvas.yview_scroll(units, 'units')
        return 'break'

    def make_device_tab(self, notebook):
        f = self.section(notebook, '设备位置')
        ttk.Label(f, text='启用相机数量').grid(row=0, column=0, sticky='e', padx=(12, 8), pady=6)
        count_var = tk.StringVar()
        count_var.trace_add('write', lambda *_: self.mark_dirty())
        ttk.Combobox(f, textvariable=count_var, values=('1', '2', '3', '4'), state='readonly', width=26).grid(
            row=0, column=1, sticky='w', padx=(0, 12), pady=6)
        self.fields['camera_count'] = count_var
        self.add_field(f, 1, '设备编号 *', 'device.device_id')
        self.add_field(f, 2, '经度（度）', 'device.longitude_deg')
        self.add_field(f, 3, '纬度（度）', 'device.latitude_deg')
        self.add_field(f, 4, '高程（米）', 'device.altitude_m')
        self.add_field(f, 5, '图片总文件夹', 'image_save.base_dir')
        ttk.Label(f, text='坐标系固定为 WGS84；设备本地坐标采用东北天 ENU。', foreground='#555').grid(
            row=6, column=0, columnspan=2, pady=16)

    def make_camera_tab(self, notebook, index, title):
        f = self.section(notebook, title)
        p = f'camera.{index}'
        labels = [
            ('相机编号 *', 'camera_id'), ('相机名称', 'name'), ('固定 IP', 'ip'),
            ('硬件序列号（可选）', 'serial'), ('原有相机名（可选）', 'user_name'),
            ('安装方位角（度）', 'azimuth_deg'), ('安装俯仰角（度）', 'elevation_deg'),
        ]
        for row, (label, name) in enumerate(labels):
            self.add_field(f, row, label, f'{p}.{name}')

        row = len(labels)
        ttk.Label(f, text='镜头类型').grid(row=row, column=0, sticky='e', padx=(12, 8), pady=6)
        lens_var = tk.StringVar()
        lens_var.trace_add('write', lambda *_args, camera_index=index: self.on_lens_changed(camera_index))
        lens_buttons = ttk.Frame(f)
        lens_buttons.grid(row=row, column=1, sticky='w', padx=(0, 12), pady=6)
        for lens_type in (LENS_12MM, LENS_16MM, LENS_50MM):
            ttk.Radiobutton(
                lens_buttons,
                text=LENS_PRESETS[lens_type]['label'],
                value=lens_type,
                variable=lens_var,
            ).pack(anchor='w', pady=2)
        self.fields[f'{p}.lens_type'] = lens_var

        hfov_entry = self.add_field(f, row + 1, '水平视场角 H（度）', f'{p}.hfov_deg')
        vfov_entry = self.add_field(f, row + 2, '垂直视场角 V（度）', f'{p}.vfov_deg')
        dfov_entry = self.add_field(f, row + 3, '对角视场角 D（度，参考）', f'{p}.dfov_deg')
        dfov_entry.configure(state='readonly')
        self.fields[f'{p}.hfov_deg'].trace_add(
            'write', lambda *_args, camera_index=index: self.on_custom_fov_changed(camera_index))
        self.fields[f'{p}.vfov_deg'].trace_add(
            'write', lambda *_args, camera_index=index: self.on_custom_fov_changed(camera_index))
        self.lens_fov_entries[index] = (hfov_entry, vfov_entry, dfov_entry)

        self.add_field(f, row + 4, '主点 cx（像素）', f'{p}.cx')
        self.add_field(f, row + 5, '主点 cy（像素）', f'{p}.cy')
        ttk.Label(
            f,
            text='方位角约定：正北 0°、正东 90°、正南 180°、正西 270°。\n'
                 '必须选择真实镜头；12mm/16mm/50mm 均自动带入固定 FOV；保存时自动换算 fx/fy。',
            foreground='#555',
        ).grid(row=row + 6, column=0, columnspan=2, pady=(14, 0))

    def set_fov_values(self, index, hfov, vfov, dfov):
        prefix = f'camera.{index}'
        self.setv(f'{prefix}.hfov_deg', hfov)
        self.setv(f'{prefix}.vfov_deg', vfov)
        self.setv(f'{prefix}.dfov_deg', dfov)

    def apply_lens_mode(self, index, apply_preset=True):
        prefix = f'camera.{index}'
        lens_type = self.value(f'{prefix}.lens_type')
        preset = LENS_PRESETS.get(lens_type, LENS_PRESETS[LENS_16MM])
        editable = bool(preset.get('editable'))
        hfov_entry, vfov_entry, _ = self.lens_fov_entries[index]
        hfov_entry.configure(state='normal' if editable else 'readonly')
        vfov_entry.configure(state='normal' if editable else 'readonly')
        if apply_preset and not editable:
            self.set_fov_values(
                index, preset['hfov_deg'], preset['vfov_deg'], preset['dfov_deg'])
        elif editable:
            self.update_custom_diagonal(index)

    def on_lens_changed(self, index):
        if self.loading_values:
            return
        self.apply_lens_mode(index)
        self.mark_dirty()

    def on_custom_fov_changed(self, index):
        if self.loading_values:
            return
        prefix = f'camera.{index}'
        if self.value(f'{prefix}.lens_type') == LENS_16MM:
            self.update_custom_diagonal(index)

    def update_custom_diagonal(self, index):
        prefix = f'camera.{index}'
        try:
            hfov = float(self.value(f'{prefix}.hfov_deg'))
            vfov = float(self.value(f'{prefix}.vfov_deg'))
            if 0.0 < hfov < 180.0 and 0.0 < vfov < 180.0:
                self.setv(f'{prefix}.dfov_deg', f'{diagonal_fov(hfov, vfov):.2f}')
        except (ValueError, KeyError):
            self.setv(f'{prefix}.dfov_deg', '')

    def make_communication_tab(self, notebook):
        f = self.section(notebook, '通信设置')
        ttk.Label(f, text='检测结果通信方式').grid(row=0, column=0, sticky='e', padx=(12, 8), pady=6)
        mode_var = tk.StringVar()
        mode_var.trace_add('write', lambda *_: self.on_communication_mode_changed())
        ttk.Combobox(f, textvariable=mode_var, values=('MQTT', 'ZMQ'), state='readonly', width=26).grid(
            row=0, column=1, sticky='w', padx=(0, 12), pady=6)
        self.fields['communication.mode'] = mode_var

        protocol_tabs = ttk.Notebook(f)
        protocol_tabs.grid(row=1, column=0, columnspan=2, sticky='nsew', padx=12, pady=8)
        self.communication_protocol_tabs = protocol_tabs

        mqtt_frame = ttk.Frame(protocol_tabs, padding=12)
        mqtt_frame.columnconfigure(1, weight=1)
        protocol_tabs.add(mqtt_frame, text='MQTT 参数')
        mqtt_labels = [
            ('服务器地址', 'host', False), ('端口', 'port', False),
            ('订阅主题（多个用逗号分隔）', 'subscribe_topics', False),
            ('检测上报主题', 'detection_topic', False),
        ]
        for row, (label, name, secret) in enumerate(mqtt_labels):
            self.add_field(mqtt_frame, row, label, f'mqtt.{name}', secret=secret)

        zmq_frame = ttk.Frame(protocol_tabs, padding=12)
        zmq_frame.columnconfigure(1, weight=1)
        protocol_tabs.add(zmq_frame, text='ZMQ 参数')
        zmq_labels = [
            ('PUB 绑定地址', 'pub_host'), ('PUB 绑定端口', 'pub_port'),
            ('SUB 连接地址', 'sub_host'), ('SUB 连接端口', 'sub_port'),
            ('ZMQ 发布频率（Hz）', 'send_hz'),
        ]
        for row, (label, name) in enumerate(zmq_labels):
            self.add_field(zmq_frame, row, label, f'zmq.{name}')
        ttk.Label(
            zmq_frame,
            text='启动后等待 start；reset 停止并清零；shutdown 安全退出。',
            foreground='#555555',
        ).grid(row=len(zmq_labels), column=0, columnspan=2, sticky='w', padx=12, pady=(10, 6))

        ttk.Label(
            f,
            text='程序同一时间只启动上方选择的通信方式。',
            foreground='#555555',
        ).grid(row=2, column=0, columnspan=2, sticky='w', padx=12, pady=(4, 6))
        protocol_tabs.bind('<<NotebookTabChanged>>', self.on_communication_protocol_tab_changed)

    def on_communication_mode_changed(self):
        self.mark_dirty()
        if not hasattr(self, 'communication_protocol_tabs'):
            return
        selected_index = 1 if self.value('communication.mode') == 'ZMQ' else 0
        if self.communication_protocol_tabs.index('current') != selected_index:
            self.communication_protocol_tabs.select(selected_index)

    def on_communication_protocol_tab_changed(self, _event=None):
        if not hasattr(self, 'communication_protocol_tabs'):
            return
        mode = 'ZMQ' if self.communication_protocol_tabs.index('current') == 1 else 'MQTT'
        if self.value('communication.mode') != mode:
            self.setv('communication.mode', mode)

    @staticmethod
    def find_pt_models():
        ignored_dirs = {'.git', '.venv_config_gui', '__pycache__', 'Installers', 'MvSdkLog', 'logs'}
        models = []
        for root, dirs, files in os.walk(APP_DIR):
            dirs[:] = [name for name in dirs if name not in ignored_dirs]
            for name in files:
                if name.lower().endswith('.pt'):
                    full_path = os.path.join(root, name)
                    models.append(os.path.relpath(full_path, APP_DIR).replace(os.sep, '/'))
        return sorted(models, key=str.casefold)

    def browse_model_file(self):
        selected = filedialog.askopenfilename(
            parent=self,
            title='选择 PyTorch 模型文件',
            initialdir=APP_DIR,
            filetypes=(('PyTorch 模型', '*.pt'), ('所有文件', '*.*')),
        )
        if not selected:
            return
        selected = os.path.abspath(selected)
        try:
            inside_project = os.path.commonpath((APP_DIR, selected)) == os.path.commonpath((APP_DIR, APP_DIR))
        except ValueError:
            inside_project = False
        stored_path = os.path.relpath(selected, APP_DIR) if inside_project else selected
        self.setv('model.path', stored_path.replace(os.sep, '/'))

    def make_system_tab(self, notebook):
        f = self.section(notebook, '模型与采集')
        labels = [
            ('置信度阈值', 'model.confidence'), ('计算设备', 'model.device'),
            ('模型输入尺寸（YOLO）', 'model.imgsz'),
            ('检测画布宽度', 'detection.width'), ('检测画布高度', 'detection.height'),
            ('相机硬件输出宽度（自动）', 'settings.width'), ('相机硬件输出高度（自动）', 'settings.height'),
            ('采集帧率', 'settings.fps'),
        ]
        ttk.Label(f, text='模型文件').grid(row=0, column=0, sticky='e', padx=(12, 8), pady=6)
        model_path_var = tk.StringVar()
        model_path_var.trace_add('write', lambda *_: self.mark_dirty())
        ttk.Combobox(f, textvariable=model_path_var, values=self.find_pt_models(),
                     state='normal', width=42).grid(row=0, column=1, sticky='ew', padx=(0, 6), pady=6)
        ttk.Button(f, text='浏览…', command=self.browse_model_file).grid(
            row=0, column=2, sticky='w', padx=(0, 12), pady=6)
        self.fields['model.path'] = model_path_var
        for row, (label, key) in enumerate(labels, start=1):
            entry = self.add_field(f, row, label, key)
            if key in ('settings.width', 'settings.height'):
                entry.configure(state='readonly')
        row = len(labels) + 1
        ttk.Label(f, text='相机硬件降采样').grid(row=row, column=0, sticky='e', padx=(12, 8), pady=6)
        decimation_var = tk.StringVar()
        decimation_var.trace_add('write', lambda *_: self.on_decimation_changed())
        ttk.Combobox(
            f,
            textvariable=decimation_var,
            values=('1×1（原生 4096×3000）', '2×2（推荐 2048×1500）', '4×4（1024×750）'),
            state='readonly',
            width=32,
        ).grid(row=row, column=1, sticky='w', padx=(0, 12), pady=6)
        self.fields['settings.decimation'] = decimation_var
        row += 1
        ttk.Label(f, text='检测缩放方式').grid(row=row, column=0, sticky='e', padx=(12, 8), pady=6)
        resize_var = tk.StringVar()
        resize_var.trace_add('write', lambda *_: self.mark_dirty())
        ttk.Combobox(
            f,
            textvariable=resize_var,
            values=('等比例降采样（保留完整视场）', '拉伸（保留视场但图像变形）'),
            state='readonly',
            width=32,
        ).grid(row=row, column=1, sticky='w', padx=(0, 12), pady=6)
        self.fields['detection.resize_mode'] = resize_var
        row += 1
        ttk.Label(f, text='自动曝光模式').grid(row=row, column=0, sticky='e', padx=(12, 8), pady=6)
        exposure_var = tk.StringVar()
        exposure_var.trace_add('write', lambda *_: self.mark_dirty())
        ttk.Combobox(f, textvariable=exposure_var, values=('连续自动', '单次自动', '关闭'),
                     state='readonly', width=26).grid(row=row, column=1, sticky='w', padx=(0, 12), pady=6)
        self.fields['settings.exposure_auto'] = exposure_var
        self.add_field(f, row + 1, '自动曝光上限（微秒）', 'settings.exposure_upper_us')
        ttk.Label(f, text='自动增益模式').grid(row=row + 2, column=0, sticky='e', padx=(12, 8), pady=6)
        gain_var = tk.StringVar()
        gain_var.trace_add('write', lambda *_: self.mark_dirty())
        ttk.Combobox(f, textvariable=gain_var, values=('连续自动', '单次自动', '关闭'),
                     state='readonly', width=26).grid(row=row + 2, column=1, sticky='w', padx=(0, 12), pady=6)
        self.fields['settings.gain_auto'] = gain_var
        ttk.Label(f, text='启动时显示调试页面').grid(row=row + 3, column=0, sticky='e', padx=(12, 8), pady=6)
        display_var = tk.StringVar()
        display_var.trace_add('write', lambda *_: self.mark_dirty())
        ttk.Combobox(f, textvariable=display_var, values=('开启', '关闭'),
                     state='readonly', width=26).grid(row=row + 3, column=1, sticky='w', padx=(0, 12), pady=6)
        self.fields['debug.display'] = display_var
        ttk.Label(
            f,
            text='推荐链路：4096×3000 → 硬件 2×2 降采样为 2048×1500 → 等比例放入 2560×1440 检测画布。',
            foreground='#555555',
        ).grid(row=row + 4, column=0, columnspan=3, sticky='w', padx=12, pady=(10, 6))

    def on_decimation_changed(self):
        if self.loading_values:
            return
        factor_text = self.value('settings.decimation')
        factors = {
            '1×1（原生 4096×3000）': 1,
            '2×2（推荐 2048×1500）': 2,
            '4×4（1024×750）': 4,
        }
        factor = factors.get(factor_text)
        if factor is None:
            return
        self.setv('settings.width', SENSOR_NATIVE_WIDTH // factor)
        self.setv('settings.height', SENSOR_NATIVE_HEIGHT // factor)
        self.mark_dirty()

    @staticmethod
    def nested(data, *keys, default=''):
        for key in keys:
            if not isinstance(data, dict):
                return default
            data = data.get(key, default)
        return data

    def setv(self, key, value):
        self.fields[key].set('' if value is None else str(value))

    def load_values(self):
        self.loading_values = True
        self.dirty = False
        c = self.original
        self.setv('camera_count', c.get('camera_identity', {}).get('camera_count', 2))
        loc = c.get('device_location', {})
        for name in ('device_id', 'longitude_deg', 'latitude_deg', 'altitude_m'):
            self.setv(f'device.{name}', loc.get(name, ''))
        self.setv('image_save.base_dir', c.get('image_save', {}).get(
            'base_dir', 'image_captures'))
        roles = c['camera_identity']['roles'][:4]
        det = c.get('detection', {})
        settings_for_geometry = c.get('camera_settings', {})
        det_width = float(det.get('width', 2560))
        det_height = float(det.get('height', 1440))
        resize_mode = str(det.get('resize_mode', 'letterbox')).strip().lower()
        active_width, active_height = detection_active_size(
            float(settings_for_geometry.get('width', 4096)),
            float(settings_for_geometry.get('height', 3000)),
            det_width,
            det_height,
            resize_mode,
        )
        for i, role in enumerate(roles):
            for name in ('camera_id', 'name', 'ip', 'serial', 'azimuth_deg', 'elevation_deg'):
                self.setv(f'camera.{i}.{name}', role.get(name, ''))
            self.setv(f'camera.{i}.user_name', ', '.join(role.get('user_names', [])))
            for name in ('cx', 'cy'):
                self.setv(f'camera.{i}.{name}', role.get('intrinsics', {}).get(name, ''))
            lens = role.get('lens', {})
            lens_type = str(lens.get('type', '')).strip()
            if lens_type not in LENS_PRESETS:
                lens_type = ''
            self.setv(f'camera.{i}.lens_type', lens_type)
            if lens_type in LENS_PRESETS:
                preset = LENS_PRESETS[lens_type]
                self.set_fov_values(i, preset['hfov_deg'], preset['vfov_deg'], preset['dfov_deg'])
            else:
                intrinsics = role.get('intrinsics', {})
                hfov = lens.get('hfov_deg')
                vfov = lens.get('vfov_deg')
                if hfov is None:
                    hfov = focal_pixels_to_fov(active_width, float(intrinsics.get('fx', 1000.0)))
                if vfov is None:
                    vfov = focal_pixels_to_fov(active_height, float(intrinsics.get('fy', 1000.0)))
                self.set_fov_values(i, f'{float(hfov):.4f}', f'{float(vfov):.4f}',
                                    f'{diagonal_fov(hfov, vfov):.2f}')
        communication_mode = str(c.get('communication', {}).get('mode', 'mqtt')).strip().upper()
        self.setv('communication.mode', communication_mode if communication_mode in ('MQTT', 'ZMQ') else 'MQTT')
        m = c.get('mqtt', {})
        for name in ('host', 'port'):
            defaults = {'host': '127.0.0.1', 'port': 1883}
            self.setv(f'mqtt.{name}', m.get(name, defaults[name]))
        self.setv('mqtt.subscribe_topics', ', '.join(m.get('subscribe_topics', [])))
        self.setv('mqtt.detection_topic', m.get('publish_topics', {}).get('detection', 'color_detector/detections'))
        z = c.get('zmq', {})
        z_pub = z.get('pub', {})
        z_sub = z.get('sub', z.get('cmd', {}))
        self.setv('zmq.pub_host', z_pub.get('bind_host', '127.0.0.1'))
        self.setv('zmq.pub_port', z_pub.get('bind_port', 10002))
        self.setv('zmq.sub_host', z_sub.get('connect_host', z_sub.get('host', '127.0.0.1')))
        self.setv('zmq.sub_port', z_sub.get('connect_port', z_sub.get('port', 10001)))
        self.setv('zmq.send_hz', z.get('send_hz', 1.0))
        model, det, settings = c.get('model', {}), c.get('detection', {}), c.get('camera_settings', {})
        mapping = {
            'model.path': model.get('path'), 'model.confidence': model.get('confidence_threshold'),
            'model.device': model.get('device'), 'model.imgsz': model.get('imgsz'),
            'detection.width': det.get('width'), 'detection.height': det.get('height'),
            'settings.width': settings.get('width'), 'settings.height': settings.get('height'),
            'settings.fps': settings.get('acquisition_fps'),
        }
        for key, value in mapping.items():
            self.setv(key, value)
        decimation_h = int(settings.get('decimation_horizontal', 1))
        decimation_v = int(settings.get('decimation_vertical', decimation_h))
        decimation_text = {
            1: '1×1（原生 4096×3000）',
            2: '2×2（推荐 2048×1500）',
            4: '4×4（1024×750）',
        }
        selected_decimation = decimation_h if decimation_h == decimation_v else 2
        self.setv('settings.decimation', decimation_text.get(selected_decimation, decimation_text[2]))
        resize_text = {
            'letterbox': '等比例降采样（保留完整视场）',
            'stretch': '拉伸（保留视场但图像变形）',
        }
        self.setv('detection.resize_mode', resize_text.get(resize_mode, resize_text['letterbox']))
        mode_text = {2: '连续自动', 1: '单次自动', 0: '关闭'}
        exposure_modes = settings.get('exposure_auto_modes', [2, 1])
        gain_modes = settings.get('gain_auto_modes', [2, 1])
        self.setv('settings.exposure_auto', mode_text.get(int(exposure_modes[0]), '连续自动'))
        self.setv('settings.exposure_upper_us', settings.get('auto_exposure_upper_us', 8000))
        self.setv('settings.gain_auto', mode_text.get(int(gain_modes[0]), '连续自动'))
        self.setv('debug.display', '开启' if c.get('debug', {}).get('display', True) else '关闭')
        for i in range(4):
            self.apply_lens_mode(i, apply_preset=False)
        self.loading_values = False
        self.dirty = False

    def mark_dirty(self):
        self.dirty = True
        if hasattr(self, 'status'):
            self.status.set('参数已修改，尚未保存')

    def value(self, key):
        return self.fields[key].get().strip()

    def as_float(self, key, label, minimum=None, maximum=None):
        try:
            value = float(self.value(key))
        except ValueError:
            raise ValueError(f'{label} 必须是数字')
        if minimum is not None and value < minimum or maximum is not None and value > maximum:
            raise ValueError(f'{label} 必须在 {minimum} 到 {maximum} 之间')
        return value

    def as_int(self, key, label, minimum=None, maximum=None):
        value = self.as_float(key, label, minimum, maximum)
        if not value.is_integer():
            raise ValueError(f'{label} 必须是整数')
        return int(value)

    def build_config(self):
        data = copy.deepcopy(self.original)
        camera_count = self.as_int('camera_count', '启用相机数量')
        if camera_count not in (1, 2, 3, 4):
            raise ValueError('启用相机数量只能是 2 或 4')
        identity = data['camera_identity']
        identity.update(camera_count=camera_count, min_cameras=1, max_cameras=4)
        device_id = self.value('device.device_id')
        if not device_id:
            raise ValueError('设备编号不能为空')
        loc = data.setdefault('device_location', {})
        loc.update(device_id=device_id, coordinate_system='WGS84_ENU',
                   longitude_deg=self.as_float('device.longitude_deg', '经度', -180, 180),
                   latitude_deg=self.as_float('device.latitude_deg', '纬度', -90, 90),
                   altitude_m=self.as_float('device.altitude_m', '高程'))
        image_save_base = self.value('image_save.base_dir')
        if not image_save_base:
            raise ValueError('图片总文件夹不能为空')
        image_save = data.setdefault('image_save', {})
        image_save['base_dir'] = image_save_base
        image_save.pop('jpeg_quality', None)
        roles = identity['roles'][:4]
        det_width = self.as_int('detection.width', '检测宽度', 1)
        det_height = self.as_int('detection.height', '检测高度', 1)
        decimation_values = {
            '1×1（原生 4096×3000）': 1,
            '2×2（推荐 2048×1500）': 2,
            '4×4（1024×750）': 4,
        }
        decimation = decimation_values.get(self.value('settings.decimation'))
        if decimation is None:
            raise ValueError('必须选择有效的相机硬件降采样倍率')
        capture_width = SENSOR_NATIVE_WIDTH // decimation
        capture_height = SENSOR_NATIVE_HEIGHT // decimation
        resize_mode_text = self.value('detection.resize_mode')
        resize_modes = {
            '等比例降采样（保留完整视场）': 'letterbox',
            '拉伸（保留视场但图像变形）': 'stretch',
        }
        resize_mode = resize_modes.get(resize_mode_text)
        if resize_mode is None:
            raise ValueError('必须选择有效的检测缩放方式')
        active_width, active_height = detection_active_size(
            capture_width, capture_height, det_width, det_height, resize_mode)
        camera_ids, ips = [], []
        for i, role in enumerate(roles):
            prefix = f'camera.{i}'
            camera_id, ip = self.value(f'{prefix}.camera_id'), self.value(f'{prefix}.ip')
            if not camera_id:
                raise ValueError(f'相机 {i + 1} 编号不能为空')
            try:
                ipaddress.IPv4Address(ip)
            except ipaddress.AddressValueError:
                raise ValueError(f'相机 {i + 1} 固定 IP 无效')
            camera_ids.append(camera_id)
            ips.append(ip)
            names = [x.strip() for x in self.value(f'{prefix}.user_name').split(',') if x.strip()]
            role.update(camera_id=camera_id, name=self.value(f'{prefix}.name') or role['role'], ip=ip,
                        serial=self.value(f'{prefix}.serial'), user_names=names,
                        azimuth_deg=self.as_float(f'{prefix}.azimuth_deg', f'相机 {i + 1} 方位角', -360, 360),
                        elevation_deg=self.as_float(f'{prefix}.elevation_deg', f'相机 {i + 1} 俯仰角', -90, 90))
            lens_type = self.value(f'{prefix}.lens_type')
            if lens_type not in LENS_PRESETS:
                if i < camera_count:
                    raise ValueError(f'启用的相机 {i + 1} 必须选择真实镜头类型')
                continue
            preset = LENS_PRESETS[lens_type]
            if preset.get('editable'):
                hfov = self.as_float(f'{prefix}.hfov_deg', f'相机 {i + 1} 水平视场角', 0.01, 179.0)
                vfov = self.as_float(f'{prefix}.vfov_deg', f'相机 {i + 1} 垂直视场角', 0.01, 179.0)
                dfov = diagonal_fov(hfov, vfov)
            else:
                hfov = float(preset['hfov_deg'])
                vfov = float(preset['vfov_deg'])
                dfov = float(preset['dfov_deg'])
            role['lens'] = {
                'type': lens_type,
                'model': preset['model'],
                'hfov_deg': round(hfov, 6),
                'vfov_deg': round(vfov, 6),
                'dfov_deg': round(dfov, 6),
            }
            role['intrinsics'] = {
                'fx': round(fov_to_focal_pixels(active_width, hfov), 6),
                'fy': round(fov_to_focal_pixels(active_height, vfov), 6),
                'cx': self.as_float(f'{prefix}.cx', f'相机 {i + 1} cx'),
                'cy': self.as_float(f'{prefix}.cy', f'相机 {i + 1} cy'),
            }
        active_ids, active_ips = camera_ids[:camera_count], ips[:camera_count]
        if len(set(active_ids)) != camera_count:
            raise ValueError('启用相机的编号不能相同')
        if len(set(active_ips)) != camera_count:
            raise ValueError('启用相机的固定 IP 不能相同')
        communication_mode_text = self.value('communication.mode')
        if communication_mode_text not in ('MQTT', 'ZMQ'):
            raise ValueError('检测结果通信方式必须选择 MQTT 或 ZMQ')
        data.setdefault('communication', {})['mode'] = communication_mode_text.lower()
        mqtt = data.setdefault('mqtt', {})
        host = self.value('mqtt.host')
        if not host:
            raise ValueError('MQTT 服务器地址不能为空')
        mqtt.update(host=host, port=self.as_int('mqtt.port', 'MQTT 端口', 1, 65535))
        # These advanced connection options are hidden from the simplified UI,
        # but existing values remain compatible with authenticated brokers.
        mqtt.setdefault('client_id', '')
        mqtt.setdefault('username', '')
        mqtt.setdefault('password', '')
        mqtt.setdefault('qos', 1)
        mqtt['subscribe_topics'] = [x.strip() for x in self.value('mqtt.subscribe_topics').split(',') if x.strip()]
        detection_topic = self.value('mqtt.detection_topic')
        if not detection_topic:
            raise ValueError('MQTT 检测上报主题不能为空')
        mqtt['publish_topics'] = {'detection': detection_topic}
        mqtt.pop('status_interval_seconds', None)
        mqtt.pop('status_topic', None)
        zmq_config = data.setdefault('zmq', {})
        pub_host = self.value('zmq.pub_host')
        sub_host = self.value('zmq.sub_host')
        if not pub_host or not sub_host:
            raise ValueError('ZMQ PUB 绑定地址和 SUB 连接地址不能为空')
        zmq_config['pub'] = {
            'bind_host': pub_host,
            'bind_port': self.as_int('zmq.pub_port', 'ZMQ PUB 绑定端口', 1, 65535),
        }
        zmq_config['sub'] = {
            'connect_host': sub_host,
            'connect_port': self.as_int('zmq.sub_port', 'ZMQ SUB 连接端口', 1, 65535),
        }
        zmq_config['send_hz'] = self.as_float('zmq.send_hz', 'ZMQ 发布频率', 0.1, 100.0)
        zmq_config.setdefault('id_gate_az_deg', 1.2)
        zmq_config.setdefault('id_gate_el_deg', 0.9)
        zmq_config.setdefault('id_max_age_s', 3.0)
        model, det, settings = data['model'], data['detection'], data['camera_settings']
        model_path = self.value('model.path')
        resolved_model_path = os.path.expandvars(os.path.expanduser(model_path))
        if not os.path.isabs(resolved_model_path):
            resolved_model_path = os.path.join(APP_DIR, resolved_model_path)
        if not model_path.lower().endswith('.pt'):
            raise ValueError('模型文件必须是 .pt 文件')
        if not os.path.isfile(resolved_model_path):
            raise ValueError(f'模型文件不存在：{model_path}')
        model.update(path=model_path, confidence_threshold=self.as_float('model.confidence', '置信度', 0, 1),
                     device=self.value('model.device'), imgsz=self.as_int('model.imgsz', '模型输入尺寸', 1))
        det.update(width=det_width, height=det_height, resize_mode=resize_mode, pad_value=0)
        settings.update(width=capture_width, height=capture_height,
                        acquisition_fps=self.as_float('settings.fps', '采集帧率', 0.1),
                        decimation_horizontal=decimation, decimation_vertical=decimation)
        mode_value = {'连续自动': 2, '单次自动': 1, '关闭': 0}
        exposure_mode = mode_value.get(self.value('settings.exposure_auto'))
        gain_mode = mode_value.get(self.value('settings.gain_auto'))
        if exposure_mode is None or gain_mode is None:
            raise ValueError('自动曝光和自动增益模式必须选择有效值')
        settings['exposure_auto_modes'] = [exposure_mode]
        settings['gain_auto_modes'] = [gain_mode]
        settings['auto_exposure_upper_us'] = self.as_float(
            'settings.exposure_upper_us', '自动曝光上限', 50, 1000000)
        display_value = self.value('debug.display')
        if display_value not in ('开启', '关闭'):
            raise ValueError('启动时显示调试页面必须选择开启或关闭')
        data.setdefault('debug', {})['display'] = display_value == '开启'
        return data

    def validate_action(self):
        try:
            self.build_config()
            messagebox.showinfo('校验通过', '所有参数格式正确，可以保存。')
        except ValueError as exc:
            messagebox.showerror('参数错误', str(exc))

    def save(self, quiet=False):
        try:
            data = self.build_config()
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            backup = f'{CONFIG_PATH}.{stamp}.bak'
            temp = f'{CONFIG_PATH}.tmp'
            shutil.copy2(CONFIG_PATH, backup)
            with open(temp, 'w', encoding='utf-8', newline='\n') as stream:
                yaml.safe_dump(data, stream, allow_unicode=True, sort_keys=False)
            os.replace(temp, CONFIG_PATH)
            self.original = data
            self.dirty = False
            self.status.set(f'保存成功；备份：{os.path.basename(backup)}')
            if not quiet:
                messagebox.showinfo('保存成功', f'配置已保存。\n\n原配置备份为：\n{backup}')
            return True
        except (ValueError, OSError) as exc:
            messagebox.showerror('保存失败', str(exc))
            return False

    def save_and_start(self):
        if not self.save(quiet=True):
            return
        try:
            subprocess.Popen([sys.executable, PROGRAM_PATH], cwd=APP_DIR,
                             creationflags=subprocess.CREATE_NEW_CONSOLE if os.name == 'nt' else 0)
            self.status.set('配置已保存，检测程序已启动')
            messagebox.showinfo('启动成功', '检测程序已在新窗口中启动。')
        except OSError as exc:
            messagebox.showerror('启动失败', str(exc))

    def reload(self):
        if self.dirty and not messagebox.askyesno('确认重新载入', '未保存的修改会丢失，是否继续？'):
            return
        self.original = self.load_config()
        self.load_values()
        self.status.set('已重新载入配置')

    def on_close(self):
        if self.dirty and not messagebox.askyesno('退出', '参数尚未保存，确定退出吗？'):
            return
        self.destroy()


if __name__ == '__main__':
    ConfigEditor().mainloop()
