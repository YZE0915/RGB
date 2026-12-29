# Ubuntu 22.04 彩色相机检测部署说明

这份目录是从 Windows 彩色相机版本迁移出的 Linux 版本，目标环境：

- Ubuntu 22.04 x86_64
- NVIDIA RTX 4060 或 RTX 4080
- 海康机器人 MVS Linux SDK
- Python 3.10-3.12

## 文件

```text
RGB.py                         RGB 检测主入口
RGB.sh                         HTML 控制中心统一启动入口
color_linux_ubuntu22.py        检测核心（兼容保留）
0824_color_three_config.yaml   参数配置
config_gui.py                  Tkinter 配置界面
zmq_detection_bridge.py        ZMQ OPTI 发布与命令订阅
weights/*.pt                   YOLO 模型目录
MvImport/                      MVS Python wrapper
Installers/MVS_Linux_x86_64/   外部 Linux x86_64 MVS SDK 安装包放置目录
install_mvs_sdk_ubuntu22.sh    安装 MVS SDK
run_color_linux.sh             启动检测
check_linux_env.sh             环境检查
install_python_deps_ubuntu22.sh Python 依赖安装
```

Windows 的 `MVS/Runtime/Win64_x64` 和 `.dll` 不能在 Linux 使用。仓库不含 Linux MVS 安装包。

## 安装系统依赖

```bash
sudo apt update
sudo apt install -y python3 python3-pip python3-tk ffmpeg libgl1 libglib2.0-0 xfonts-wqy xfonts-intl-chinese
```

安装 NVIDIA 驱动后确认：

```bash
nvidia-smi
```

## 安装海康 MVS Linux SDK

如已安装 SDK 可跳过。否则请从海康机器人官方获取 Linux x86_64 安装包并放到以下路径，或用 bash install_mvs_sdk_ubuntu22.sh /path/to/MVS.deb 指定实际文件。

```text
Installers/MVS_Linux_x86_64/MVS-5.0.2_x86_64_20260728.deb
```

在新 Ubuntu 22.04 电脑上执行：

```bash
cd RGB
bash install_mvs_sdk_ubuntu22.sh
```

安装完成后，通常应能看到：

```text
/opt/MVS/lib/64/libMvCameraControl.so
```

## 安装 Python 依赖

### 创建固定名称的 Conda 环境

本项目统一使用名为 `color_detector` 的 Conda 环境。新电脑部署时请保持该名称不变：

```bash
conda create -y -n color_detector python=3.11 pip tk ffmpeg
conda activate color_detector
```

确认当前环境名称和 Python 版本：

```bash
echo "$CONDA_DEFAULT_ENV"
python --version
```

正常应分别显示 `color_detector` 和 `Python 3.11.x`。后续安装、检查、配置和启动程序前，都应先执行：

```bash
conda activate color_detector
```

### 安装项目依赖

```bash
cd RGB
conda activate color_detector
bash install_python_deps_ubuntu22.sh
```

如果你的驱动不适配 `cu121`，请按 PyTorch 官方命令安装与你驱动匹配的 CUDA 版本，然后再执行：

```bash
python -m pip install -r requirements_linux.txt
```

安装脚本固定使用相互兼容的 `torch 2.5.1+cu121` 和 `torchvision 0.20.1+cu121`。脚本使用 PyTorch 官方 CUDA 索引作为附加源，同时从 PyPI 获取 cuDNN 等普通依赖；不要把 `--extra-index-url` 改成 `--index-url`。

## 检查

```bash
conda activate color_detector
bash check_linux_env.sh
```

重点确认：

```text
CUDA available: True
libMvCameraControl.so 存在
weights/vis_0812_add.pt 存在
```

## 配置

```bash
conda activate color_detector
bash open_config_gui.sh
```

该命令会启动本机 HTML 控制中心并打开 `http://127.0.0.1:8765`。
页面可用于编辑与校验配置、启动/停止检测、查看日志；检测启动后的实时画面和曝光控制位于
`http://127.0.0.1:8766`。原 Tk 配置页仍可通过 `python3 config_gui.py` 手动打开。

或直接编辑：

```text
0824_color_three_config.yaml
```

每个启用相机都必须在配置界面选择实际安装的 12mm、16mm 或 50mm 镜头并保存。
程序启动时会根据镜头 H/V FOV 和原始画面重新计算 `fx/fy`；未选择镜头时会拒绝启动，
避免使用错误内参静默上报错误角度。

### RTK 角度标定

RTK 标定工作台可为每台相机填写实际经度、纬度、高程和 RTK MQTT 数据源。
实时监控页支持两种标定方式：

- `鼠标点击标定`：收到新鲜 RTK 点后，在对应相机画面中点击无人机中心。
- `YOLO 自动标定`：画面中只有一个匹配目标时，自动使用检测框中心采样。

每台相机独立累积样本，至少取得 6 个有效点后可计算方位/俯仰拟合。取点和计算拟合都不会
改变正在使用的角度；只有确认结果并点击“应用拟合修正”后，修正才会写入
`camera_calibration.json` 并用于 MQTT/ZMQ 检测上报。标定页会集中显示全部相机的原始角度、
已应用修正、最终角度、点数和状态。相机经纬度为 `0,0` 时会拒绝 RTK 标定，防止生成错误修正。

ZMQ 模式下，相机预览始终运行；`start` 开启 YOLO 与目标上报，`shutdown` 只停止 YOLO 与上报而不关闭预览。

“模型与采集”页的模型文件支持从项目内所有 `.pt` 文件下拉切换，也可点击“浏览…”选择其他位置的模型。
项目内模型保存为相对路径，便于把整个目录复制到 Linux 后继续使用。

在“通信设置”页选择 `MQTT` 或 `ZMQ`，程序同一时间只启动一种通信方式：

- MQTT 仅向 `mqtt.publish_topics.detection` 发布检测结果，不发布周期、启动或退出状态。
- ZMQ 默认在 `tcp://127.0.0.1:10002` 绑定 PUB，并连接 `tcp://127.0.0.1:10001` 作为 SUB。
- ZMQ 发布沿用 `gimbal_controller` 的 `OPTI` JSON 格式。启动后保持静默，收到 `{"cmd":"start"}`
  才从目标编号 1 开始上报；`reset` 停止上报并清零，`shutdown` 安全退出。
- MQTT/ZMQ 地址、端口及 ZMQ 发布频率都可在界面修改。
- 控制中心的“运行总览”页会实时显示当前连接状态、上报端点、累计/失败数量，
  并保留最近 30 条已提交的 MQTT 检测消息或实际发出的 ZMQ OPTI 数据帧；点击记录可展开完整 JSON。

常用参数：

```yaml
model:
  path: weights/vis_0812_add.pt
  confidence_threshold: 0.1
  device: cuda:0
  imgsz: 1056

camera_settings:
  width: 4096
  height: 3000
  decimation_horizontal: 1
  decimation_vertical: 1
  acquisition_fps: 10.0

detection:
  width: 3000
  height: 4096
  resize_mode: letterbox

communication:
  mode: mqtt  # 可改为 zmq

zmq:
  pub:
    bind_host: 127.0.0.1
    bind_port: 10002
  sub:
    connect_host: 127.0.0.1
    connect_port: 10001
  send_hz: 1.0
```

实时检测固定使用原图，覆盖旧配置中的采集尺寸、降采样、检测尺寸与 imgsz。四路相机均为天空在左的竖装方式。4096×3000 解码后先顺时针旋转 90° 得到 3000×4096，再预览、存图和切片。内参及视场角使用竖屏坐标。旧 RTK 拟合需复核，勿叠加安装的 90° 滚转。每帧沿横向从 0、972、1944 开始，纵向从 0、1013、2027、3040 开始，取 12 张 1056×1056 切片。每轮有新帧的相机共同推理，四路齐备时为 48 片。检测框还原到原图后按相机、类别做 IoU 0.5 NMS。请复核标定、像素抑制半径、显存与网络带宽。

## 在控制中心调参

相机页可逐路修改安装方位角、俯仰角及竖屏水平和垂直视场角。切换镜头会填入该镜头默认值，再按实测修改。保存并重启检测后重算焦距，重新核对 RTK 标定。
模型与采集页可设置列数、行数和边长（32 的倍数）。例如 2 列 × 3 行、1536 像素为每帧 6 片。边长同时决定 YOLO 输入尺寸。单帧上限 256 片仅防止误填，显存能否容纳需实测。

## 启动

日常使用只需执行：

```bash
bash RGB.sh
```

浏览器会打开 HTML 控制中心，再从页面启动或停止检测。
如需绕过控制中心直接启动检测，仍可执行 `bash run_color_linux.sh`。

```bash
conda activate color_detector
bash run_color_linux.sh
```

正常会看到：

```text
[SDK] Linux runtime: ...
[MODEL] loaded ...
[scan] found ...
[scan] opened ...
```

如果 `debug.display: true`，会打开本地调试窗口。关闭窗口即可停止程序。

## 网络

### WSL2 网络模式

如果程序运行在 WSL2，默认 NAT 网络无法直接收到 GigE Vision 相机所在物理网卡的设备发现广播。请在 Windows 用户目录的 `%USERPROFILE%\.wslconfig` 中配置：

```ini
[wsl2]
networkingMode=mirrored
```

保存后，在 Windows PowerShell 中执行 `wsl --shutdown`，再重新打开 Ubuntu。可用 `ip addr` 确认 WSL 已不再只有 `172.x` NAT 地址。

若启用了 VPN 或代理隧道，请确认它没有接管相机网段（本项目通常为 `192.168.1.0/24` 和 `192.168.2.0/24`），否则相机数据可能被错误路由。

一组相机建议网卡固定：

```text
192.168.1.100/24
```

程序会按 YAML 角色给相机分配：

```text
192.168.1.121
192.168.1.122
192.168.2.121
192.168.2.122
```

如果一台设备只有两个彩色相机，保留 `camera_count: 2` 即可。

## 常见问题

如果提示找不到 `libMvCameraControl.so`，说明 Linux MVS SDK 没安装，或路径不是 `/opt/MVS`。可以这样指定：

```bash
MVS_ROOT=/你的/MVS/安装路径 bash run_color_linux.sh
```

如果 CUDA 是 False，先检查：

```bash
nvidia-smi
python3 -c "import torch; print(torch.cuda.is_available())"
```

如果没有图形桌面，先把配置改成：

```yaml
debug:
  display: false
```
