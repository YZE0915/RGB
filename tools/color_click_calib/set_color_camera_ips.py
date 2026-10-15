import sys, socket, ctypes, time
sys.path.insert(0, '/opt/MVS/Samples/aarch64/Python/MvImport')
from MvCameraControl_class import *

TARGET_BY_USER = {
    'RW1': '192.168.1.121',
    'RT1': '192.168.1.122',
    'RT2': '192.168.1.123',
}
MASK = '255.255.255.0'
GATEWAY = '192.168.1.1'

def ip_to_str(n):
    return socket.inet_ntoa(int(n).to_bytes(4, 'big'))

def str_to_ip(s):
    return int.from_bytes(socket.inet_aton(s), 'big')

def cstr(arr):
    return bytes(arr).split(b'\0', 1)[0].decode(errors='ignore')

def enum_devices():
    devs = MV_CC_DEVICE_INFO_LIST()
    ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE, devs)
    print(f'[ENUM] ret={ret} count={devs.nDeviceNum}', flush=True)
    out=[]
    for i in range(devs.nDeviceNum):
        st = ctypes.cast(devs.pDeviceInfo[i], ctypes.POINTER(MV_CC_DEVICE_INFO)).contents
        info = st.SpecialInfo.stGigEInfo
        ip = ip_to_str(info.nCurrentIp)
        user = cstr(info.chUserDefinedName)
        model = cstr(info.chModelName)
        serial = cstr(info.chSerialNumber)
        print(f'[FOUND] idx={i} ip={ip} user={user} model={model} serial={serial}', flush=True)
        out.append((st, ip, user, model, serial))
    return out

print('[BEFORE]')
devs = enum_devices()
for st, ip, user, model, serial in devs:
    if user not in TARGET_BY_USER:
        continue
    target = TARGET_BY_USER[user]
    if ip == target:
        print(f'[SKIP] {user} already {ip}', flush=True)
        continue
    cam = MvCamera()
    ret = cam.MV_CC_CreateHandle(st)
    print(f'[HANDLE] {user} {ip}->{target} ret={ret}', flush=True)
    if ret != 0:
        continue
    try:
        ret = cam.MV_CC_OpenDevice(MV_ACCESS_Control, 0)
        print(f'[OPEN] {user} ret={ret}', flush=True)
        if ret != 0:
            continue
        ret = cam.MV_GIGE_ForceIpEx(str_to_ip(target), str_to_ip(MASK), str_to_ip(GATEWAY))
        print(f'[FORCE_IP] {user} {ip}->{target} ret={ret}', flush=True)
        cam.MV_CC_CloseDevice()
    finally:
        cam.MV_CC_DestroyHandle()

print('[WAIT] 5s for re-enumeration...', flush=True)
time.sleep(5)
print('[AFTER]')
enum_devices()
