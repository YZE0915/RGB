import sys, socket, ctypes
sys.path.insert(0, '/workspace/MVS-5.0.0_aarch64_20260421/MvImport')
from MvCameraControl_class import *

def ip_to_str(n):
    return socket.inet_ntoa(n.to_bytes(4,'big'))

def cstr(arr):
    return bytes(arr).split(b'\0',1)[0].decode(errors='ignore')

lst = MV_CC_DEVICE_INFO_LIST()
ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE, lst)
print('ENUM', ret, 'count', lst.nDeviceNum, flush=True)
targets = {'192.168.2.103','192.168.2.101','192.168.137.101'}
for i in range(lst.nDeviceNum):
    st = ctypes.cast(lst.pDeviceInfo[i], ctypes.POINTER(MV_CC_DEVICE_INFO)).contents
    ip = ip_to_str(st.SpecialInfo.stGigEInfo.nCurrentIp)
    user = cstr(st.SpecialInfo.stGigEInfo.chUserDefinedName)
    model = cstr(st.SpecialInfo.stGigEInfo.chModelName)
    print('FOUND', i, ip, user, model, flush=True)
    if ip not in targets:
        continue
    for name, mode in [('Monitor', MV_ACCESS_Monitor), ('Control', MV_ACCESS_Control), ('Exclusive', MV_ACCESS_Exclusive)]:
        cam = MvCamera()
        r = cam.MV_CC_CreateHandle(st)
        if r != 0:
            print(ip, name, 'CreateHandle', r, flush=True); continue
        r = cam.MV_CC_OpenDevice(mode, 0)
        print(ip, user, name, 'OpenDevice ret=', r, flush=True)
        if r == 0:
            cam.MV_CC_CloseDevice()
        cam.MV_CC_DestroyHandle()
