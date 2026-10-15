import sys, socket, ctypes, time
sys.path.insert(0, '/opt/MVS/Samples/aarch64/Python/MvImport')
from MvCameraControl_class import *
TARGET_BY_USER={'RW1':'192.168.1.121','RT1':'192.168.1.122','RT2':'192.168.1.123'}
MASK='255.255.255.0'; GW='192.168.1.1'
def ip_to_str(n): return socket.inet_ntoa(int(n).to_bytes(4,'big'))
def str_to_ip(s): return int.from_bytes(socket.inet_aton(s),'big')
def cstr(arr): return bytes(arr).split(b'\0',1)[0].decode(errors='ignore')
lst=MV_CC_DEVICE_INFO_LIST(); ret=MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE,lst)
print('[ENUM]',ret,lst.nDeviceNum,flush=True)
for i in range(lst.nDeviceNum):
    st=ctypes.cast(lst.pDeviceInfo[i],ctypes.POINTER(MV_CC_DEVICE_INFO)).contents
    info=st.SpecialInfo.stGigEInfo; ip=ip_to_str(info.nCurrentIp); user=cstr(info.chUserDefinedName); serial=cstr(info.chSerialNumber)
    print('[FOUND]',i,ip,user,serial,flush=True)
    if user not in TARGET_BY_USER: continue
    cam=MvCamera(); r=cam.MV_CC_CreateHandle(st); print('[HANDLE]',user,r,flush=True)
    if r==0:
        r=cam.MV_GIGE_ForceIpEx(str_to_ip(TARGET_BY_USER[user]), str_to_ip(MASK), str_to_ip(GW))
        print('[FORCE_NO_OPEN]',user,ip,'->',TARGET_BY_USER[user],'ret=',r,flush=True)
        cam.MV_CC_DestroyHandle()
time.sleep(5)
lst=MV_CC_DEVICE_INFO_LIST(); ret=MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE,lst)
print('[AFTER_ENUM]',ret,lst.nDeviceNum,flush=True)
for i in range(lst.nDeviceNum):
    st=ctypes.cast(lst.pDeviceInfo[i],ctypes.POINTER(MV_CC_DEVICE_INFO)).contents
    info=st.SpecialInfo.stGigEInfo
    print('[AFTER]',i,ip_to_str(info.nCurrentIp),cstr(info.chUserDefinedName),cstr(info.chSerialNumber),flush=True)
