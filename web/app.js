let cfg={}, currentMode='mqtt', dirty=false, runtimeCameraKey=null, runtimeBusy=false, runtimeCameras=[];
let reportMessageKey='';
const lensPresets={
  '12mm':{model:'MVL-KF1228M-12MPE',hfov_deg:46.66,vfov_deg:60.98,dfov_deg:72.26},
  '16mm':{model:'16mm',hfov_deg:35.6,vfov_deg:46.3,dfov_deg:56.266242},
  '50mm':{model:'MVL-KF5024M-25MP',hfov_deg:11.82,vfov_deg:16.09,dfov_deg:19.87}
};
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
const get=(o,path,fallback='')=>path.split('.').reduce((v,k)=>v?.[k],o)??fallback;
const set=(o,path,value)=>{const p=path.split('.');let v=o;p.slice(0,-1).forEach(k=>v=v[k]??=(/^\d+$/.test(p[p.indexOf(k)+1])?[]:{}));v[p.at(-1)]=value};
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function toast(msg,error=false){const t=$('#toast');t.textContent=msg;t.className=error?'show error':'show';clearTimeout(t.timer);t.timer=setTimeout(()=>t.className='',2600)}
async function api(path,method='GET',body){const r=await fetch('/api/'+path,{method,headers:{'Content-Type':'application/json'},body:body?JSON.stringify(body):undefined});const j=await r.json();if(!r.ok)throw Error(j.error||'操作失败');return j}
function field(label,path,type='text',options=null,wide=false){let value=get(cfg,path,'');const input=options?`<select data-path="${path}">${options.map(x=>`<option ${String(x[0])===String(value)?'selected':''} value="${esc(x[0])}">${esc(x[1])}</option>`).join('')}</select>`:`<input data-path="${path}" type="${type}" value="${esc(value)}">`;return `<div class="field ${wide?'wide':''}"><label>${label}</label>${input}</div>`}
function bindFields(root=document){root.querySelectorAll('[data-path]').forEach(el=>el.addEventListener('change',()=>{let v=el.value;if(el.type==='number')v=Number(v);set(cfg,el.dataset.path,v);dirty=true;syncAdvanced();renderOverview()}))}
function renderOverview(){const n=+get(cfg,'camera_identity.camera_count',0);$('#metricCams').textContent=n+' 台';$('#metricDevice').textContent=get(cfg,'model.device','--');$('#metricComm').textContent=get(cfg,'communication.mode','--').toUpperCase();$('#metricFps').textContent=get(cfg,'camera_settings.acquisition_fps','--')+' FPS';const saveFps=$('#overviewImageSaveFps');if(saveFps){saveFps.max=String(get(cfg,'camera_settings.acquisition_fps',10));if(document.activeElement!==saveFps)saveFps.value=String(get(cfg,'image_save.fps',1))}$('#cameraSummary').innerHTML=(get(cfg,'camera_identity.roles',[]).slice(0,n)).map((c,i)=>`<div class="camchip"><b>CAM ${String(i+1).padStart(2,'0')} · ${esc(c.camera_id)}</b><small>${esc(c.ip)} · ${esc(c.lens?.type||'未选镜头')}</small></div>`).join('')||'<span>尚未配置相机</span>'}
function applyLensPreset(index,lensType){const preset=lensPresets[lensType];if(!preset)return;const lens=get(cfg,`camera_identity.roles.${index}.lens`,{});Object.assign(lens,preset,{type:lensType});set(cfg,`camera_identity.roles.${index}.lens`,lens);dirty=true;renderCameras();renderOverview();syncAdvanced()}
function renderCameras(){const roles=get(cfg,'camera_identity.roles',[]);$('#cameraCount').value=get(cfg,'camera_identity.camera_count',2);$('#cameraForms').innerHTML=roles.slice(0,4).map((c,i)=>`<article class="camera-card ${i>=+$('#cameraCount').value?'disabled':''}"><h3>相机 ${i+1}<span class="badge">${i<+$('#cameraCount').value?'已启用':'备用'}</span></h3><div class="formgrid">${field('相机编号',`camera_identity.roles.${i}.camera_id`)}${field('名称',`camera_identity.roles.${i}.name`)}${field('固定 IP',`camera_identity.roles.${i}.ip`)}${field('硬件序列号',`camera_identity.roles.${i}.serial`)}${field('水平角 / 安装方位角（°）',`camera_identity.roles.${i}.azimuth_deg`,'number')}${field('安装俯仰角（度）',`camera_identity.roles.${i}.elevation_deg`,'number')}${field('镜头类型',`camera_identity.roles.${i}.lens.type`,'text',[['16mm','16mm'],['12mm','12mm'],['50mm','50mm']])}${field('水平视场角（度）',`camera_identity.roles.${i}.lens.hfov_deg`,'number')}${field('垂直视场角（度）',`camera_identity.roles.${i}.lens.vfov_deg`,'number')}${field('主点 cx',`camera_identity.roles.${i}.intrinsics.cx`,'number')}${field('主点 cy',`camera_identity.roles.${i}.intrinsics.cy`,'number')}</div></article>`).join('');bindFields($('#cameraForms'));$('#cameraForms').querySelectorAll('input[type=number]').forEach(el=>el.step='any');$('#cameraForms').querySelectorAll('[data-path$=".lens.type"]').forEach(el=>{el.addEventListener('change',()=>applyLensPreset(Number(el.dataset.path.split('.')[2]),el.value))})}
function renderImageSaveConfig(){$('#imageSaveForm .formgrid').innerHTML=field('图片总文件夹','image_save.base_dir','text',null,true);bindFields($('#imageSaveForm'))}
function updateTileSummary(){
  const box=$('#tileSummary');if(!box)return;
  const read=k=>Number(document.querySelector('[data-path="detection.tile_'+k+'"]').value);
  const c=read('cols'),r=read('rows'),s=read('size'),n=Number($('#cameraCount').value);
  let msg='';
  if(![c,r,s].every(x=>Number.isInteger(x)&&x>0)||s%32||s>3000)msg='行列需为正整数，边长需为 32 的倍数且不超过 3000。';
  else if(c*s<3000||r*s<4096)msg='覆盖竖图至少需要 '+Math.ceil(3000/s)+' 列 × '+Math.ceil(4096/s)+' 行。';
  else if(c*r>256||c>3001-s||r>4097-s)msg='切片位置重复或超过每帧 256 片。';
  box.style.color=msg?'#d97706':'';
  box.textContent=(msg||('完整覆盖 3000×4096 · 每帧 '+c*r+' 片 · '+n+' 路最多 '+n*c*r+' 片 · 横向/纵向平均重叠 '+Math.round((c*s-3000)/(c-1))+' / '+Math.round((r*s-4096)/(r-1))+' px'))+' 保存后重启检测生效。';
}
function renderModel(){const models=[...new Set([get(cfg,'model.path'), 'weights/best_14000_0730.pt','weights/vis_0812_add.pt','weights/vis_0722_normal.pt'])].filter(Boolean);$('#modelForm').innerHTML=field('模型文件','model.path','text',models.map(x=>[x,x]),true)+field('置信度阈值','model.confidence_threshold','number')+field('推理设备','model.device')+field('切片列数','detection.tile_cols','number')+field('切片行数','detection.tile_rows','number')+field('切片边长（像素，32 的倍数）','detection.tile_size','number')+'<div style="grid-column:1/-1" id="tileSummary" role="status"></div>'+field('推理帧率上限','model.inference_fps','number')+field('固定背景虚警抑制','false_positive_suppression.enabled','text',[[true,'开启'],[false,'关闭']])+field('固定位置半径（px）','false_positive_suppression.match_radius_px','number')+field('最少命中次数','false_positive_suppression.min_hits','number')+field('固定持续时间（秒）','false_positive_suppression.min_duration_sec','number')+field('抑制保持时间（秒）','false_positive_suppression.hold_time_sec','number')+field('位置遗忘时间（秒）','false_positive_suppression.forget_time_sec','number')+field('抑制置信度上限','false_positive_suppression.suppress_confidence_below','number');$('#captureForm').innerHTML='<div>4096×3000 顺时针旋转 90° → 3000×4096</div>'+field('采集帧率','camera_settings.acquisition_fps','number')+field('曝光上限（μs）','camera_settings.auto_exposure_upper_us','number')+field('启动监控页面','debug.display','text',[[true,'开启'],[false,'关闭']]);bindFields($('#model'));$('#modelForm').querySelectorAll('[data-path^="detection.tile_"]').forEach(el=>{el.min=1;if(el.dataset.path.endsWith('size'))el.step=32;el.oninput=updateTileSummary});updateTileSummary()}
function renderComm(){
  currentMode=get(cfg,'communication.mode','mqtt');
  $$('.protocol-switch button').forEach(button=>{
    button.classList.toggle('active',button.dataset.mode===currentMode);
  });
  let html='';
  if(currentMode==='mqtt'){
    html+=field('服务器地址','mqtt.host');
    html+=field('端口','mqtt.port','number');
    html+=field('保存 MQTT 上报 TXT','mqtt.log_enabled','text',[[true,'开启'],[false,'关闭']]);
    html+=field('MQTT 日志目录','mqtt.log_dir');
    html+=field('订阅主题（逗号分隔）','mqtt.subscribe_topics_text','text',null,true);
    html+=field('检测上报主题','mqtt.publish_topics.detection','text',null,true);
  }else{
    html+=field('PUB 绑定地址','zmq.pub.bind_host');
    html+=field('PUB 绑定端口','zmq.pub.bind_port','number');
    html+=field('SUB 连接地址','zmq.sub.connect_host');
    html+=field('SUB 连接端口','zmq.sub.connect_port','number');
    html+=field('发布频率（Hz）','zmq.send_hz','number');
    html+=field('方位角匹配门限','zmq.id_gate_az_deg','number');
    html+=field('俯仰角匹配门限','zmq.id_gate_el_deg','number');
    html+=field('目标最大存活时间','zmq.id_max_age_s','number');
  }
  $('#commForm .formgrid').innerHTML=html;
  if(currentMode==='mqtt'){
    $('[data-path="mqtt.subscribe_topics_text"]').value=get(cfg,'mqtt.subscribe_topics',[]).join(', ');
  }
  bindFields($('#commForm'));
}
function renderCalibrationConfig(){
  $('#calibrationConfig .formgrid').innerHTML=
    field('启用 RTK MQTT','calibration.rtk_mqtt.enabled','text',[[true,'开启'],[false,'关闭']])+
    field('RTK MQTT 地址','calibration.rtk_mqtt.host')+
    field('RTK MQTT 端口','calibration.rtk_mqtt.port','number')+
    field('RTK 主题','calibration.rtk_mqtt.topic')+
    field('YOLO 自动标定类别（空=唯一目标）','calibration.auto_class_name');
  bindFields($('#calibrationConfig'));
}
function syncAdvanced(){const editor=$('#advancedEditor');if(document.activeElement!==editor)editor.value=JSON.stringify(cfg,null,2)}
function applyAdvanced(){try{cfg=JSON.parse($('#advancedEditor').value);dirty=true;renderAll();return true}catch(e){toast('完整配置格式错误：'+e.message,true);return false}}
function renderAll(){renderOverview();renderCameras();renderImageSaveConfig();renderModel();renderComm();renderCalibrationConfig();$('#advancedEditor').value=JSON.stringify(cfg,null,2)}
async function load(){try{cfg=await api('config');cfg.mqtt??={};cfg.mqtt.log_enabled??=true;cfg.mqtt.log_dir||='mqtt_logs';cfg.mqtt.log_filename_prefix||='mqtt_reports';cfg.image_save??={};cfg.image_save.base_dir||='image_captures';cfg.image_save.fps??=1;delete cfg.image_save.jpeg_quality;cfg.mqtt.subscribe_topics_text=(cfg.mqtt.subscribe_topics||[]).join(', ');renderAll()}catch(e){toast(e.message,true)}}
async function save(validateOnly=false){if(!applyAdvanced())return;if(typeof cfg.debug?.display==='string')cfg.debug.display=cfg.debug.display==='true';if(typeof cfg.calibration?.rtk_mqtt?.enabled==='string')cfg.calibration.rtk_mqtt.enabled=cfg.calibration.rtk_mqtt.enabled==='true';if(typeof cfg.false_positive_suppression?.enabled==='string')cfg.false_positive_suppression.enabled=cfg.false_positive_suppression.enabled==='true';if(typeof cfg.mqtt?.log_enabled==='string')cfg.mqtt.log_enabled=cfg.mqtt.log_enabled==='true';if(cfg.mqtt?.subscribe_topics_text!==undefined){cfg.mqtt.subscribe_topics=cfg.mqtt.subscribe_topics_text.split(',').map(x=>x.trim()).filter(Boolean);delete cfg.mqtt.subscribe_topics_text}try{const r=await api(validateOnly?'validate':'config','POST',cfg);toast(validateOnly?'配置校验通过':'配置已保存，已自动备份');dirty=false;if(!validateOnly)await load()}catch(e){toast(e.message,true)}}
async function status(){try{const s=await api('status');$('#sideDot').classList.toggle('on',s.running);$('#sideStatus').textContent=s.running?`视觉服务运行中 · PID ${s.pid}`:'视觉服务未启动';$('#runTitle').textContent=s.running?'视觉服务运行中':'系统待机';$('#runDesc').textContent=s.running?'相机画面已启动，YOLO 检测可独立开关':'无需完成 RTK 标定，可独立启动相机与 YOLO';$('#runIcon').textContent=s.running?'▶':'■';$('.orb').classList.toggle('on',s.running);$('#runBtn').textContent=s.running?'停止视觉服务':'启动视觉服务';$('#runBtn').className=s.running?'btn stop':'btn start';$('#runBtn').dataset.running=s.running?'1':'0'}catch(e){}}
async function logs(){try{const r=await api('logs');const out=$('#logOutput');out.textContent=r.lines.join('\n')||'暂无日志';out.scrollTop=out.scrollHeight}catch(e){}}
const titles={overview:['运行总览','查看系统状态并控制检测任务'],cameras:['相机配置','管理身份、网络、镜头和安装方向'],model:['模型与采集','配置 YOLO 推理和工业相机采集参数'],communication:['通信设置','选择 MQTT 或 ZMQ 检测结果上报'],calibration:['RTK 标定','使用无人机 RTK 修正相机方位角和俯仰角'],advanced:['高级配置','编辑配置文件中的全部字段'],logs:['运行日志','观察相机、模型和通信状态']};
function navigate(id){$$('.nav,.view').forEach(x=>x.classList.remove('active'));$(`.nav[data-view="${id}"]`).classList.add('active');$('#'+id).classList.add('active');[$('#pageTitle').textContent,$('#pageHint').textContent]=titles[id];if(id==='advanced')syncAdvanced();if(id==='logs')logs()}
async function openCalibration(){
  const popup=window.open('/calibration-loading.html','rtkCalibration','popup=yes,width=1500,height=920,resizable=yes,scrollbars=yes');
  if(!popup){toast('浏览器阻止了标定窗口，请允许本页弹出窗口',true);return}
  try{
    await api('calibration-start','POST');
    for(let attempt=0;attempt<90;attempt++){
      if(popup.closed)return;
      const state=await api('runtime-status');
      if(state.running){popup.location.replace('http://127.0.0.1:8766/');toast('RTK 标定画面已就绪');return}
      await new Promise(resolve=>setTimeout(resolve,500));
    }
    throw Error('相机服务启动超时，请查看运行日志');
  }catch(e){
    popup.location.replace('/calibration-loading.html?error='+encodeURIComponent(e.message));
    toast('无法打开 RTK 标定：'+e.message,true);
  }
}
$$('.nav').forEach(b=>b.onclick=()=>b.dataset.view==='calibration'?openCalibration():navigate(b.dataset.view));$$('[data-jump]').forEach(b=>b.onclick=()=>navigate(b.dataset.jump));
$('#cameraCount').onchange=()=>{set(cfg,'camera_identity.camera_count',Number($('#cameraCount').value));dirty=true;renderCameras();renderOverview();updateTileSummary();syncAdvanced()};
$$('.protocol-switch button').forEach(b=>b.onclick=()=>{set(cfg,'communication.mode',b.dataset.mode);currentMode=b.dataset.mode;dirty=true;renderComm();renderOverview();syncAdvanced()});
$('#formatBtn').onclick=()=>applyAdvanced()&&syncAdvanced();$('#validateBtn').onclick=()=>save(true);$('#saveBtn').onclick=()=>save(false);
$('#runBtn').onclick=async()=>{try{if($('#runBtn').dataset.running==='1'){await api('stop','POST');toast('视觉服务已停止')}else{if(dirty)await save(false);await api('start','POST');toast('视觉服务正在启动')}setTimeout(status,400)}catch(e){toast(e.message,true)}};
async function runtimeStatus(){
  if(runtimeBusy)return;
  runtimeBusy=true;
  try{
    const s=await api('runtime-status');
    renderReportMonitor(s.communication||{});
    const cameras=Array.isArray(s.cameras)?s.cameras:[];
    runtimeCameras=cameras;
    $('#previewModeBtn').classList.toggle('active',s.running&&!s.detection_enabled);
    $('#detectModeBtn').classList.toggle('active',s.running&&s.detection_enabled);
    $('#runtimeHint').textContent=!s.running?'正在等待实时画面服务…':cameras.length?`${cameras.length} 台相机在线 · ${s.detection_enabled?'YOLO 检测已开启':'当前只显示原始画面'}`:'视觉服务已启动，正在连接相机…';
    const key=cameras.map(c=>`${c.ip}|${c.name}`).join(';');
    if(key!==runtimeCameraKey){
      runtimeCameraKey=key;
      $('#mainLiveGrid').innerHTML=cameras.length?cameras.map((c,i)=>`<article class="main-live-card"><div class="main-live-title"><b>在线 · ${esc(c.name)}</b><small>${esc(c.ip)}</small></div><img id="mainFrame${i}" alt="${esc(c.name)} 实时画面"><div class="main-live-status" id="mainFrameStatus${i}">${esc(c.status)}</div><div class="main-live-controls"><button onclick="setRuntimeImageSaving('${esc(c.ip)}','start')">保存该相机原图</button><button onclick="setRuntimeImageSaving('${esc(c.ip)}','stop')">停止保存</button><button onclick="setRuntimeExposure('${esc(c.ip)}',0)">关闭曝光</button><button onclick="setRuntimeExposure('${esc(c.ip)}',1)">单次曝光</button><button onclick="setRuntimeExposure('${esc(c.ip)}',2)">连续曝光</button></div></article>`).join(''):`<div class="runtime-empty">${s.running?'正在扫描并连接 GigE 相机…':'点击“启动视觉服务”后即可查看画面'}</div>`;
    }
    cameras.forEach((c,i)=>{
      const label=$(`#mainFrameStatus${i}`);
      if(label)label.textContent=`${c.status||'画面采集中'} · ${c.saving?'正在保存原图':'未保存'} · 已保存 ${Number(c.saved||0)} 张`;
    });
  }catch(e){
    runtimeCameras=[];
    $('#runtimeHint').textContent='实时画面服务暂未就绪';
    renderReportMonitor({mode:currentMode,state:'offline',messages:[]});
  }finally{runtimeBusy=false}
}
function renderReportMonitor(comm){
  const stateText={online:'MQTT 在线',reporting:'ZMQ 上报中',waiting:'等待 START',offline:'未连接'}[comm.state]||'未运行';
  const dot=$('#reportDot'),state=$('#reportState'),total=$('#reportTotal'),endpoint=$('#reportEndpoint'),box=$('#reportMessages');
  if(!dot||!state||!total||!endpoint||!box)return;
  dot.className=comm.reporting?'on':comm.state==='waiting'?'waiting':'';
  state.textContent=stateText;
  total.textContent=`${Number(comm.total_reported||0)} 条 · 失败 ${Number(comm.failures||0)}`;
  const logInfo=comm.mqtt_log;
  endpoint.textContent=(comm.endpoint||'启动视觉服务后显示实际上报的数据')+(logInfo?.enabled?` · TXT：${logInfo.path||'等待首条 MQTT 上报后创建'}`:'');
  const messages=Array.isArray(comm.messages)?comm.messages:[];
  const key=messages.map(x=>x.sequence).join(',')+'|'+comm.state;
  if(key===reportMessageKey)return;
  reportMessageKey=key;
  if(!messages.length){box.innerHTML='<div class="report-empty">暂无上报数据；开启 YOLO 检测并发现目标后将自动显示</div>';return}
  box.innerHTML=messages.slice().reverse().map(item=>{
    const when=item.reported_at_iso?new Date(item.reported_at_iso).toLocaleTimeString('zh-CN',{hour12:false,fractionalSecondDigits:3}):'--';
    const body=esc(JSON.stringify(item.payload));
    return `<div class="report-line"><span class="report-protocol">${esc(item.protocol)}</span><time>${esc(when)}</time><b>#${Number(item.sequence||0)}</b><em>${Number(item.target_count||0)}目标</em><code>${body}</code></div>`;
  }).join('');
  box.scrollTop=box.scrollHeight;
}
function refreshRuntimeFrames(){
  const stamp=Date.now();
  runtimeCameras.forEach((c,i)=>{
    const img=$(`#mainFrame${i}`);
    if(!img||img.dataset.loading==='1')return;
    img.dataset.loading='1';
    img.onload=img.onerror=()=>{img.dataset.loading='0'};
    img.src=`/api/runtime-frame?ip=${encodeURIComponent(c.ip)}&t=${stamp}`;
  });
}
async function setRuntimeDetection(action){try{await api(`runtime-detection?action=${action}`,'POST');toast(action==='start'?'YOLO 检测已开启':'已切换为只显示画面');runtimeStatus()}catch(e){toast('实时画面服务尚未就绪，可直接打开 RTK 标定窗口自动启动',true)}}
function readOverviewImageSaveFps(){const input=$('#overviewImageSaveFps');const fps=Number(input.value);const max=Number(get(cfg,'camera_settings.acquisition_fps',10));if(!Number.isFinite(fps)||fps<0.1||fps>max)throw Error(`保存帧率必须在 0.1 到 ${max} FPS 之间`);if(Number(get(cfg,'image_save.fps',1))!==fps){set(cfg,'image_save.fps',fps);dirty=true;syncAdvanced()}return fps}
async function applyRuntimeImageSaveFps(){try{const fps=readOverviewImageSaveFps();await api(`runtime-image-save-rate?fps=${encodeURIComponent(fps)}`,'POST');toast(`原图保存帧率已应用：${fps} FPS`);runtimeStatus()}catch(e){toast(e.message.includes('Connection refused')?'视觉服务未启动；点击右上角“保存配置”后将在下次启动生效':'应用保存帧率失败：'+e.message,true)}}
async function setRuntimeImageSaving(ip,action){try{if(action==='start'){const fps=readOverviewImageSaveFps();await api(`runtime-image-save-rate?fps=${encodeURIComponent(fps)}`,'POST')}const r=await api(`runtime-image-save?ip=${encodeURIComponent(ip)}&action=${action}`,'POST');toast(action==='start'?`开始以 ${get(cfg,'image_save.fps',1)} FPS 保存${ip==='all'?'全部相机':'该相机'}原始图片：${r.directory||'配置目录'}`:`已停止保存${ip==='all'?'全部相机':'该相机'}图片`);runtimeStatus()}catch(e){toast('保存图片失败：'+e.message,true)}}
async function setRuntimeExposure(ip,mode){try{await api(`runtime-exposure?ip=${encodeURIComponent(ip)}&mode=${mode}`,'POST');toast(`${ip==='all'?'全部相机':'该相机'}：`+{0:'已关闭曝光',1:'已触发单次曝光',2:'已开启连续曝光'}[mode]);runtimeStatus()}catch(e){toast('曝光设置失败：'+e.message,true)}}
$('#previewModeBtn').onclick=()=>setRuntimeDetection('preview');
$('#detectModeBtn').onclick=()=>setRuntimeDetection('start');
$('#overviewImageSaveFps').onchange=()=>{try{readOverviewImageSaveFps()}catch(e){toast(e.message,true);renderOverview()}};
$('#applyImageSaveFpsBtn').onclick=applyRuntimeImageSaveFps;
$('#startImageSaveBtn').onclick=()=>setRuntimeImageSaving('all','start');
$('#stopImageSaveBtn').onclick=()=>setRuntimeImageSaving('all','stop');
$('#exposureOffBtn').onclick=()=>setRuntimeExposure('all',0);
$('#exposureOnceBtn').onclick=()=>setRuntimeExposure('all',1);
$('#exposureContinuousBtn').onclick=()=>setRuntimeExposure('all',2);
$('#openCalibrationBtn').onclick=openCalibration;
window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue=''}});load();status();runtimeStatus();setInterval(status,2000);setInterval(logs,1200);setInterval(runtimeStatus,1000);setInterval(refreshRuntimeFrames,100);
