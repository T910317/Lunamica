const el = id => document.getElementById(id),
  put = (id, v) => el(id).textContent = v,
  // Safe in element text and in quoted attribute values.
  esc = s => String(s).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;').replaceAll("'", '&#39;'),
  // A value shown as a number. Anything that is not a finite number becomes 0, so it cannot carry markup.
  num = v => typeof v === 'number' && Number.isFinite(v) ? v : 0,
  clock = () => new Date().toLocaleTimeString('en-GB', {
    hour12: false
  });
document.querySelector("main").inert = true;
const api = createLunamica(window.lunamicaTransport || httpTransport());
let data,
  slots = [],
  events = [],
  models,
  sel = 0,
  editing,
  paused = false,
  holding = false,
  frozen = [],
  history = [[], [], [], []],
  matrix = [],
  chosen = -1,
  phase = 0,
  rev = 0,
  frame = 0,
  requestId = 0;
const cur = () => slots[sel],
  cap = () => data.capacity,
  used = () => data.metrics.usedGB;
const active = s => s.active,
  waiting = s => s.queued,
  gb = s => s.estimateGB,
  tag = s => 'S' + String(s.id).padStart(2, '0');
function apply(next) {
  if (next.version !== 1 || next.simulation !== true) throw Error('需要 v1 模擬服務');
  document.querySelector("main").inert = false;
  const prev = cur();
  data = next;
  slots = data.slots;
  events = data.events;
  const changed=JSON.stringify(models)!==JSON.stringify(data.models);
  models = data.models;
  el('host').selectedIndex = cap() === 16 ? 1 : 0;
  if (changed) el('model').innerHTML = models.map((m, i) => '<option value="' + i + '">' + esc(m[0]) + ' · ' + esc(m[1]) + '</option>').join('');
  put('load', data.auto ? '停止併發' : '模擬併發');
  const i = Math.max(0, slots.findIndex(s => s.id === (next.selected ?? prev?.id)));
  if (changed || next.selected || !prev || prev.id !== slots[i].id || prev.m !== slots[i].m || prev.live !== slots[i].live) selectSlot(i);else if (JSON.stringify(prevSlots) !== JSON.stringify(slots)) render();
  prevSlots = slots;
  if (!holding) sources();
  stats();
  if (!el('diag').hidden) check();
  if (next.problem) tab(1);
  put('notice', '');
}
let prevSlots,
  busy = false;
async function refresh() {
  if (busy || document.hidden) return;
  const r = ++rev;
  try {
    const next = await api.state();
    if (r === rev) apply(next);
  } catch (e) {
    if (r === rev) {showANE(null);put('notice', '讀取失敗 · ' + e.message)}
  }
}
async function act(action, args = {}) {
  if (busy) return;
  busy = true;
  rev++;
  try {
    apply(await api.command(action, args));
    return true;
  } catch (e) {
    put('notice', e.message);
    if (el('modal').open) put('estimate', e.message);
  } finally {
    busy = false;
  }
}
async function resetAll() {
  aneHistory=[];
  holding = false;
  frozen = [];
  history = [[], [], [], []];
  el('level').value = el('source').value = el('query').value = '';
  put('hold', '暫停更新');
  tab(0);
  await act('reset', {
    capacity: el('host').selectedIndex ? 16 : 128
  });
}
function filtered() {
  return (holding ? frozen : events).filter(e => (!el('level').value || el('level').value === e.level) && (!el('source').value || el('source').value === e.src) && [e.src, e.msg, e.level].join(' ').toLowerCase().includes(el('query').value.toLowerCase()));
}
function showLog() {
  el('lines').innerHTML = filtered().map(e => '<div class="line"><time>' + esc(e.time) + '</time><code class="' + esc(e.level) + '">' + esc(e.level) + '</code><code>' + esc(e.src) + '</code><span>' + esc(e.msg) + '</span></div>').join('') || '沒有符合的紀錄';
}
for (let i of ['level', 'source', 'query']) el(i).oninput = showLog;
function holdLog() {
  holding = !holding;
  frozen = events.slice();
  put('hold', holding ? '恢復更新' : '暫停更新');
  showLog();
}
function sources() {
  let v = el('source').value;
  el('source').innerHTML = '<option value="">全部槽位</option><option>HOST</option>' + slots.map(s => '<option>' + esc(tag(s)) + '</option>').join('');
  el('source').value = [...el('source').options].some(o => o.value === v) ? v : '';
  showLog();
}
el('host').onchange = resetAll;
function selectSlot(i) {
  frame++;
  sel = i;
  chosen = -1;
  matrix = [];
  paused = false;
  put('freeze', 'Ⅱ 暫停');
  render();
  paint();
}
function render() {
  let s = cur();
  put('count', slots.filter(a => a.live).length + ' / ' + slots.length + ' 已載入');
  el('slots').innerHTML = slots.map((a, i) => '<button class="slot ' + (i === sel ? 'current' : '') + '" onclick="selectSlot(' + i + ')"><div class="bar"><small>' + esc(tag(a)) + ' · ' + esc(a.name) + '</small><span class="pill ' + (a.live ? 'ok' : '') + '">' + (a.live ? a.active ? '● 推理中' : '● 待命' : '未載入') + '</span></div><div class="name">' + esc(models[a.m][0]) + ' <small>' + esc(models[a.m][1]) + '</small></div><div class="bar"><small>' + esc(a.ctx) + ' · ' + esc(a.mode) + '</small><small>' + (a.live ? num(gb(a)) : 0) + ' GB</small></div><div class="track"><i style="width:' + num(100 * active(a) / a.limit) + '%"></i></div><small>執行 ' + num(active(a)) + ' / ' + num(a.limit) + '　排隊 ' + num(waiting(a)) + '</small></button>').join('');
  put('toggle', s.live ? '卸載' : '載入');
  el('send').disabled = !s.live;
  put('view', models[s.m][4] ? '專家即時調用' : 'Dense 層活動');
  put('desc', tag(s) + ' · ' + models[s.m][0] + ' · ' + (models[s.m][4] ? 'MoE / Top 8' : 'Dense') + ' · 模擬');
  put('axis', '縱軸 '+models[s.m][3]+' 層　橫軸 '+(models[s.m][4] ? models[s.m][4]+' 位專家' : '運算階段'));
  put('status', '● 模擬中　' + slots.reduce((v, a) => v + active(a), 0) + ' 執行中　' + slots.reduce((v, a) => v + waiting(a), 0) + ' 排隊中');
  if (!el('diag').hidden) check();
}
let aneHistory=[], lastCapacity
function showANE(a){
  if(lastCapacity!==cap()){aneHistory=[];lastCapacity=cap()}
  const valid=a?.source==='simulated' && a.scope==='host' && a.windowMs===1000 &&
    Number.isFinite(a.busyMs) && a.busyMs>=0 && a.busyMs<=1000 &&
    Number.isFinite(a.percent) && Math.abs(a.percent-a.busyMs/10)<0.051 &&
    Number.isFinite(a.endMs) && Math.abs(Date.now()-a.endMs)<4000
  if(!valid){
    aneHistory=[]
    put('aneNow','—')
    put('aneAvg','未取得有效取樣')
    put('aneInfo','無可用資料')
    put('aneChart','')
    return
  }
  const value=a.busyMs/10
  const t=Math.floor(a.endMs/1000)
  aneHistory=aneHistory.filter(p=>p.t>t-60 && p.t<t)
  aneHistory.push({t,value})
  const avg=aneHistory.reduce((s,p)=>s+p.value,0)/aneHistory.length
  put('aneNow',value.toFixed(1)+'%')
  put('aneAvg','平均 '+avg.toFixed(1)+'% · 峰值 '+Math.max(...aneHistory.map(p=>p.value)).toFixed(1)+'%')
  put('aneScope','整機 · 近 60 秒 · '+aneHistory.length+' 筆')
  put('aneInfo','忙碌 '+a.busyMs+' / 1000 ms')
  el('aneChart').innerHTML=Array.from({length:60},(_,i)=>{
    const p=aneHistory.find(x=>x.t===t-59+i)
    return p ? '<i title="'+(59-i)+' 秒前 · '+num(p.value)+'%"><span style="height:'+num(p.value)+'%"></span></i>' : '<i class="empty"></i>'
  }).join('')
}
function stats() {
  showANE(data.metrics.ane)
  let {
    prefill,
    decode,
    usedGB,
    hitPercent
  } = data.metrics;
  let val = [prefill, decode, usedGB, hitPercent];
  el('stats').innerHTML = ['預填充  Prefill', '解碼  Decode', '統一記憶體', '前綴命中率'].map((t, i) => {
    let h = history[i],
      c = ['#69e3bd', '#79baff', '#b7a2ff', '#ffc079'][i];
    if (!h.length) h.push(...Array(35).fill(val[i]));
    h.push(val[i]);
    if (h.length > 36) h.shift();
    let p = h.map((v, j) => j * 10 + ',' + num(32 - 28 * v / [2900, Math.max(300, ...h), cap(), 100][i])).join(' ');
    return '<article><small>' + t + '</small><div><b>' + num(val[i]).toLocaleString('en-US') + '</b><small>' + ['tok/s', 'tok/s', '/ ' + num(cap()) + ' GB', '%'][i] + '</small></div><svg preserveAspectRatio="none" viewBox="0 0 350 35"><polygon points="0,35 ' + p + ' 350,35" fill="' + c + '" opacity=".08"/><polyline points="' + p + '" fill="none" stroke="' + c + '" stroke-width="1.7" vector-effect="non-scaling-stroke"/></svg></article>';
  }).join('');
}
const canvas = el('map'),
  g = canvas.getContext('2d'),
  dense = ['輸入', '注意力', '投影', '前饋', '輸出'];
async function paint(sample = true) {
  if (!cur()) return;
  const r = ++frame;
  let result;
  if (sample && !paused) {
    try {
      result = await api.activity(cur().id);
    } catch (e) {
      put('notice', e.message);
      return;
    }
    if (r !== frame || paused || result.id !== cur().id) return;
  }
  let s = cur(),
    [,,, rows, experts] = models[s.m],
    cols = experts || 5,
    w = canvas.clientWidth,
    h = canvas.clientHeight,
    scale = window.devicePixelRatio || 1;
  if (!w) return;
  canvas.width = w * scale;
  canvas.height = h * scale;
  g.scale(scale, scale);
  let dx = (w - 30) / cols,
    dy = (h - 19) / rows;
  if (!matrix.length) matrix = new Float32Array(rows * cols);
  if (result) {
    matrix = matrix.map(v => v * .48);
    phase = result.phase;
    result.layers.forEach((ids, y) => ids.forEach(x => matrix[y * cols + x] = 1));
  }
  g.font = '10px Menlo,monospace';
  g.textBaseline = 'middle';
  for (let y = 0; y < rows; y++) {
    if (y % 5 === 0 || y === rows - 1) {
      g.fillStyle = '#92a8bc';
      g.fillText('L' + y, 0, 19 + (y + .5) * dy);
    }
    for (let x = 0; x < cols; x++) {
      let i = y * cols + x,
        v = matrix[i];
      g.fillStyle = v > .9 ? '#84ffca' : v > .4 ? '#32b39f' : v > .2 ? '#227676' : v > .08 ? '#235359' : '#20303e';
      g.fillRect(29 + x * dx, 19 + y * dy, Math.max(.7, dx - (experts ? Math.min(dx * .2, .65) : 3)), dy - 1.5);
    }
  }
  g.fillStyle = '#91a6b9';
  for (let x = 0; x < cols; x += experts ? w < 480 ? 64 : 32 : 1) g.fillText(experts ? x : dense[x], 29 + x * dx, 8);
  if (chosen >= 0) {
    g.strokeStyle = '#fff';
    g.strokeRect(29 + chosen % cols * dx, 19 + Math.floor(chosen / cols) * dy, dx, dy);
  }
  let row = chosen < 0 ? 0 : Math.floor(chosen / cols),
    ids = Array.from(matrix.slice(row * cols, (row + 1) * cols)).flatMap((v, i) => v === 1 ? [i] : []);
  put('detail', (!s.active && !paused ? s.live ? '待命中，按「送出測試」查看運算' : '槽位未載入，請先載入模型' : experts ? 'L' + row + ' · 本次選中　' + ids.join('  ') + (chosen < 0 ? '　點圖查看其他層' : '　E' + chosen % cols + (ids.includes(chosen % cols) ? ' 已選中' : ' 未選中')) : '本輪運算至 L' + phase + (chosen >= 0 ? '　檢視 L' + row + ' · ' + dense[chosen % cols] : '　亮列為近期運算層')) + (paused ? '　已凍結' : ''));
}
canvas.onclick = e => {
  let m = models[cur().m],
    c = m[4] || 5,
    x = Math.floor((e.offsetX - 29) * c / (canvas.clientWidth - 30)),
    y = Math.floor((e.offsetY - 19) * m[3] / (canvas.clientHeight - 19));
  if (x >= 0 && x < c && y >= 0 && y < m[3]) {
    chosen = y * c + x;
    paint(false);
  }
};
function pause() {
  frame++;
  paused = !paused;
  put('freeze', paused ? '▶ 繼續' : 'Ⅱ 暫停');
  paint(false);
}
window.onresize = () => paint(false);
function send() {
  return act('send', {
    id: cur().id
  });
}
function traffic() {
  return act('traffic', {
    enabled: !data.auto
  });
}
function toggle() {
  const s = cur();
  if (s.active && !confirm('卸載將取消此槽 ' + (s.active + s.queued) + ' 筆模擬請求，繼續嗎？')) return;
  return act(s.live ? 'unload' : 'load', {
    id: s.id
  });
}
let editId;
function edit(i) {
  editing = i;
  let s = i < 0 ? {
    name: 'Slot ' + (slots.length + 1),
    m: 1,
    ctx: '8K',
    limit: 1,
    mode: 'GPU'
  } : cur();
  editId = s.id;
  put('title', i < 0 ? '新增槽位' : '設定 ' + tag(s));
  el('label').value = s.name;
  el('model').value = s.m;
  el('context').value = s.ctx;
  el('limit').value = s.limit;
  el('mode').value = s.mode;
  el('remove').hidden = i < 0 || slots.length === 1;
  estimate();
  el('modal').showModal();
}
function draft() {
  return {
    id: editId,
    name: el('label').value.trim(),
    m: +el('model').value,
    ctx: el('context').value,
    limit: +el('limit').value,
    mode: el('mode').value
  };
}
async function estimate() {
  const n = ++requestId;
  try {
    const {
      cost,
      available
    } = await api.estimate(draft());
    if (n !== requestId) return;
    put('estimate', '模擬占用 ' + cost + ' GB · 可用 ' + available + ' GB　' + (cost > available ? '超出預算，儲存後保持卸載' : '儲存後需手動載入'));
    el('estimate').className = cost > available ? 'warn' : 'green';
  } catch (e) {
    if (n === requestId) put('estimate', e.message);
  }
}
el('form').oninput = estimate;
el('form').onsubmit = async e => {
  e.preventDefault();
  if (slots.find(s => s.id === editId)?.live && !confirm('儲存會卸載此模型並取消此槽請求，繼續嗎？')) return;
  if (await act('save', draft())) el('modal').close();
};
async function removeSlot() {
  if (confirm('刪除此槽位與所有模擬請求？') && (await act('remove', {
    id: editId
  }))) el('modal').close();
}
function tab(i) {
  el('log').hidden = !!i;
  el('diag').hidden = !i;
  document.querySelectorAll('nav button').forEach((b, j) => b.classList.toggle('active', i === j));
  if (i) check();
}
function report() {
  return data.diagnostics;
}
function check() {
  if (!data) return;
  let r = report();
  put('diagtime', '模擬檢查 · ' + clock());
  el('checks').innerHTML = r.checks.map(([k, b, v]) => '<div class="bar"><span>' + esc(k) + '</span><span class="' + (b ? 'warn' : 'green') + '">' + esc(v) + '</span></div>').join('');
}
function download(name, obj) {
  let a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(obj, null, 2)], {
    type: 'application/json'
  }));
  a.download = 'Lunamica-demo-' + name + '.json';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
let timer;
function run() {
  clearInterval(timer);
  let pending = false;
  timer = setInterval(async () => {
    if (!pending && !document.hidden && !paused) {
      pending = true;
      try {
        await paint();
      } finally {
        pending = false;
      }
    }
  }, +el("interval").value);
}
el('interval').onchange = run;
refresh().then(run);
setInterval(refresh, 1000);
