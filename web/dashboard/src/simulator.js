function createSimulator() {
  let slots,
    events,
    auto,
    seq,
    capacity,
    phase = 0;
  const clock = () => new Date().toLocaleTimeString('en-GB', {
    hour12: false
  });
  const models = [['Qwen4 35B A3B', '6/8-bit', 31, 40, 256], ['Qwen 9B', '4-bit', 6, 32, 0], ['Qwen4 35B A3B', '4-bit', 21, 40, 256], ['Llama 8B', 'Q8', 9, 32, 0]];
  const slot = (id, name, m, ctx, limit, mode, live, jobs = []) => ({
    id,
    name,
    m,
    ctx,
    limit,
    mode,
    live,
    jobs
  });
  const gb = s => models[s.m][2] + parseInt(s.ctx) / 32 * s.limit + (s.mode === 'GPU + ANE' ? 3 : 0);
  const cap = () => capacity,
    used = () => slots.reduce((a, s) => a + (s.live ? gb(s) : 0), 4);
  const tag = s => 'S' + String(s.id).padStart(2, '0'),
    active = s => Math.min(s.jobs.length, s.limit),
    waiting = s => s.jobs.length - active(s);
  function log(msg, s, level = 'INFO') {
    events.unshift({
      time: clock(),
      level,
      src: s ? tag(s) : 'HOST',
      msg
    });
    events.length = Math.min(events.length, 300);
  }
  function reset(size) {
    if (![16, 128].includes(size)) throw Error('無效主機');
    capacity = size;
    let mini = cap() === 16;
    slots = [slot(1, 'Hermes', 0, '192K', 2, 'GPU + ANE', !mini, mini ? [] : [18, 30, 16]), slot(2, 'Coding', 1, '32K', 2, 'GPU', true, [25]), slot(3, 'Assistant', 3, '8K', 1, 'GPU', false)];
    seq = 4;
    events = [];
    auto = true;
    log('節點就緒 · ' + cap() + ' GB 統一記憶體');
    for (let s of slots) if (s.live) log('載入 ' + models[s.m][0] + ' · ' + s.mode, s);
    log(mini ? '記憶體不足，35B 保持卸載' : '併發已達上限，1 筆請求等候中', slots[0], 'WARN');
  }
  function fill(s) {
    while (s.jobs.length < s.limit + 2) s.jobs.push(5 + Math.floor(Math.random() * 9));
  }
  function report() {
    let left = cap() - used(),
      queue = slots.reduce((v, s) => v + waiting(s), 0),
      bad = slots.filter(s => !s.live && gb(s) > left);
    return {
      simulation: true,
      at: new Date().toISOString(),
      node: cap() === 16 ? 'M1 Pro · 16 GB' : 'M4 Max · 128 GB',
      usedGB: used(),
      slots: slots.map(({
        name,
        jobs,
        ...s
      }) => ({
        ...s,
        queued: waiting({
          ...s,
          jobs
        }),
        active: active({
          ...s,
          jobs
        }),
        estimateGB: gb(s)
      })),
      checks: [['統一記憶體', left < 4, '剩餘 ' + left + ' GB · 含系統預留 4 GB'], ['載入預算', bad.length > 0, bad.map(s => tag(s) + ' 尚缺 ' + (gb(s) - left) + ' GB，請卸載其他模型或縮小配置').join('、') || '各待載槽位可個別載入'], ['請求佇列', queue > 0, queue ? queue + ' 筆等候中 · 可減少併發或調整槽位額度' : '無排隊請求'], ['運算分配', false, slots.filter(s => s.live && s.mode.includes('ANE')).length + ' 槽設定 ANE 協作'], ['監測來源', false, '本機模擬 · 未連接推理服務']]
    };
  }
  function advance() {
    for (const s of slots) if (s.live) {
      const count = s.jobs.length;
      s.jobs = s.jobs.map((t, i) => i < s.limit ? t - 1 : t).filter(t => t > 0);
      if (count > s.jobs.length) log('完成 ' + (count - s.jobs.length) + ' 筆推理 · ' + s.ctx, s);
      if (auto) fill(s);
    }
  }
  function snapshot() {
    let n = slots.reduce((v, a) => v + active(a), 0),
      speed = cap() === 16 ? .31 : 1,
      rand = Math.random;
    let val = [n ? Math.round((2030 + rand() * 460) * speed) : 0, n ? Math.round((74 + rand() * 15) * speed * n) : 0, used(), n ? Math.floor(74 + rand() * 15) : 0];
    // Synthetic one-second windows. No Core ML or device counters here.
    const load=slots.filter(s=>s.live && s.mode==='GPU + ANE').reduce((n,s)=>n+active(s),0)
    const endMs=Math.floor(Date.now()/1000)*1000
    const busyMs=load ? Math.min(1000,Math.round(210*load+260+105*Math.sin(endMs/2600))) : 0
    const ane={source:'simulated',scope:'host',endMs,windowMs:1000,busyMs,percent:busyMs/10}
    const diagnostics=report()
    diagnostics.ane=ane
    diagnostics.checks.unshift(['ANE 使用率',false,ane.percent+'% · 整機模擬 · '+busyMs+' / 1000 ms'])
    return structuredClone({
      simulation: true,
      version: 1,
      capacity,
      auto,
      models,
      events,
      diagnostics,
      metrics: {
        ane,
        prefill: val[0],
        decode: val[1],
        usedGB: val[2],
        hitPercent: val[3]
      },
      slots: slots.map(({
        jobs,
        ...s
      }) => ({
        ...s,
        active: Math.min(jobs.length, s.limit),
        queued: Math.max(0, jobs.length - s.limit),
        estimateGB: gb(s)
      }))
    });
  }
  function sample(s) {
    const [,,, rows, experts] = models[s.m];
    phase = (phase + 5) % rows;
    const layers = Array.from({
      length: rows
    }, (_, y) => {
      if (!s.jobs.length) return [];
      if (!experts) return (phase - y + rows) % rows < 6 ? [0, 1, 2, 3, 4] : [];
      const ids = new Set();
      while (ids.size < 8) ids.add(Math.floor(Math.random() * experts));
      return [...ids];
    });
    return {
      id: s.id,
      kind: experts ? 'moe' : 'dense',
      phase,
      layers,
      at: Date.now()
    };
  }
  function config({
    name,
    m,
    ctx,
    limit,
    mode
  }) {
    if (typeof name !== 'string' || !name.trim() || name.length > 24 || !Number.isInteger(m) || !models[m] || !['8K', '32K', '64K', '128K', '192K'].includes(ctx) || !Number.isInteger(limit) || limit < 1 || limit > 8 || !['GPU', 'GPU + ANE'].includes(mode)) throw Error('槽位設定無效');
    return {
      name: name.trim(),
      m,
      ctx,
      limit,
      mode
    };
  }
  reset(128);
  let last = Date.now();
  return async function request(method, p = {}) {
    const now = Date.now();
    for (let i = 0; i < Math.min(60, Math.floor((now - last) / 1000)); i++) advance();
    last = now - (now - last) % 1000;
    const s = slots.find(x => x.id === p.id);
    if (method === 'state') return snapshot();
    if (method === 'activity' && s) return sample(s);
    if (method === 'estimate') {
      const cost = gb(config(p)),
        available = capacity - used() + (s?.live ? gb(s) : 0);
      return {
        cost,
        available
      };
    }
    if (method !== 'command') throw Error('無效操作或槽位');
    let selected, problem;
    switch (p.action) {
      case 'reset':
        reset(p.capacity);
        selected = capacity === 16 ? 2 : 1;
        break;
      case 'traffic':
        if (typeof p.enabled !== 'boolean') throw Error('需指定併發狀態');
        auto = p.enabled;
        if (auto) slots.filter(x => x.live).forEach(fill);
        log(auto ? '啟動持續併發測試' : '已停止新增請求，現有工作依序完成');
        break;
      case 'save':
        {
          const c = config(p);
          if (p.id !== undefined && !s) throw Error('槽位不存在');
          if (!s && slots.length >= 32) throw Error('槽位上限 32');
          const a = {
            id: s ? s.id : seq++,
            ...c,
            live: false,
            jobs: []
          };
          if (s) slots[slots.indexOf(s)] = a;else slots.push(a);
          selected = a.id;
          log('已儲存設定 · 等候手動載入', a);
          break;
        }
      default:
        if (!s) throw Error('槽位不存在');
        if (p.action === 'remove' && slots.length > 1) {
          slots.splice(slots.indexOf(s), 1);
          selected = slots[0].id;
          log('已刪除槽位', s, 'WARN');
        } else if (p.action === 'send' && s.live) {
          if (s.jobs.length >= 128) throw Error('佇列已滿');
          s.jobs.push(9);
          log('測試請求 · ' + (waiting(s) ? '進入佇列' : '開始推理'), s);
        } else if (['load', 'unload'].includes(p.action)) {
          const next = p.action === 'load';
          if (next === s.live) break;
          if (next && used() + gb(s) > capacity) {
            problem = 'MEMORY_BUDGET';
            log('無法載入，記憶體不足，尚缺 ' + (used() + gb(s) - capacity) + ' GB', s, 'ERROR');
            break;
          }
          s.live = next;
          s.jobs = [];
          if (auto && s.live) fill(s);
          log(s.live ? '模型已載入' : '模型已卸載，記憶體已釋放', s);
          selected = s.id;
        } else throw Error('此操作不適用');
    }
    return {
      ...snapshot(),
      selected,
      problem
    };
  };
}
if (typeof module !== 'undefined') module.exports = {
  createSimulator
};
