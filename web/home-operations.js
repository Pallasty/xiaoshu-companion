// Native dialog, untrusted journal content rendered strictly as text nodes.
window.setupHomeOperations = function setupHomeOperations(getGrant, askStatus, desktop) {
  const el = id => document.getElementById(id);
  const dialog = el('fhDialog'), select = el('fhSession'), log = el('fhLog');
  const status = el('fhStatus'), note = el('fhNote'), input = el('fhInput');
  const focus = el('fhFocus');
  let focused = null;
  const path = '/api/parent/freehand/sessions';
  const activity = { running: '运行中', idle: '空闲', unknown: '状态未知' };
  let version = 0, cursor = 0, canSend = false, sending = false, rehearse = false;

  function node(tag, text) {
    const n = document.createElement(tag);
    if (text !== undefined) n.textContent = text;
    return n;
  }
  function inline(parent, text) {
    for (const part of text.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*)/g)) {
      if (part.startsWith('**') && part.endsWith('**')) parent.append(node('strong', part.slice(2, -2)));
      else if (part.length > 1 && part.startsWith('`') && part.endsWith('`')) parent.append(node('code', part.slice(1, -1)));
      else parent.append(part);
    }
  }
  function message(row) {
    const box = node('article');
    box.className = row.role === 'user' ? 'fh-user' : 'fh-say';
    if (row.role === 'user') {
      box.textContent = row.text;
      return box;
    }
    let code, table;
    for (const line of row.text.split('\n')) {
      if (line.startsWith('```')) {
        if (code) code = null;
        else { code = node('pre'); box.append(code); }
        table = null;
      } else if (code) code.append(`${line}\n`);
      else if (/^\|.+\|\s*$/.test(line)) {
        if (/^\|[\s:|-]+\|\s*$/.test(line)) continue;
        const isHeader = !table;
        if (!table) { table = node('table'); box.append(table); }
        const tr = table.insertRow();
        for (const part of line.trim().slice(1, -1).split('|')) {
          const cell = node(isHeader ? 'th' : 'td'); inline(cell, part.trim()); tr.append(cell);
        }
      } else {
        table = null;
        const h = line.match(/^(#{1,6})\s+/);
        const block = node(h ? (h[1].length === 1 ? 'h2' : 'h3') : 'div');
        inline(block, line.slice(h?.[0].length || 0).replace(/^[-*] /, '• ') || '\u00a0');
        box.append(block);
      }
    }
    return box;
  }
  async function api(url, data) {
    const token = getGrant();
    if (!token) throw Error('请重新解锁高级配置');
    const res = await fetch(url, {
      cache: 'no-store', method: data ? 'POST' : 'GET',
      headers: { 'X-Advanced-Token': token, 'Content-Type': 'application/json' },
      body: data ? JSON.stringify(data) : undefined,
    });
    if (res.status === 403) { clear(); throw Error('需要管理员及对应权限'); }
    if (!res.ok) throw Error('操作不可用，请检查服务或授权');
    return res.json();
  }
  function showFocus(ready) {
    const active = !!focused && focused === select.value;
    focus.disabled = !ready || sending || !select.value;
    focus.setAttribute('aria-pressed', String(active));
    focus.textContent = active ? '已关注 · 取消' : '跨端关注 · 30 分钟';
  }
  focus.onclick = async () => {
    const v = version, sid = select.value, token = getGrant();
    if (!sid || !token || focus.disabled) return;
    focus.disabled = true;
    el('fhSend').disabled = true;
    try {
      const data = await api('/api/parent/freehand/focus', focused === sid ? {clear:sid} : {sid});
      if (version !== v || token !== getGrant()) return;
      focused = data.sid;
      showFocus(true);
      el('fhSend').disabled = !canSend || sending;
      if (!older && rehearse) await track(sid, 'latest');
      note.textContent = focused ? '30 分钟内，在另一台个人设备独立解锁后问“刚才那个任务怎么样了？”' : '已取消跨端关注';
    } catch (_) {
      if (version === v) note.textContent = '关注状态未确认，请刷新核对。';
    }
  };
  const card = el('fhReceipt'), outcome = el('fhOutcome'), evidence = el('fhEvidence');
  const results = new Map(Object.entries({
    not_sent: '演练已登记，尚未投递', accepted: '模拟接收端已确认', queued: '模拟排队中',
    started: '模拟执行中，尚未完成', awaiting_verification: '模拟进程已退出，结果待核验',
    completed: '模拟执行完成，独立核验通过', failed: '模拟执行失败', verification_failed: '模拟结果核验不通过',
    cancelled: '模拟操作已取消', unknown: '结果未确认，请先核对，勿重复提交'
  }));
  const receiptSources = new Map([
    ['ledger', ['登记账本', 'not_sent']],
    ['queue', ['接收队列', 'accepted', 'queued', 'cancelled']],
    ['worker', ['模拟执行器', 'started', 'awaiting_verification', 'failed', 'cancelled']],
    ['verifier', ['独立核验端', 'completed', 'verification_failed']]
  ]);
  let tracked = null, checkNumber = 0;
  function forgetReceipt() {
    checkNumber++;
    tracked = null;
    card.hidden = true;
    delete card.dataset.state;
    outcome.textContent = evidence.textContent = '';
    el('fhCheck').disabled = false;
  }
  async function checkReceipt() {
    const item = tracked, check = ++checkNumber, grant = getGrant();
    if (!item || !rehearse || !grant || !dialog.open || select.value !== item.sid) return;
    const current = () => check === checkNumber && item === tracked && dialog.open &&
      rehearse && getGrant() === grant && select.value === item.sid;
    card.hidden = false;
    card.dataset.state = 'loading';
    outcome.textContent = '正在核对演练回执…';
    evidence.textContent = '';
    el('fhCheck').disabled = true;
    let state = 'unknown';
    try {
      const data = await api(`${path}/${encodeURIComponent(item.sid)}/receipts/${item.ref}`);
      if (!current()) return;
      if (item.ref === 'latest' && data.empty === true && data.simulated === true && data.delivery === 'not_sent') {
        forgetReceipt();
        return;
      }
      const origin = receiptSources.get(data.source);
      if (origin && origin.includes(data.state, 1) && data.verified === (data.state === 'completed')
          && data.simulated === true && data.delivery === 'not_sent' && results.has(data.state)
          && data.state !== 'unknown' && Number.isSafeInteger(data.sequence) && data.sequence >= 0
          && (data.sequence > item.seq || (data.sequence === item.seq && data.state === item.state))) {
        if (item.ref === 'latest') {
          if (!/^[0-9a-f]{64}$/.test(data.operation || '')) throw Error('无效回执');
          item.ref = data.operation;
        }
        item.source = origin[0];
        item.seq = data.sequence;
        item.state = state = data.state;
      }
    } catch (_) { /* No fallback to another operation or automatic resubmission. */ }
    if (!current()) return;
    card.dataset.state = state;
    outcome.textContent = results.get(state);
    const source = item.restored ? '会话最近登记' : '本次操作';
    evidence.textContent = state === 'unknown' ? `${source} · 仅查询，不会重发`
      : `${source} · ${item.source} · 第 ${item.seq} 号回执 · ${new Date().toLocaleTimeString()} 核对`;
    el('fhCheck').disabled = false;
  }
  function track(sid, ref) {
    forgetReceipt();
    tracked = {sid, ref, seq:-1, state:null, restored:ref === 'latest'};
    return checkReceipt();
  }
  el('fhCheck').onclick = checkReceipt;
  const heartbeat = el('fhHeartbeat');
  function resetHeartbeat() {
    heartbeat.hidden = heartbeat.disabled = true;
    heartbeat.onclick = null;
  }
  function offerHeartbeat(reference, grant, v) {
    status.textContent = '仅查询已绑定项目最近一分钟的 AB 心跳';
    note.textContent = '此入口不读取会话，不发送消息。';
    armRead(heartbeat, status, reference, () => v === version && grant === getGrant() && dialog.open);
  }
  function armRead(button, output, reference, current) {
    button.hidden = button.disabled = false;
    button.onclick = async () => {
      if (!current() || button.disabled) return;
      button.disabled = true;
      output.textContent = '正在核对心跳…';
      try {
        const data = await api('/api/parent/freehand/heartbeat', {reference});
        if (!current()) return;
        const age = data.checked_at - data.heartbeat;
        const fresh = Number.isSafeInteger(data.heartbeat) && Number.isSafeInteger(data.checked_at) && age >= 0 && age <= 60;
        output.textContent = fresh
          ? `核对时 ${age} 秒前有心跳 · ${new Date(data.heartbeat * 1000).toLocaleString()}（不代表任务完成）`
          : '未确认最近一分钟的心跳，节点状态未知';
      } catch (_) {
        if (current()) output.textContent = '心跳无法核实，请检查授权或来源，不自动重试';
      }
    };
  }
  const panel = el('hbDialog'), read = el('hbRead'), ref = el('hbRef'), state = el('hbStatus');
  let panelVersion = 0;
  function closePanel() {
    panelVersion++;
    read.onclick = null;
    read.hidden = read.disabled = true;
    ref.textContent = state.textContent = '';
    if (panel.open) panel.close();
  }
  el('hbClose').onclick = closePanel;
  panel.addEventListener('cancel', closePanel);
  el('hbOpen').onclick = async () => {
    const grant = getGrant();
    if (!grant || panel.open) return;
    const v = ++panelVersion;
    const current = () => v === panelVersion && grant === getGrant() && panel.open;
    state.textContent = '正在检查心跳通道…';
    panel.showModal();
    try {
      const info = await api('/api/parent/freehand/heartbeat/binding');
      if (!current()) return;
      if (!/^[a-f0-9]{64}$/.test(info.reference) || !info.member) throw Error('invalid binding');
      state.textContent = `请在本机核对成员 ${info.member}、节点、项目与关联码，批准后再查询最近一分钟的心跳。`;
      ref.textContent = info.reference;
      armRead(read, state, info.reference, current);
    } catch (_) {
      if (current()) state.textContent = '心跳通道未连接或未授权。可关闭此窗口，继续查看开发任务。';
    }
  };
  // B52 focus controls: no history or task lookup on page load.
  const checkFocus = node('button', '查看关注状态');
  checkFocus.id = 'checkWorkFocus'; checkFocus.type = 'button'; checkFocus.className = 'mini-btn';
  checkFocus.style.minHeight = '44px';
  const focusNote = node('div'); focusNote.setAttribute('role', 'status');
  if (askStatus) {
    el('fhOpen').parentElement.append(checkFocus, focusNote);
    // Navigate to the existing controls. Never change the target member, role or settings.
    const help = node('details');
    help.id = 'taskPermissionHelp';
    help.append(node('summary', '找不到任务查看权限？'),
      node('p', '先确认是同一家长、本机已解锁。只需核对两处，不用改目录或开启编程 Agent。'));
    for (const [category, label, target] of [
      ['models', '查看成员权限', 'policyAllowNodeTasksCheck'],
      ['roles', '查看角色工作流', 'roleWorkflowRole'],
    ]) {
      const link = node('button', label);
      link.className = 'mini-btn'; link.type = 'button';
      link.onclick = event => {
        if (!event.isTrusted || document.hidden || !getGrant()) return;
        el('advancedCategories').querySelector(`[data-select="${category}"]`).click();
        const control = el(target);
        const destination = control.getClientRects().length ? control : el('advTargetMemberSelect');
        destination?.scrollIntoView({block:'center'});
      };
      help.append(link);
    }
    help.append(node('p', '成员：选择自己，在 Agent 目录白名单下核对对话查询。角色：核对家长工作流的“电脑节点任务”。'));
    el('fhOpen').closest('.advanced-section').append(help);
    checkFocus.onclick = event => {
      if (!event.isTrusted || document.hidden || !getGrant()) return;
      focusNote.textContent = askStatus() ? '' : '请等连接恢复或录音结束，再查看关注状态。';
    };
  }
  const pairedOnly = Boolean(document.documentElement.dataset.desktopPair);
  function setupDirect() {
  // Desktop-only compatibility candidate for the original, authenticated focus API.
  // No task discovery, URLs, persistence, new login or history request.
  const direct = (() => {
    if (window.top !== window || /iPhone|iPad|Android|Mobile/i.test(navigator.userAgent) ||
        (navigator.maxTouchPoints > 1 && /Macintosh/.test(navigator.userAgent))) return () => {};
    const box = node('details');
    box.id = 'singleWork';
    const heading = node('summary', '只关注一项工作 · 不开历史');
    const help = node('p', '从已打开的 Freehand 工作页复制 # 后面的编号。只粘贴你获准查看的这一项，不要粘贴完整网址。');
    const field = node('input');
    field.type = 'text'; field.autocomplete = 'off'; field.spellcheck = false;
    field.setAttribute('aria-label', '选定工作的编号');
    field.autocapitalize = 'none';
    const action = node('button', '关注这一项');
    action.type = 'button'; action.className = 'mini-btn';
    const message = node('div'); message.setAttribute('role', 'status');
    box.append(heading, help, field, action, message);
    el('fhOpen').closest('.advanced-section').prepend(box);
    let selected = '', generation = 0;
    function reset() {
      generation++;
      selected = field.value = message.textContent = '';
      box.open = action.disabled = field.hidden = false;
      action.textContent = '关注这一项';
    }
    action.onclick = async event => {
      const token = getGrant(), n = generation;
      if (!event.isTrusted || !token || document.hidden || action.disabled) return;
      const ending = Boolean(selected);
      const id = selected || field.value.trim();
      if (!/^[0-9]{8}-[0-9]{6}-[a-f0-9]{6,32}$/.test(id)) {
        field.value = '';
        message.textContent = '请只粘贴工作编号。没有发出查询。';
        return;
      }
      const question = ending ? '取消这一项关注？' : '确认这是你获准查看的工作？将替换原关注，同一家长的个人设备可查询 30 分钟。';
      if (!confirm(`${question}\n${id}`) || token !== getGrant() || n !== generation || document.hidden) return;
      field.value = '';
      action.disabled = true;
      try {
        const result = await api('/api/parent/freehand/focus', ending ? {clear:id} : {sid:id});
        if (n !== generation || token !== getGrant()) return;
        if (result.sid !== (ending ? null : id) || (!ending && result.expires_in_s !== 1800)) throw Error();
        selected = ending ? '' : id;
        field.hidden = !ending;
        action.textContent = ending ? '关注这一项' : '取消这次关注';
        message.textContent = ending ? '已取消这次关注。' : '已关注。请在自己的手机上独立解锁，问“我关注的任务进度如何？”';
      } catch (_) {
        if (n === generation && token === getGrant()) message.textContent = '关注状态未确认，未自动重试。请核对权限与工作编号。';
      } finally {
        if (n === generation) action.disabled = false;
      }
    };
    return reset;
  })();
    return direct;
  }
  let clearDirect = () => {};
  // Satellite constants are initialized later in app.js.
  Promise.resolve().then(() => {
    if (!pairedOnly && (!desktop || desktop())) clearDirect = setupDirect();
  });
  // End B52 focus controls.
  function clear() {
    clearDirect();
    const help = el('taskPermissionHelp');
    if (help) help.open = false;
    focusNote.textContent = '';
    closePanel();
    resetHeartbeat();
    forgetReceipt();
    el('routerResult').textContent = '';
    canSend = rehearse = false;
    el('fhBinding').textContent = ''; el('fhBinding').hidden = true;
    version++;
    if (dialog.open) dialog.close();
    select.replaceChildren(); log.replaceChildren(); input.value = '';
    focused = null; showFocus(false);
    note.textContent = status.textContent = '';
    el('fhSend').disabled = true;
  }
  async function load(older = false) {
    const v = ++version;
    const sid = select.value;
    if (!sid) return;
    if (!older) { log.replaceChildren(); forgetReceipt(); }
    showFocus(false);
    status.textContent = '正在读取…';
    el('fhMore').hidden = true;
    el('fhSend').disabled = true;
    try {
      const data = await api(`${path}/${encodeURIComponent(sid)}?before=${older ? cursor : 0}`);
      if (v !== version) return;
      status.textContent = `${activity[data.activity]} · ${data.turns} 轮 · ${new Date(data.updated * 1000).toLocaleString()}`;
      showFocus(true);
      cursor = data.before;
      el('fhMore').hidden = !cursor;
      const height = log.scrollHeight;
      log.prepend(...data.messages.map(message));
      log.scrollTop = older ? log.scrollHeight - height : log.scrollHeight;
      el('fhSend').disabled = !canSend || sending;
      if (!older && rehearse) await track(sid, 'latest');
    } catch (e) {
      if (v === version) {
        forgetReceipt(); log.replaceChildren(); input.value = ''; status.textContent = e.message;
        canSend = false; input.disabled = true; el('fhSend').disabled = true;
        el('fhMore').hidden = true; select.replaceChildren();
      }
    }
  }
  async function refresh() {
    resetHeartbeat();
    forgetReceipt();
    const v = ++version, previous = select.value, grant = getGrant();
    const binding = el('fhBinding');
    binding.hidden = true; binding.textContent = '';
    showFocus(false);
    status.textContent = '正在读取…';
    el('fhSend').disabled = true;
    try {
      const data = await api(path);
      if (v !== version) return;
      focused = data.focus || null;
      rehearse = data.can_rehearse === true && data.can_send === false;
      canSend = rehearse || data.can_send === true;
      el('fhSend').textContent = rehearse ? '演练发送（不会投递）…' : '确认发送…';
      input.disabled = !canSend;
      note.textContent = rehearse ? '仅演练，不会向真实会话发送内容' : canSend ? '发送到选定会话可能触发工具操作，发送前请核对。' : '只读 · 尚未启用本机消息服务';
      select.replaceChildren(...data.sessions.map(s => new Option(`${s.project} · ${s.title} · ${s.id}`, s.id)));
      if (data.focus_unavailable) {
        select.selectedIndex = -1;
        input.value = '';
      } else if (data.sessions.some(s => s.id === previous)) select.value = previous;
      else {
        input.value = '';
        if (focused) select.value = focused;
      }
      if (select.value) await load();
      else { log.replaceChildren(); status.textContent = data.focus_unavailable ? '关注的会话不在列表中，请手动选择。' : '暂无已授权的会话'; }
    } catch (e) {
      if (v === version) {
        forgetReceipt(); log.replaceChildren(); input.value = ''; status.textContent = e.message;
        canSend = false; input.disabled = true; el('fhSend').disabled = true;
        el('fhMore').hidden = true; select.replaceChildren();
        try {
          const info = await api('/api/parent/freehand/binding');
          if (v === version && grant === getGrant() && info.independent && /^[a-f0-9]{64}$/.test(info.reference)) {
            binding.textContent = `本机独立授权待核实，请核对成员 ${info.member} 和关联码，批准后刷新：${info.reference}`;
            binding.hidden = false;
            if (info.heartbeat_only === true) {
              binding.textContent = `请在本机核对成员 ${info.member}、节点、项目和关联码，批准后点击查询：${info.reference}`;
              offerHeartbeat(info.reference, grant, v);
            }
          }
        } catch (_) { /* Keep the dialog cleared. */ }
      }
    }
  }
  el('fhOpen').onclick = () => { dialog.showModal(); refresh(); };
  el('fhClose').onclick = clear;
  dialog.addEventListener('cancel', clear);
  el('fhRefresh').onclick = refresh;
  select.onchange = () => { input.value = ''; load(); };
  el('fhMore').onclick = () => load(true);
  el('fhSend').onclick = async () => {
    const v = version, text = input.value.trim(), grant = getGrant();
    if (!text || sending || !select.value || !canSend) return;
    const dry = rehearse, sid = select.value;
    const url = `${path}/${encodeURIComponent(sid)}/${dry ? 'rehearsal' : 'message'}`;
    sending = true; focus.disabled = true; el('fhSend').disabled = true;
    try {
      const { ticket, operation } = await api(`${url}/prepare`, { text });
      if (dry && !/^[0-9a-f]{64}$/.test(operation || '')) throw Error('无效演练标识');
      if (v !== version || getGrant() !== grant || text !== input.value.trim()) return;
      const label = select.selectedOptions[0].textContent;
      const prompt = dry ? `仅演练向 ${label} 发送，不会实际投递。` : `发送至 ${label}？可能触发任务执行。`;
      if (!confirm(`${prompt}\n\n${text}`) || v !== version || getGrant() !== grant
          || select.value !== sid || text !== input.value.trim()) return;
      if (dry) {
        forgetReceipt();
        let result = 'unknown';
        try { ({ result } = await api(url, { text, ticket, confirm: true })); } catch (_) { /* reconcile only */ }
        if (v !== version || getGrant() !== grant || select.value !== sid) return;
        note.textContent = result === 'simulated' ? '演练已登记，未向会话发送消息' : '提交未确认，只核对本次回执';
        await track(sid, operation);
        return;
      }
      const { result } = await api(url, { text, ticket, confirm: true });
      if (v !== version) return;
      if (result === 'started' || result === 'queued') {
        if (input.value.trim() === text) input.value = '';
        note.textContent = result === 'started' ? '已启动，刷新查看进度' : '已入队，刷新查看进度';
      } else note.textContent = result === 'rejected' ? '服务拒绝消息' : '结果未知，请先核实，不要重复发送';
    } catch (_) { if (v === version) note.textContent = dry ? '演练暂不可用，未实际投递' : '未确认送达，请先核实，不要重复发送'; }
    finally { sending = false; if (v === version) { showFocus(true); el('fhSend').disabled = !canSend; } }
  };
  async function routerOperation(rehearsal) {
    const url = rehearsal ? '/api/parent/router/rehearsal' : '/api/parent/router/reboot';
    const grant = getGrant(), result = el('routerResult'), v = version;
    const button = el(rehearsal ? 'routerRehearsal' : 'routerReboot');
    const current = () => grant && grant === getGrant() && v === version;
    if (!grant || button.disabled || button.hidden) return;
    button.disabled = true;
    result.textContent = '';
    try {
      const { ticket, reference } = await api(`${url}/prepare`, {});
      if (!current() || button.hidden) return;
      if (rehearsal && !/^[a-f0-9]{12}$/.test(reference || '')) throw Error('缺少核对码');
      const prompt = rehearsal ? `只演练，不会重启路由器。核对码：${reference}\n请在独立本机窗口批准本次演练，再点击确定。未批准请取消。`
        : '重启 Internet 路由器将中断全家网络。确定立即重启吗？';
      if (!confirm(prompt) || !current() || button.hidden) return;
      const data = await api(url, { ticket, confirm: true });
      if (!current()) return;
      if (rehearsal) {
        result.textContent = data.result === 'simulated' ? '演练完成，未重启路由器'
          : data.result === 'rejected' ? '独立授权未通过，未执行演练' : '演练结果未知，请先核实';
      } else {
        result.textContent = data.result === 'submitted' ? '已提交，请稍后核实恢复情况' : '结果未知，请先核实，不要重复操作';
      }
    } catch (_) { if (current()) result.textContent = '无法确认，请核实授权、冷却时间和网络状态'; }
    finally { button.disabled = false; }
  }
  el('routerReboot').onclick = () => routerOperation(false);
  el('routerRehearsal').onclick = () => routerOperation(true);
  return clear;
};
