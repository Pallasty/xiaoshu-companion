// Installed only in the B45 candidate. No storage, task polling or web approval.
function setupProgressShare(getToken, clearStatusReply, deviceKind, askProgress) {
  const el = id => document.getElementById(id);
  const focus = el('fhFocus');
  const sides = [];
  let sequence = 0, timer, sharing = false, localDesktop = false;
  // The app initializes its device constants later in this same script.
  Promise.resolve().then(() => { localDesktop = deviceKind() === 'desktop'; reset(); });
  function make(tag, parent, id, text) {
    const item = document.createElement(tag);
    item.id = id;
    if (text) item.textContent = text;
    parent.appendChild(item);
    return item;
  }
  function panel(desktop) {
    const id = desktop ? 'shareDesk' : 'sharePhone';
    const box = make('section', desktop ? el('fhStatus').parentElement : el('fhOpen').closest('.advanced-section'), id);
    box.className = 'progress-share';
    box.setAttribute('aria-label', desktop ? '分享任务进度' : '接收任务进度');
    function button(action, label) {
      const b = make('button', box, id + action, label);
      b.type = 'button'; b.className = 'mini-btn';
      b.onclick = () => request(action);
      return b;
    }
    const start = desktop ? button('offer', '分享进度到手机') : button('join', '接收电脑进度');
    const selected = desktop ? null : button('start', '分享本机所选进度');
    const check = button('check', '查看分享状态');
    const ask = desktop ? null : button('ask', '问问进度');
    if (ask) ask.onclick = event => {
      if (!event.isTrusted || ask.hidden || !getToken() || document.hidden) return;
      if (!askProgress()) note.textContent = '请等连接恢复或录音结束，再点“问问进度”。';
    };
    const stop = button('stop', '结束分享');
    const note = make('div', box, id + 'Note');
    note.setAttribute('role', 'status');
    sides.push({start, selected, check, stop, note, ask});
  }
  panel(true); panel(false);
  function desktopReady() {
    el('shareDeskoffer').hidden = sharing || focus.disabled || focus.getAttribute('aria-pressed') !== 'true';
  }
  new MutationObserver(desktopReady).observe(focus, {attributes: true, attributeFilter: ['disabled', 'aria-pressed']});
  function render(text, active, busy = false, ready = false) {
    sharing = active;
    for (const {start, selected, check, stop, note, ask} of sides) {
      if (ask) ask.hidden = !ready || localDesktop;
      if (selected) {
        selected.hidden = active || !localDesktop;
        selected.disabled = busy;
      }
      start.disabled = check.disabled = stop.disabled = busy;
      stop.hidden = !active;
      start.hidden = active || (selected && !selected.hidden);
      note.textContent = text;
    }
    if (!active) desktopReady();
  }
  function reset() {
    ++sequence; clearTimeout(timer);
    render('只分享活动状态和更新时间，最长 5 分钟。不含历史，不能发指令。', false);
  }
  async function request(action) {
    const token = getToken();
    if (!token) { reset(); return; }
    const n = ++sequence;
    const payload = {action};
    if (action === 'offer') payload.sid = el('fhSession').value;
    const ending = action === 'stop';
    if (ending) clearStatusReply();
    clearTimeout(timer);
    render('正在核对分享状态…', ending, true);
    try {
      const res = await fetch('/api/parent/freehand/share', {
        method: 'POST', cache: 'no-store', headers: {'Content-Type':'application/json','X-Advanced-Token':token},
        body: JSON.stringify(payload)
      });
      if (!res.ok) throw Error();
      const data = await res.json();
      if (n !== sequence || token !== getToken()) return;
      const code = String(data.digits || '');
      const localEnd = new Date(Date.now() + data.seconds * 1000);
      const end = localEnd.toLocaleTimeString('zh-CN', {hour12:false});
      const replies = {
        offered: '请用自己的手机独立解锁，点“接收电脑进度”，再在电脑确认。',
        pending: `核对码 ${code.slice(0,3)} ${code.slice(3)} · 数字相同才在电脑本机允许。确认后点“查看分享状态”。`,
        active: `已分享，最晚至 ${end}。现在可以问“小舒，我关注的任务怎么样了？”`,
        stopped: '已结束分享。电脑上的关注不变。',
        absent: '没有可用的分享。请先在电脑关注任务并分享进度。'
      };
      if (!Object.hasOwnProperty.call(replies, data.state)) throw Error();
      const active = ['offered','pending','active'].includes(data.state);
      if (!active) clearStatusReply();
      render(replies[data.state], active, false, data.state === 'active' && data.seconds > 0);
      if (active) timer = setTimeout(() => {
        if (n !== sequence) return;
        clearStatusReply();
        render('请点“查看分享状态”核对是否仍可查看。', true);
      }, Math.max(1, data.seconds) * 1000);
    } catch (_) {
      if (n === sequence && token === getToken()) render(action === 'start' ?
        '请先在本机助手中选定任务。如已关注其他任务，请先取消原关注。' : ending ? '未确认结束，请核对分享状态。' :
        '暂时无法确认分享。请核对电脑上的关注和两端的解锁状态。', ending);
    }
  }
  focus.addEventListener('click', reset);
  reset();
  return reset;
}
