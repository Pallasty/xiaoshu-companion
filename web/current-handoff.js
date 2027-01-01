// A trusted deployment may pin ONE Freehand web origin on the document root.
// There is no discovery, URL parameter override, background request or clipboard use.
function setupCurrentHandoff(getToken, deviceKind) {
  const origin = document.documentElement.dataset.freehandOrigin;
  const codex = document.documentElement.dataset.desktopPair === 'codex';
  const direct = codex || document.documentElement.dataset.desktopPair === 'work';
  if (!origin && !direct) return () => {};
  if (!direct) {
    let url;
    try { url = new URL(origin); } catch (_) { return () => {}; }
    if (url.origin !== origin || origin === location.origin || (url.protocol !== 'https:' &&
      !(url.protocol === 'http:' && ['127.0.0.1','localhost','[::1]'].includes(url.hostname)))) return () => {};
  }
  const container = document.getElementById('sharePhone');
  const button = document.createElement('button');
  button.id = 'openCurrentWork'; button.type = 'button'; button.className = 'mini-btn';
  button.textContent = '从 Freehand 交接当前任务';
  const status = document.createElement('div'); status.setAttribute('role','status');
  let active, expiry, generation = 0;
  const reset = () => {
    ++generation; active = null; status.textContent = ''; clearTimeout(expiry);
  };
  if (direct || document.documentElement.dataset.desktopPair === '1') {
    const link = document.createElement('button');
    link.id = 'pairDesktop'; link.type = 'button'; link.className = 'mini-btn';
    link.textContent = '关联本机助手';
    Promise.resolve().then(() => { if (deviceKind() === 'desktop') container.append(link); });
    link.onclick = async event => {
      const token = getToken();
      if (!event.isTrusted || !token || link.disabled) return;
      reset();
      const n = generation;
      link.disabled = true;
      try {
        const res = await fetch('/api/parent/freehand/desktop-link', {method:'POST', cache:'no-store',
          headers:{'Content-Type':'application/json','X-Advanced-Token':token},body:'{"action":"request"}'});
        if (!res.ok) throw Error();
        const {digits} = await res.json();
        if (!/^[0-9]{6}$/.test(digits)) throw Error();
        if (n !== generation || token !== getToken()) return;
        status.textContent = `电脑关联码 ${digits.slice(0,3)} ${digits.slice(3)} · 只在本机窗口核对，确认后${direct ? '在助手中选定工作' : '打开工作页'}。`;
        expiry = setTimeout(reset, 30000);
      } catch (_) {
        if (n === generation && token === getToken()) status.textContent = '关联未确认，请检查本机助手。';
      } finally { link.disabled = false; }
    };
  }
  if (direct) {
    Promise.resolve().then(() => { if (deviceKind() === 'desktop') container.append(status); });
    return reset;
  }
  Promise.resolve().then(() => { if (deviceKind() === 'desktop') container.append(button, status); });
  button.onclick = event => {
    if (!event.isTrusted || !getToken()) return;
    reset();
    const source = window.open(origin + '/', '_blank');
    if (!source) { status.textContent = '未打开工作页。'; return; }
    active = {source, token:getToken(), until:Date.now()+120000};
    status.textContent = '请在打开的工作页选好任务，点“交给小舒关注”。';
  };
  window.addEventListener('message', async e => {
    const request = active;
    if (!request || e.origin !== origin || e.source !== request.source || e.ports.length !== 1 ||
        e.data?.kind !== 'xiaoshu.focus.1' || Object.keys(e.data).length !== 2 ||
        typeof e.data.sid !== 'string' || !/^\d{8}-\d{6}-[a-f0-9]{6,32}$/.test(e.data.sid)) return;
    active = null;
    const reply = e.ports[0];
    let sent = false;
    try {
      if (request.token !== getToken() || Date.now() >= request.until) return;
      const res = await fetch('/api/parent/freehand/current', {method:'POST', cache:'no-store',
        headers:{'Content-Type':'application/json','X-Advanced-Token':request.token},
        body:JSON.stringify({sid:e.data.sid})});
      sent = res.ok && (await res.json()).queued === true && request.token === getToken();
    } catch (_) { /* No automatic retry. */ }
    finally {
      reply.postMessage(sent ? 'sent' : 'unavailable'); reply.close();
      if (request.token === getToken() && !active) status.textContent = sent ?
        '请在本机助手确认任务，再点“分享本机所选进度”。' : '未交接，原关注未改变。';
    }
  });
  return reset;
}
