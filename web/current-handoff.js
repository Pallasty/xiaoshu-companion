// A trusted deployment may pin ONE Freehand web origin on the document root.
// There is no discovery, URL parameter override, background request or clipboard use.
function setupCurrentHandoff(getToken, deviceKind) {
  const origin = document.documentElement.dataset.freehandOrigin;
  if (!origin) return () => {};
  let url;
  try { url = new URL(origin); } catch (_) { return () => {}; }
  if (url.origin !== origin || origin === location.origin || (url.protocol !== 'https:' &&
      !(url.protocol === 'http:' && ['127.0.0.1','localhost','[::1]'].includes(url.hostname)))) return () => {};
  const container = document.getElementById('sharePhone');
  const button = document.createElement('button');
  button.id = 'openCurrentWork'; button.type = 'button'; button.className = 'mini-btn';
  button.textContent = '从 Freehand 交接当前任务';
  const status = document.createElement('div'); status.setAttribute('role','status');
  let active;
  const reset = () => { active = null; status.textContent = ''; };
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
