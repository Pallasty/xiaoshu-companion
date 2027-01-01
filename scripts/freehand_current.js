// Optional classic script after Freehand's app.js. Never installed by the candidate.
(() => {
  'use strict';
  const target = document.currentScript?.dataset.companionOrigin;
  if (!target || !window.opener || window.top !== window || location.pathname !== '/') return;
  const peer = new URL(target);
  if (peer.origin !== target || (peer.protocol !== 'https:' &&
      !(peer.protocol === 'http:' && ['127.0.0.1','localhost','[::1]'].includes(peer.hostname)))) return;
  const opener = window.opener;
  const send = document.createElement('button');
  send.type = 'button';
  send.id = 'xsHandOver';
  send.textContent = '交给小舒关注';
  const note = document.createElement('span');
  note.setAttribute('role','status');
  const panel = document.createElement('aside');
  panel.style.cssText = 'position:fixed;right:16px;top:12px;z-index:1000;background:Canvas;color:CanvasText;padding:6px;border-radius:12px';
  send.style.cssText = 'padding:8px 14px;min-height:44px;cursor:pointer';
  panel.append(send, note); document.body.append(panel);
  send.onclick = event => {
    if (!event.isTrusted || !document.hasFocus() || document.hidden || send.disabled) return;
    const sid = typeof view === 'object' && view?.session;
    if (typeof sid !== 'string' || !/^\d{8}-\d{6}-[a-f0-9]{6,32}$/.test(sid) ||
        location.hash !== '#' + sid || (typeof historyRequest !== 'undefined' && historyRequest) ||
        document.querySelector('.row[aria-busy=true]') ||
        document.querySelectorAll('.row.current[aria-current=page]').length !== 1 || opener.closed) {
      note.textContent = '请等当前任务打开后再试。'; return;
    }
    send.disabled = true;
    const channel = new MessageChannel();
    const finish = text => { note.textContent = text; channel.port1.close(); };
    const timer = setTimeout(() => finish('未确认送达，请回小舒核对。'), 6000);
    channel.port1.onmessage = ({data}) => {
      clearTimeout(timer);
      finish(data === 'sent' ? '请到本机助手核对，尚未分享。' : '未交接，请检查桌面连接。');
    };
    opener.postMessage({kind:'xiaoshu.focus.1', sid}, target, [channel.port2]);
  };
})();
