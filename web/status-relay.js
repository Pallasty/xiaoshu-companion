// Pairing is deliberately ephemeral: no tokens, codes or transcripts in storage.
window.setupStatusRelay = function ({send, token, unlock, busy}) {
  const byId = id => document.getElementById(id);
  const out = byId('relayStatus'), input = byId('relayCode');
  let timer, active = false;
  const labels = {
    paired: '已配对 · 等待一次状态答复', cancelled: '接力已取消',
    unavailable: '无法接力。请确认同一成员分别解锁，接收端为空闲个人设备，且未开启免打扰。',
    transferred: '已交接给目标端，请在目标端确认播放。',
  };
  function reset() {
    active = false;
    clearTimeout(timer);
    out.textContent = input.value = '';
  }
  function cancel() {
    if (active) send({type:'status_relay', action:'cancel'});
    reset();
  }
  function request(action, code) {
    if (!token()) return;
    if (action === 'receive') {
      if (busy()) { out.textContent = '请等待本机空闲。'; return; }
      unlock();
    }
    active = true;
    input.value = '';
    send({type:'status_relay', action, code, advanced_token:token()});
  }
  byId('relayReceive').onclick = () => request('receive');
  byId('relayPair').onclick = () => {
    const code = input.value.trim().toLowerCase();
    if (!/^[a-f0-9]{10}$/.test(code)) { out.textContent='请输入接收端的 10 位接力码。'; return; }
    request('pair',code);
  };
  byId('relayCancel').onclick = cancel;
  document.addEventListener('visibilitychange', () => { if (document.hidden) cancel(); });
  return {cancel, reset, receive(msg) {
    reset();
    if (msg.status === 'ready' || msg.status === 'paired') {
      active = true;
      if (!token() || document.hidden) { cancel(); return; }
      timer = setTimeout(cancel, 90000);
    }
    out.textContent = msg.status === 'ready' ? `接力码 ${msg.code} · 90 秒内有效` : labels[msg.status] || '';
  }};
};
