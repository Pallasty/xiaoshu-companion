// Parent-authored public notices, separate from conversation history and reply audio.
window.setupBroadcast = function ({getToken, send, busy}) {
  const byId = id => document.getElementById(id);
  const mode = byId('broadcastMode');
  const banner = byId('broadcastNotice');
  const content = byId('broadcastText');
  const key = 'xiaoshu_broadcast_mode';
  const seen = new Set();
  let active = null, hideTimer;
  try {
    const value = localStorage.getItem(key);
    if (['text','speech','muted'].includes(value)) mode.value = value;
  } catch (_) {}
  const muted = () => mode.value === 'muted';
  const receipt = (id, status) => send({type:'broadcast_receipt', broadcast_id:id, status});
  function finish(item, status) {
    if (item !== active) return;
    active = null;
    clearTimeout(item.timer);
    receipt(item.id, status);
    if (status === 'aborted') window.speechSynthesis.cancel();
  }
  function dismiss() {
    if (active) finish(active, 'aborted');
    clearTimeout(hideTimer);
    banner.hidden = true;
    content.textContent = '';
  }
  byId('broadcastDismiss').onclick = dismiss;
  mode.onchange = () => {
    try {localStorage.setItem(key, mode.value);} catch (_) {}
    dismiss();
    send({type:'broadcast_preferences', muted:muted()});
  };
  document.addEventListener('visibilitychange', () => { if (document.hidden) dismiss(); });

  function receive(msg) {
    const id = msg.broadcast_id;
    if (!id || seen.has(id)) return;
    seen.add(id);
    if (seen.size > 256) seen.delete(seen.values().next().value);
    if (muted() && !(msg.category === 'emergency_alert' && msg.override_dnd === true)) {
      receipt(id, 'muted');
      return;
    }
    if (document.hidden) {receipt(id, 'unknown'); return;}
    dismiss();
    content.textContent = msg.message;
    banner.hidden = false;
    hideTimer = setTimeout(dismiss, 40000);
    const synth = window.speechSynthesis;
    const voice = mode.value === 'speech' && !busy() && !synth?.speaking && !synth?.pending &&
      synth?.getVoices().find(v => v.localService && /^zh([-_]|$)/i.test(v.lang));
    if (!voice) {receipt(id, 'displayed'); return;}
    const item = {id, timer:setTimeout(() => finish(item, 'aborted'), 38000)};
    active = item;
    try {
      const speech = new SpeechSynthesisUtterance(msg.message);
      speech.lang = voice.lang;
      speech.voice = voice;
      speech.onend = () => finish(item, 'played');
      speech.onerror = () => finish(item, 'aborted');
      synth.speak(speech);
    } catch (_) { finish(item, 'aborted'); }
  }

  const submit = byId('broadcastSend');
  const input = byId('broadcastInput');
  const room = byId('broadcastRoom');
  const result = byId('broadcastResult');
  const endpoint = '/api/household/broadcast';
  const labels = {pending:'待确认', played:'已播完', displayed:'已显示', aborted:'已中止', muted:'免打扰', unknown:'结果未知'};
  let generation = 0, polling;
  function reset() {
    generation++;
    clearTimeout(polling);
    input.value = room.value = result.textContent = '';
    submit.disabled = false;
  }
  submit.onclick = async () => {
    const token = getToken();
    const message = input.value.trim(), target = room.value.trim();
    if (!token || submit.disabled) return;
    if (!message) {result.textContent = '请填写公开通知。'; return;}
    if (!confirm(`发送到${target ? '房间「'+target+'」' : '全屋在线终端'}？\n${message}`)) return;
    const seq = ++generation;
    const current = () => seq === generation && token === getToken();
    clearTimeout(polling);
    const headers = {'X-Advanced-Token':token,'Content-Type':'application/json'};
    submit.disabled = true;
    result.textContent = '正在发送…';
    try {
      const payload = {message, category:'family_notice'};
      if (target) payload.target_rooms = [target];
      const response = await fetch(endpoint,{method:'POST',headers,body:JSON.stringify(payload)});
      const data = await response.json();
      if (!current()) return;
      if (!response.ok || !data.ok) {result.textContent = '未发送，请检查高级授权和通知内容。';return;}
      input.value = '';
      const skipped = data.skipped_body_ids.length;
      const deadline = Date.now() + 50000;
      async function update() {
        if (!current()) return;
        try {
          const status = await fetch(`${endpoint}/${encodeURIComponent(data.broadcast_id)}`,{headers,cache:'no-store'});
          if (!status.ok) throw Error();
          const states = Object.values((await status.json()).receipts);
          if (!current()) return;
          const counts = Object.entries(labels).map(([key,label]) => {
            const n = states.filter(s => s === key).length;
            return n ? `${label} ${n}` : '';
          }).filter(Boolean);
          if (skipped) counts.push(`已跳过 ${skipped}`);
          result.textContent = counts.join(' · ') || '没有匹配的在线终端';
          if (states.includes('pending') && Date.now() < deadline) polling = setTimeout(update, 1500);
        } catch (_) {if (current()) result.textContent = '回执未知，请勿自动重发。';}
      }
      await update();
    } catch (_) {if (current()) result.textContent = '发送结果未知，请先核实。';}
    finally {if (current()) submit.disabled = false;}
  };
  return {receive, muted, dismiss, reset};
};
