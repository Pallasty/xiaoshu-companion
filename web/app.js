/* Xiaoshu Companion Stage 1 — LAN Mobile WebSocket + WebAudio VAD + Gapless Interruptible TTS */

(() => {
  const connDot = document.getElementById("connDot");
  const connText = document.getElementById("connText");
  const routeBadge = document.getElementById("routeBadge");
  const stateLabel = document.getElementById("stateLabel");
  const vuFill = document.getElementById("vuFill");
  const userBubble = document.getElementById("userBubble");
  const botBubble = document.getElementById("botBubble");
  const audioResumeBanner = document.getElementById("audioResumeBanner");
  const visualCard = document.getElementById("visualCard");
  const cardTitle = document.getElementById("cardTitle");
  const cardPoints = document.getElementById("cardPoints");
  const talkBtn = document.getElementById("talkBtn");
  const talkIcon = document.getElementById("talkIcon");
  const talkText = document.getElementById("talkText");
  const stopBtn = document.getElementById("stopBtn");
  const avatarZone = document.getElementById("avatarZone");
  const parentToggle = document.getElementById("parentToggle");
  const parentDrawer = document.getElementById("parentDrawer");
  const voiceSelect = document.getElementById("voiceSelect");
  const cloudModeSelect = document.getElementById("cloudModeSelect");
  const autoStopVad = document.getElementById("autoStopVad");
  const visionConsentCheck = document.getElementById("visionConsentCheck");
  const onkyoL1Check = document.getElementById("onkyoL1Check");
  const cloudLookupCheck = document.getElementById("cloudLookupCheck");
  const voiceprintCheck = document.getElementById("voiceprintCheck");
  const textForm = document.getElementById("textForm");
  const textInput = document.getElementById("textInput");
  const metaLine = document.getElementById("metaLine");
  const meterLine = document.getElementById("meterLine");
  const onkyoLine = document.getElementById("onkyoLine");
  const memberSelect = document.getElementById("memberSelect");
  const memberPill = memberSelect ? memberSelect.closest(".member-pill") : null;
  const historyStatsLine = document.getElementById("historyStatsLine");
  const viewHistoryBtn = document.getElementById("viewHistoryBtn");
  const clearMemberHistoryBtn = document.getElementById("clearMemberHistoryBtn");
  const clearAllHistoryBtn = document.getElementById("clearAllHistoryBtn");
  const historyList = document.getElementById("historyList");
  const memberAddForm = document.getElementById("memberAddForm");
  const newMemberName = document.getElementById("newMemberName");
  const newMemberRole = document.getElementById("newMemberRole");
  const voiceprintStatusLine = document.getElementById("voiceprintStatusLine");
  const enrollVoiceprintBtn = document.getElementById("enrollVoiceprintBtn");
  const clearMemberVpBtn = document.getElementById("clearMemberVpBtn");
  const clearAllVpBtn = document.getElementById("clearAllVpBtn");
  const memoryStatsLine = document.getElementById("memoryStatsLine");
  const viewMemoriesBtn = document.getElementById("viewMemoriesBtn");
  const memoriesList = document.getElementById("memoriesList");
  const memoryAddForm = document.getElementById("memoryAddForm");
  const newMemoryContent = document.getElementById("newMemoryContent");
  const newMemoryScope = document.getElementById("newMemoryScope");
  const proposalsBox = document.getElementById("proposalsBox");
  const proposalsList = document.getElementById("proposalsList");

  let ws = null;
  let reconnectTimer = null;
  let activeTurnId = 0;
  let playbackVolume = 0.9;
  let currentTtsSpeed = 1.02;
  let activeMemberId = localStorage.getItem("xiaoshu_member_id") || "child";
  let membersCache = [];

  // Gapless Web Audio API playback engine (interruptible)
  let playbackCtx = null;
  let playbackGain = null;
  let playbackGen = 0;
  let nextPlayTime = 0;
  let playing = false;
  let autoplayBlocked = false;
  let decodingInProgress = false;
  let pendingDecodeQueue = [];
  let decodedWaitQueue = [];
  const activeSources = new Set();
  const subtitleTimers = new Set();

  // Audio-driven avatar state & sentence-synced subtitle tracking
  let deferredState = null;
  let currentReply = {
    turnId: 0,
    fullText: "",
    emotion: "happy",
    chunksShown: [],
    receivedAudio: false,
    fallbackTimer: null,
  };

  // WebAudio 16kHz PCM capture + simple RMS VAD
  let audioCtx = null;
  let mediaStream = null;
  let sourceNode = null;
  let procNode = null;
  let recording = false;
  let pcmChunks = [];
  let inputSampleRate = 48000;
  let speechDetected = false;
  let silenceMs = 0;
  let recordMs = 0;

  const SILENCE_THRESHOLD = 0.016;
  const SILENCE_LIMIT_MS = 1150;
  const MAX_RECORD_MS = 18000;

  const STATE_TEXT = {
    idle: "点下面按钮和我说话吧！",
    listening: "小树正在认真听你说…",
    thinking: "小树正在动脑筋想一想…",
    speaking: "小树正在回答（点我可打断）",
    stopped: "已停下来啦，想聊时再点说话！",
  };

  function setVisualState(state, emotion = "happy") {
    document.body.dataset.state = state;
    document.body.dataset.emotion = emotion || "happy";
    stateLabel.textContent = STATE_TEXT[state] || STATE_TEXT.idle;
  }

  function renderCard(card) {
    if (!card || (!card.title && (!card.points || card.points.length === 0))) {
      visualCard.classList.add("hidden");
      return;
    }
    cardTitle.textContent = card.title || "小树小笔记";
    cardPoints.innerHTML = "";
    (card.points || []).forEach((pt) => {
      const li = document.createElement("li");
      li.textContent = pt;
      cardPoints.appendChild(li);
    });
    visualCard.classList.remove("hidden");
  }

  function base64ToArrayBuffer(b64) {
    const binary = atob(b64);
    const len = binary.length;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) {
      bytes[i] = binary.charCodeAt(i);
    }
    return bytes.buffer;
  }

  function ensurePlaybackAudio() {
    if (!playbackCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      playbackCtx = new Ctx();
      playbackGain = playbackCtx.createGain();
      playbackGain.gain.value = playbackVolume;
      playbackGain.connect(playbackCtx.destination);
    }
    return playbackCtx;
  }

  function showAudioResumeBanner() {
    autoplayBlocked = true;
    if (audioResumeBanner) {
      audioResumeBanner.classList.remove("hidden");
    }
  }

  function hideAudioResumeBanner() {
    autoplayBlocked = false;
    if (audioResumeBanner) {
      audioResumeBanner.classList.add("hidden");
    }
  }

  function isPlaybackActive() {
    return (
      playing ||
      activeSources.size > 0 ||
      pendingDecodeQueue.length > 0 ||
      decodedWaitQueue.length > 0 ||
      decodingInProgress
    );
  }

  function clearSubtitleTimers() {
    subtitleTimers.forEach((id) => clearTimeout(id));
    subtitleTimers.clear();
  }

  function clearReplyFallbackTimer() {
    if (currentReply.fallbackTimer) {
      clearTimeout(currentReply.fallbackTimer);
      currentReply.fallbackTimer = null;
    }
  }

  function onChunkPlaybackStart(item) {
    clearReplyFallbackTimer();
    currentReply.receivedAudio = true;
    const emotion = item.emotion || currentReply.emotion || "happy";
    if (!recording) {
      setVisualState("speaking", emotion);
    }
    if (item.text) {
      if (item.seq === 0) {
        currentReply.chunksShown = [item.text];
      } else {
        currentReply.chunksShown.push(item.text);
      }
      botBubble.textContent = currentReply.chunksShown.join("");
    }
  }

  function checkPlaybackFinished() {
    if (
      activeSources.size === 0 &&
      pendingDecodeQueue.length === 0 &&
      decodedWaitQueue.length === 0 &&
      !decodingInProgress
    ) {
      playing = false;
      nextPlayTime = 0;
      if (currentReply.fullText && currentReply.chunksShown.length === 0) {
        botBubble.textContent = currentReply.fullText;
      }
      if (!recording) {
        if (deferredState) {
          const next = deferredState;
          deferredState = null;
          setVisualState(next.state, next.emotion);
        } else if (document.body.dataset.state === "speaking") {
          setVisualState("idle", currentReply.emotion || "happy");
        }
      }
    }
  }

  function scheduleDecodedItem(item) {
    if (item.gen !== playbackGen || item.turnId < activeTurnId) {
      checkPlaybackFinished();
      return;
    }
    const ctx = ensurePlaybackAudio();
    if (ctx.state === "suspended") {
      decodedWaitQueue.push(item);
      showAudioResumeBanner();
      return;
    }

    const src = ctx.createBufferSource();
    src.buffer = item.audioBuffer;
    src.connect(playbackGain);

    const now = ctx.currentTime;
    const startTime = Math.max(now + 0.015, nextPlayTime);
    nextPlayTime = startTime + item.audioBuffer.duration;
    playing = true;
    activeSources.add(src);

    const delayMs = Math.max(0, Math.round((startTime - now) * 1000));
    if (delayMs <= 12) {
      onChunkPlaybackStart(item);
    } else {
      const tid = setTimeout(() => {
        subtitleTimers.delete(tid);
        if (item.gen === playbackGen && item.turnId >= activeTurnId) {
          onChunkPlaybackStart(item);
        }
      }, delayMs);
      subtitleTimers.add(tid);
    }

    src.onended = () => {
      activeSources.delete(src);
      try { src.disconnect(); } catch (_) {}
      checkPlaybackFinished();
    };

    try {
      src.start(startTime);
    } catch (_) {
      activeSources.delete(src);
      decodedWaitQueue.push(item);
      showAudioResumeBanner();
    }
  }

  function flushDecodedWaitQueue() {
    if (!playbackCtx || playbackCtx.state !== "running") return;
    hideAudioResumeBanner();
    const queued = decodedWaitQueue.splice(0, decodedWaitQueue.length);
    queued.forEach((item) => scheduleDecodedItem(item));
  }

  async function unlockPlaybackAudio() {
    try {
      const ctx = ensurePlaybackAudio();
      if (ctx.state === "suspended") {
        await ctx.resume();
      }
      if (ctx.state === "running") {
        flushDecodedWaitQueue();
      }
    } catch (_) {
      if (decodedWaitQueue.length > 0) {
        showAudioResumeBanner();
      }
    }
  }

  async function drainDecodeQueue() {
    if (decodingInProgress) return;
    decodingInProgress = true;
    try {
      while (pendingDecodeQueue.length > 0) {
        const item = pendingDecodeQueue.shift();
        if (!item || item.gen !== playbackGen || item.turnId < activeTurnId) {
          continue;
        }
        const ctx = ensurePlaybackAudio();
        if (ctx.state === "suspended") {
          try {
            await ctx.resume();
          } catch (_) {}
        }
        try {
          const audioBuffer = await ctx.decodeAudioData(item.arrayBuffer.slice(0));
          if (item.gen !== playbackGen || item.turnId < activeTurnId) {
            continue;
          }
          scheduleDecodedItem({
            turnId: item.turnId,
            seq: item.seq,
            total: item.total,
            text: item.text,
            emotion: item.emotion,
            gen: item.gen,
            audioBuffer,
          });
        } catch (_) {
          // Skip corrupt chunk without stalling the queue.
        }
      }
    } finally {
      decodingInProgress = false;
      checkPlaybackFinished();
    }
  }

  function enqueueAudioChunk(msg) {
    const turnId = msg.turn_id || 0;
    if (turnId < activeTurnId || !msg.wav_b64) return;
    let arrayBuffer;
    try {
      arrayBuffer = base64ToArrayBuffer(msg.wav_b64);
    } catch (_) {
      return;
    }
    pendingDecodeQueue.push({
      turnId,
      seq: msg.seq || 0,
      total: msg.total || 1,
      text: msg.text || "",
      emotion: msg.emotion || currentReply.emotion || "happy",
      gen: playbackGen,
      arrayBuffer,
    });
    drainDecodeQueue();
  }

  function stopPlayback() {
    playbackGen += 1;
    pendingDecodeQueue = [];
    decodedWaitQueue = [];
    clearSubtitleTimers();
    hideAudioResumeBanner();
    activeSources.forEach((src) => {
      try {
        src.onended = null;
        src.stop(0);
        src.disconnect();
      } catch (_) {}
    });
    activeSources.clear();
    nextPlayTime = 0;
    playing = false;
    deferredState = null;
  }

  function renderMeter(m) {
    if (!m || !meterLine) return;
    const volPct = Math.round(playbackVolume * 100);
    meterLine.textContent =
      `计量表：云端 ${m.cloud_calls_used}/${m.cloud_turn_budget} · 即时指令 ${m.instant_commands}` +
      ` · 均值 ASR ${m.asr_avg_ms}ms / 快脑 ${m.fast_llm_avg_ms}ms / TTS ${m.tts_avg_ms}ms` +
      ` · 音量 ${volPct}% / 语速 ${currentTtsSpeed}x`;
  }

  function applyControls(c) {
    if (!c) return;
    if (cloudModeSelect && c.cloud_mode) cloudModeSelect.value = c.cloud_mode;
    if (visionConsentCheck) visionConsentCheck.checked = Boolean(c.vision_cloud_consent);
    if (onkyoL1Check) onkyoL1Check.checked = Boolean(c.onkyo_l1_enabled);
    if (cloudLookupCheck && typeof c.cloud_lookup_enabled === "boolean") {
      cloudLookupCheck.checked = c.cloud_lookup_enabled;
    }
    if (voiceprintCheck && typeof c.voiceprint_enabled === "boolean") {
      voiceprintCheck.checked = c.voiceprint_enabled;
    }
  }

  function applyMembers(members, activeMember) {
    if (Array.isArray(members)) {
      membersCache = members;
    }
    if (activeMember && activeMember.member_id) {
      activeMemberId = activeMember.member_id;
      try { localStorage.setItem("xiaoshu_member_id", activeMemberId); } catch (_) {}
    }
    if (!memberSelect) return;
    memberSelect.innerHTML = "";
    membersCache.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.member_id;
      opt.textContent = `${m.avatar_emoji || "🌱"} ${m.display_name}`;
      if (m.member_id === activeMemberId) opt.selected = true;
      memberSelect.appendChild(opt);
    });
  }

  function connectWs() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${location.host}/ws/companion`;
    ws = new WebSocket(url);

    ws.onopen = () => {
      connDot.className = "dot ok";
      connText.textContent = "已连接小树";
      ws.send(JSON.stringify({
        type: "hello",
        device_name: navigator.userAgent.slice(0, 38),
        member_id: activeMemberId,
      }));
    };

    ws.onclose = () => {
      connDot.className = "dot err";
      connText.textContent = "连接断开，重连中…";
      stopRecording(false);
      stopPlayback();
      clearReplyFallbackTimer();
      setVisualState("idle", "gentle");
      clearTimeout(reconnectTimer);
      reconnectTimer = setTimeout(connectWs, 2000);
    };

    ws.onerror = () => {
      connDot.className = "dot err";
    };

    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      switch (msg.type) {
        case "ready": {
          connText.textContent = msg.fast_llm_ok ? "小树在线（MI50 就绪）" : "小树在线（云端模式）";
          voiceSelect.innerHTML = "";
          (msg.voices || []).forEach((v) => {
            const opt = document.createElement("option");
            opt.value = v;
            opt.textContent = v;
            if (v === msg.voice) opt.selected = true;
            voiceSelect.appendChild(opt);
          });
          if (msg.tts_speed) currentTtsSpeed = msg.tts_speed;
          applyControls(msg.controls);
          applyMembers(msg.members, msg.active_member);
          renderMeter(msg.meter);
          if (!isPlaybackActive() && !recording) {
            setVisualState("idle", "happy");
          }
          break;
        }
        case "member_updated": {
          applyMembers(msg.members, msg.active_member);
          if (memberPill) memberPill.classList.remove("needs-confirm");
          const name = msg.active_member ? msg.active_member.display_name : activeMemberId;
          const turns = msg.context_turns || 0;
          if (msg.via === "voiceprint") {
            metaLine.textContent = `声纹已自动识别为 ${name}（相似度 ${msg.score}，载入 ${turns} 轮上下文）`;
          } else {
            metaLine.textContent = `已切换成员：${name}（已载入近期 ${turns} 轮上下文）`;
            userBubble.classList.add("hidden");
            botBubble.textContent = `你好呀 ${name}！现在由小树陪你聊，你想聊什么都可以哦。`;
            renderCard(null);
          }
          if (!parentDrawer.classList.contains("hidden")) {
            refreshHouseholdStatus();
            refreshVoiceprintStatus();
          }
          break;
        }
        case "speaker_uncertain": {
          if (memberPill) memberPill.classList.add("needs-confirm");
          metaLine.textContent = `声纹置信度不足（${msg.reason}，score=${msg.score}），请点右上角手动确认当前说话人`;
          break;
        }
        case "controls_updated": {
          applyControls(msg.controls);
          metaLine.textContent =
            msg.controls && msg.controls.cloud_mode === "offline"
              ? "已切换为纯本地离线模式（MI50）"
              : "已切换为本地快答 + 云端深度模式";
          break;
        }
        case "client_control": {
          if (msg.action === "volume") {
            playbackVolume = Math.max(0.2, Math.min(1.0, playbackVolume + (msg.delta || 0)));
            if (playbackGain && playbackCtx) {
              playbackGain.gain.setTargetAtTime(playbackVolume, playbackCtx.currentTime, 0.02);
            }
          } else if (msg.action === "speed" && msg.value) {
            currentTtsSpeed = msg.value;
          }
          break;
        }
        case "meter": {
          renderMeter(msg.meter);
          break;
        }
        case "state": {
          if (msg.turn_id && msg.turn_id >= activeTurnId) {
            activeTurnId = msg.turn_id;
          }
          const emo = msg.emotion || currentReply.emotion || "happy";
          if (msg.state === "speaking") {
            currentReply.emotion = emo;
            // Let actual Web Audio playback drive the speaking visual state.
            if (playing && !recording) {
              setVisualState("speaking", emo);
            }
            break;
          }
          if (!recording) {
            if (isPlaybackActive() && (msg.state === "thinking" || msg.state === "idle")) {
              deferredState = { state: msg.state, emotion: emo };
            } else {
              deferredState = null;
              setVisualState(msg.state, emo);
            }
          }
          break;
        }
        case "transcript": {
          if (msg.text) {
            userBubble.textContent = `我：${msg.text}`;
            userBubble.classList.remove("hidden");
            metaLine.textContent = `ASR ${msg.elapsed_ms}ms (${msg.duration_s}s)`;
          } else {
            metaLine.textContent = "没有听清声音，可以靠近一点再说哦";
          }
          break;
        }
        case "assistant_text": {
          activeTurnId = Math.max(activeTurnId, msg.turn_id || 0);
          clearReplyFallbackTimer();
          currentReply = {
            turnId: msg.turn_id || activeTurnId,
            fullText: msg.text || "",
            emotion: msg.emotion || "happy",
            chunksShown: [],
            receivedAudio: false,
            fallbackTimer: null,
          };
          // Fallback to full text if no audio chunk arrives (e.g. text-only or TTS unavailable).
          const expectedTurn = currentReply.turnId;
          currentReply.fallbackTimer = setTimeout(() => {
            if (currentReply.turnId === expectedTurn && !currentReply.receivedAudio && currentReply.fullText) {
              botBubble.textContent = currentReply.fullText;
            }
          }, 900);

          renderCard(msg.card);
          routeBadge.classList.remove("hidden", "cloud");
          if (msg.route === "cloud") {
            routeBadge.classList.add("cloud");
            routeBadge.textContent = msg.phase === "bridge" ? "云端思考中…" : "云端深度回答";
          } else if (msg.phase === "instant") {
            routeBadge.textContent = "即时指令 0ms";
          } else if (msg.phase === "offline_cap") {
            routeBadge.textContent = "离线本地答";
          } else {
            routeBadge.textContent = msg.phase === "safety" ? "安全护栏" : "本地快答";
          }
          metaLine.textContent = `路由=${msg.route}/${msg.phase} · 模型=${msg.elapsed_ms}ms`;
          break;
        }
        case "audio_chunk": {
          enqueueAudioChunk(msg);
          break;
        }
        case "stopped": {
          stopPlayback();
          stopRecording(false);
          clearReplyFallbackTimer();
          setVisualState("stopped", "gentle");
          routeBadge.classList.add("hidden");
          break;
        }
        case "turn_done": {
          if (isPlaybackActive()) {
            deferredState = { state: "idle", emotion: currentReply.emotion || "happy" };
          } else if (!recording && document.body.dataset.state !== "stopped") {
            setVisualState("idle", currentReply.emotion || "happy");
          }
          break;
        }
        case "proposal_created": {
          metaLine.textContent = `收到新云端提议：${(msg.proposal && msg.proposal.title) || "请家长在设置面板确认"}`;
          refreshProposals();
          break;
        }
        case "error": {
          clearReplyFallbackTimer();
          botBubble.textContent = msg.message || "网络有一点卡顿，我们再试一次吧。";
          setVisualState("idle", "gentle");
          break;
        }
      }
    };
  }

  function sendJson(obj) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(obj));
    }
  }

  function downsampleTo16k(float32Array, fromRate) {
    if (fromRate === 16000) return float32Array;
    const ratio = fromRate / 16000;
    const newLen = Math.round(float32Array.length / ratio);
    const out = new Float32Array(newLen);
    for (let i = 0; i < newLen; i++) {
      const start = Math.floor(i * ratio);
      const end = Math.min(Math.floor((i + 1) * ratio), float32Array.length);
      let sum = 0;
      let count = 0;
      for (let j = start; j < end; j++) {
        sum += float32Array[j];
        count++;
      }
      out[i] = count > 0 ? sum / count : 0;
    }
    return out;
  }

  function encodeWav16k(samples) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    const writeStr = (offset, s) => {
      for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
    };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + samples.length * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, 16000, true);
    view.setUint32(28, 32000, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, samples.length * 2, true);
    let offset = 44;
    for (let i = 0; i < samples.length; i++) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      offset += 2;
    }
    return new Uint8Array(buffer);
  }

  function uint8ToBase64(bytes) {
    let binary = "";
    const step = 0x8000;
    for (let i = 0; i < bytes.length; i += step) {
      binary += String.fromCharCode(...bytes.subarray(i, i + step));
    }
    return btoa(binary);
  }

  async function startRecording() {
    if (recording) return;
    unlockPlaybackAudio();
    stopPlayback();
    sendJson({ type: "interrupt" });

    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });
    } catch (err) {
      botBubble.textContent = "请允许使用麦克风，或者点右上角齿轮用文字测试哦。";
      return;
    }

    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    inputSampleRate = audioCtx.sampleRate;
    sourceNode = audioCtx.createMediaStreamSource(mediaStream);
    procNode = audioCtx.createScriptProcessor(4096, 1, 1);

    pcmChunks = [];
    speechDetected = false;
    silenceMs = 0;
    recordMs = 0;
    recording = true;

    talkBtn.classList.add("recording");
    talkIcon.textContent = "🟢";
    talkText.textContent = "说完点我发送";
    setVisualState("listening", "curious");

    procNode.onaudioprocess = (ev) => {
      if (!recording) return;
      const input = ev.inputBuffer.getChannelData(0);
      pcmChunks.push(new Float32Array(input));

      let sumSq = 0;
      for (let i = 0; i < input.length; i++) sumSq += input[i] * input[i];
      const rms = Math.sqrt(sumSq / input.length);
      vuFill.style.width = `${Math.min(100, Math.round(rms * 420))}%`;

      const frameMs = (input.length / inputSampleRate) * 1000;
      recordMs += frameMs;
      if (rms >= SILENCE_THRESHOLD) {
        speechDetected = true;
        silenceMs = 0;
      } else if (speechDetected) {
        silenceMs += frameMs;
      }

      if ((autoStopVad.checked && speechDetected && silenceMs >= SILENCE_LIMIT_MS) || recordMs >= MAX_RECORD_MS) {
        stopRecording(true);
      }
    };

    sourceNode.connect(procNode);
    procNode.connect(audioCtx.destination);
  }

  function stopRecording(sendAudio) {
    if (!recording) return;
    recording = false;
    vuFill.style.width = "0%";
    talkBtn.classList.remove("recording");
    talkIcon.textContent = "🎤";
    talkText.textContent = "点击说话";

    try { procNode && procNode.disconnect(); } catch (_) {}
    try { sourceNode && sourceNode.disconnect(); } catch (_) {}
    try { mediaStream && mediaStream.getTracks().forEach((t) => t.stop()); } catch (_) {}
    try { audioCtx && audioCtx.close(); } catch (_) {}
    procNode = null;
    sourceNode = null;
    mediaStream = null;
    audioCtx = null;

    if (!sendAudio || pcmChunks.length === 0) return;

    let totalLen = 0;
    pcmChunks.forEach((c) => { totalLen += c.length; });
    const merged = new Float32Array(totalLen);
    let offset = 0;
    pcmChunks.forEach((c) => {
      merged.set(c, offset);
      offset += c.length;
    });
    const pcm16k = downsampleTo16k(merged, inputSampleRate);
    const wavBytes = encodeWav16k(pcm16k);
    setVisualState("thinking", "curious");
    sendJson({
      type: "audio_turn",
      mime_type: "audio/wav",
      audio_b64: uint8ToBase64(wavBytes),
    });
  }

  if (audioResumeBanner) {
    audioResumeBanner.addEventListener("click", () => {
      unlockPlaybackAudio();
    });
  }

  document.addEventListener("pointerdown", () => {
    if (autoplayBlocked) {
      unlockPlaybackAudio();
    }
  }, { passive: true });

  talkBtn.addEventListener("click", () => {
    unlockPlaybackAudio();
    if (recording) {
      stopRecording(true);
    } else {
      startRecording();
    }
  });

  stopBtn.addEventListener("click", () => {
    stopRecording(false);
    stopPlayback();
    clearReplyFallbackTimer();
    sendJson({ type: "stop" });
    setVisualState("stopped", "gentle");
  });

  avatarZone.addEventListener("click", () => {
    if (autoplayBlocked) {
      unlockPlaybackAudio();
      return;
    }
    if (isPlaybackActive() || document.body.dataset.state === "thinking") {
      stopPlayback();
      sendJson({ type: "interrupt" });
      startRecording();
    }
  });

  async function refreshOnkyoStatus() {
    if (!onkyoLine) return;
    try {
      const resp = await fetch("/api/home/onkyo");
      if (!resp.ok) return;
      const d = await resp.json();
      const zoneSummary = (d.zones || [])
        .map((z) => {
          const state = !z.wired ? "待接线" : z.power === "on" ? `开机${z.volume != null ? ` Vol:${z.volume}` : ""}` : "待机";
          return `${z.room_name}(${state})`;
        })
        .join(" · ");
      const modeTag = d.control_enabled ? "L1已授权" : "L0只读";
      onkyoLine.textContent = `功放 ${d.model} [${d.reachable ? "局域网在线" : "离线"}·${modeTag}]：${zoneSummary}`;
    } catch (_) {}
  }

  async function refreshHouseholdStatus() {
    if (!historyStatsLine) return;
    try {
      const resp = await fetch("/api/household/members");
      if (!resp.ok) return;
      const d = await resp.json();
      applyMembers(d.members || [], null);
      const hs = d.history_stats || {};
      const counts = hs.per_member_counts || {};
      const curCount = counts[activeMemberId] || 0;
      historyStatsLine.textContent =
        `本地 ${hs.retention_days || 30} 天会话历史：共 ${hs.total_turns || 0} 条（当前成员 ${curCount} 条）`;
    } catch (_) {}
  }

  async function loadMemberHistory() {
    if (!historyList) return;
    try {
      const resp = await fetch(`/api/household/history?member_id=${encodeURIComponent(activeMemberId)}&limit=15`);
      if (!resp.ok) return;
      const d = await resp.json();
      historyList.innerHTML = "";
      const turns = d.turns || [];
      if (turns.length === 0) {
        const empty = document.createElement("div");
        empty.textContent = "该成员最近 30 天暂无本地记录。";
        historyList.appendChild(empty);
      } else {
        turns.forEach((t) => {
          const item = document.createElement("div");
          item.className = "history-item";
          const dt = new Date((t.created_at || 0) * 1000).toLocaleString();
          item.textContent = `[${dt}] ${t.member_name}：${t.user_text} → 小树：${t.assistant_text}`;
          historyList.appendChild(item);
        });
      }
      historyList.classList.remove("hidden");
    } catch (_) {}
  }

  async function loadFamilyMemories() {
    if (!memoriesList) return;
    try {
      const resp = await fetch(`/api/household/memories?member_id=${encodeURIComponent(activeMemberId)}&limit=20`);
      if (!resp.ok) return;
      const d = await resp.json();
      const mems = d.memories || [];
      if (memoryStatsLine) {
        memoryStatsLine.textContent = `AB 长期记忆（当前成员可见 ${mems.length} 条）`;
      }
      memoriesList.innerHTML = "";
      if (mems.length === 0) {
        const empty = document.createElement("div");
        empty.textContent = "当前成员长期记忆区暂无记录。";
        memoriesList.appendChild(empty);
      } else {
        mems.forEach((m) => {
          const item = document.createElement("div");
          item.className = "history-item";
          item.textContent = `[${m.scope}] ${m.content}`;
          memoriesList.appendChild(item);
        });
      }
      memoriesList.classList.remove("hidden");
    } catch (_) {}
  }

  async function refreshProposals() {
    if (!proposalsBox || !proposalsList) return;
    try {
      const resp = await fetch("/api/household/proposals?status=pending");
      if (!resp.ok) return;
      const d = await resp.json();
      const props = d.proposals || [];
      proposalsList.innerHTML = "";
      if (props.length === 0) {
        proposalsBox.classList.add("hidden");
        return;
      }
      props.forEach((p) => {
        const row = document.createElement("div");
        row.className = "history-item proposal-row";
        const info = document.createElement("span");
        info.textContent = `[${p.kind}] ${p.title}${p.reason ? `（${p.reason}）` : ""}`;
        const actions = document.createElement("span");
        actions.className = "proposal-actions";
        const okBtn = document.createElement("button");
        okBtn.className = "mini-btn";
        okBtn.type = "button";
        okBtn.textContent = "批准";
        okBtn.onclick = async () => {
          const r = await fetch(`/api/household/proposals/${p.id}/approve`, { method: "POST" });
          if (r.ok) {
            refreshHouseholdStatus();
            refreshProposals();
            metaLine.textContent = `已批准云端提议：${p.title}`;
          }
        };
        const noBtn = document.createElement("button");
        noBtn.className = "mini-btn warn";
        noBtn.type = "button";
        noBtn.textContent = "忽略";
        noBtn.onclick = async () => {
          await fetch(`/api/household/proposals/${p.id}/reject`, { method: "POST" });
          refreshProposals();
        };
        actions.appendChild(okBtn);
        actions.appendChild(noBtn);
        row.appendChild(info);
        row.appendChild(actions);
        proposalsList.appendChild(row);
      });
      proposalsBox.classList.remove("hidden");
    } catch (_) {}
  }

  async function refreshVoiceprintStatus() {
    if (!voiceprintStatusLine) return;
    try {
      const resp = await fetch("/api/household/voiceprints");
      if (!resp.ok) return;
      const d = await resp.json();
      const cnt = (d.counts && d.counts[activeMemberId]) || 0;
      const stateTag = !d.model_ready ? "模型未就绪" : d.voiceprint_enabled ? "已开启" : "未开启";
      voiceprintStatusLine.textContent = `本地声纹[${stateTag}]：当前成员已录 ${cnt} 条样本（建议 2-3 条）`;
    } catch (_) {}
  }

  async function recordAndEnrollVoiceprint() {
    if (!enrollVoiceprintBtn) return;
    if (voiceprintCheck && !voiceprintCheck.checked) {
      metaLine.textContent = "请先勾选“启用本地声纹识别”授权开关，再录制样本";
      return;
    }
    enrollVoiceprintBtn.disabled = true;
    enrollVoiceprintBtn.textContent = "请说话 3 秒…";
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      });
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const src = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(4096, 1, 1);
      const chunks = [];
      proc.onaudioprocess = (ev) => {
        chunks.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
      };
      src.connect(proc);
      proc.connect(ctx.destination);
      await new Promise((r) => setTimeout(r, 3000));
      try { proc.disconnect(); } catch (_) {}
      try { src.disconnect(); } catch (_) {}
      try { stream.getTracks().forEach((t) => t.stop()); } catch (_) {}
      const sr = ctx.sampleRate;
      try { await ctx.close(); } catch (_) {}

      let totalLen = 0;
      chunks.forEach((c) => { totalLen += c.length; });
      const merged = new Float32Array(totalLen);
      let off = 0;
      chunks.forEach((c) => { merged.set(c, off); off += c.length; });
      const wavBytes = encodeWav16k(downsampleTo16k(merged, sr));

      const resp = await fetch("/api/household/voiceprints/enroll", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          member_id: activeMemberId,
          mime_type: "audio/wav",
          audio_b64: uint8ToBase64(wavBytes),
          consent: true,
        }),
      });
      const d = await resp.json();
      if (resp.ok && d.ok) {
        metaLine.textContent = `已为当前成员录入本地声纹样本（${d.duration_s}s，耗时 ${d.elapsed_ms}ms）`;
      } else {
        metaLine.textContent = `声纹录入失败：${d.error || "请重试"}`;
      }
      refreshVoiceprintStatus();
    } catch (err) {
      metaLine.textContent = "无法访问麦克风，请允许麦克风权限后再录声纹";
    } finally {
      enrollVoiceprintBtn.disabled = false;
      enrollVoiceprintBtn.textContent = "录制声纹样本(3秒)";
    }
  }

  parentToggle.addEventListener("click", () => {
    parentDrawer.classList.toggle("hidden");
    if (!parentDrawer.classList.contains("hidden")) {
      refreshOnkyoStatus();
      refreshHouseholdStatus();
      refreshProposals();
      refreshVoiceprintStatus();
    }
  });

  if (memberSelect) {
    memberSelect.addEventListener("change", () => {
      const nextId = memberSelect.value;
      if (!nextId) return;
      activeMemberId = nextId;
      try { localStorage.setItem("xiaoshu_member_id", nextId); } catch (_) {}
      stopPlayback();
      sendJson({ type: "set_member", member_id: nextId });
    });
  }

  if (viewHistoryBtn) {
    viewHistoryBtn.addEventListener("click", loadMemberHistory);
  }

  if (clearMemberHistoryBtn) {
    clearMemberHistoryBtn.addEventListener("click", async () => {
      if (!confirm("确定清空当前成员的本地 30 天会话历史吗？")) return;
      await fetch(`/api/household/history?member_id=${encodeURIComponent(activeMemberId)}`, { method: "DELETE" });
      historyList && historyList.classList.add("hidden");
      refreshHouseholdStatus();
      metaLine.textContent = "已清空当前成员的本地会话历史";
    });
  }

  if (clearAllHistoryBtn) {
    clearAllHistoryBtn.addEventListener("click", async () => {
      if (!confirm("确定清空全部家庭成员的本地 30 天会话历史吗？")) return;
      await fetch("/api/household/history", { method: "DELETE" });
      historyList && historyList.classList.add("hidden");
      refreshHouseholdStatus();
      metaLine.textContent = "已清空全部本地会话历史";
    });
  }

  if (memberAddForm) {
    memberAddForm.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const name = (newMemberName.value || "").trim();
      if (!name) return;
      const role = newMemberRole.value || "child";
      const resp = await fetch("/api/household/members", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ display_name: name, role }),
      });
      if (resp.ok) {
        const d = await resp.json();
        newMemberName.value = "";
        applyMembers(d.members || [], d.member || null);
        if (d.member && d.member.member_id) {
          sendJson({ type: "set_member", member_id: d.member.member_id });
        }
        refreshHouseholdStatus();
      }
    });
  }

  voiceSelect.addEventListener("change", () => {
    sendJson({ type: "set_voice", voice: voiceSelect.value });
  });

  cloudModeSelect.addEventListener("change", () => {
    sendJson({ type: "set_controls", cloud_mode: cloudModeSelect.value });
  });

  visionConsentCheck.addEventListener("change", () => {
    sendJson({ type: "set_controls", vision_cloud_consent: visionConsentCheck.checked });
  });

  if (onkyoL1Check) {
    onkyoL1Check.addEventListener("change", () => {
      sendJson({ type: "set_controls", onkyo_l1_enabled: onkyoL1Check.checked });
      setTimeout(refreshOnkyoStatus, 150);
    });
  }

  if (cloudLookupCheck) {
    cloudLookupCheck.addEventListener("change", () => {
      sendJson({ type: "set_controls", cloud_lookup_enabled: cloudLookupCheck.checked });
    });
  }

  if (voiceprintCheck) {
    voiceprintCheck.addEventListener("change", () => {
      sendJson({ type: "set_controls", voiceprint_enabled: voiceprintCheck.checked });
      setTimeout(refreshVoiceprintStatus, 150);
    });
  }

  if (enrollVoiceprintBtn) {
    enrollVoiceprintBtn.addEventListener("click", recordAndEnrollVoiceprint);
  }

  if (clearMemberVpBtn) {
    clearMemberVpBtn.addEventListener("click", async () => {
      if (!confirm("确定删除当前成员的本地声纹样本吗？")) return;
      await fetch(`/api/household/voiceprints?member_id=${encodeURIComponent(activeMemberId)}`, { method: "DELETE" });
      refreshVoiceprintStatus();
      metaLine.textContent = "已清空当前成员的本地声纹样本";
    });
  }

  if (clearAllVpBtn) {
    clearAllVpBtn.addEventListener("click", async () => {
      if (!confirm("确定清空全部成员的本地声纹样本吗？")) return;
      await fetch("/api/household/voiceprints", { method: "DELETE" });
      refreshVoiceprintStatus();
      metaLine.textContent = "已清空全部本地声纹样本";
    });
  }

  if (viewMemoriesBtn) {
    viewMemoriesBtn.addEventListener("click", loadFamilyMemories);
  }

  if (memoryAddForm) {
    memoryAddForm.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const content = (newMemoryContent.value || "").trim();
      if (!content) return;
      const scopeChoice = newMemoryScope.value || "member";
      const scope = scopeChoice === "member" ? `family:member:${activeMemberId}` : scopeChoice;
      const resp = await fetch("/api/household/memories", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scope, content }),
      });
      if (resp.ok) {
        newMemoryContent.value = "";
        loadFamilyMemories();
        metaLine.textContent = `已写入长期记忆区（${scope}）`;
      }
    });
  }

  textForm.addEventListener("submit", (ev) => {
    ev.preventDefault();
    unlockPlaybackAudio();
    const val = textInput.value.trim();
    if (!val) return;
    textInput.value = "";
    stopPlayback();
    userBubble.textContent = `我：${val}`;
    userBubble.classList.remove("hidden");
    setVisualState("thinking", "curious");
    sendJson({ type: "text_turn", text: val });
  });

  connectWs();
})();
