/* Xiaoshu Wave 3A — mountable experience studio.
   Independent of web/app.js. W3-INT wires:
     mountExperienceUI(root, { getAdvancedToken, getMemberId, role, scene, gameContext, homework })
*/
(function (global) {
  "use strict";

  const OUTPUT_MODES = ["speak_and_card", "silent_card_only", "stay_silent"];
  const CREATIVE_WHITELIST = ["import_copy", "crop", "deshadow_brighten", "export_growth_card"];
  const TIMELINE_PUBLIC_FIELDS = ["category", "topic", "status", "t_valid_from", "t_valid_until"];
  const BIOMETRIC_KEYS = [
    "content", "embedding", "embeddings", "face", "face_vector", "voiceprint",
    "voice_vector", "portrait", "biometric", "biometrics", "template", "templates",
  ];
  const GAME_SCENES = ["game", "game_companion", "gaming", "prism", "prism_optics", "lampgarden", "xi_deng_pu"];
  const HOMEWORK_SCENES = ["homework", "homework_vision", "look_at_homework", "homework_look", "作业", "看图作业"];
  const LEARNING_STUCK_SCENES = ["learning_stuck", "child_stuck", "stuck", "卡壳", "学习卡壳"];
  const QUIET_SCENES = ["quiet", "sleep", "night", "do_not_disturb", "dnd", "安静"];

  function norm(value) {
    return String(value || "").trim().toLowerCase();
  }

  function chooseOutputMode(scene, opts) {
    const options = opts || {};
    const override = options.userOverride != null ? options.userOverride : options.user_override;
    const overrideKey = override == null ? "" : norm(override);
    if (overrideKey && OUTPUT_MODES.indexOf(overrideKey) !== -1) {
      return overrideKey;
    }
    const sceneKey = norm(scene);
    if (options.gameContext || options.game_context || GAME_SCENES.indexOf(sceneKey) !== -1) {
      return "silent_card_only";
    }
    if (options.homework || HOMEWORK_SCENES.indexOf(sceneKey) !== -1) {
      return "silent_card_only";
    }
    if (QUIET_SCENES.indexOf(sceneKey) !== -1) {
      return "stay_silent";
    }
    if (LEARNING_STUCK_SCENES.indexOf(sceneKey) !== -1) {
      return "speak_and_card";
    }
    return "speak_and_card";
  }

  function shouldAutoSpeak(mode) {
    return norm(mode) === "speak_and_card";
  }

  function isCreativeActionAllowed(action) {
    return CREATIVE_WHITELIST.indexOf(norm(action)) !== -1;
  }

  function normalizeStoryPlan(payload) {
    const raw = payload && typeof payload === "object" ? payload : {};
    const segments = Array.isArray(raw.segments) ? raw.segments.filter((seg) => seg && typeof seg === "object") : [];
    const degraded = Boolean(raw.degraded);
    const note = String(raw.note || raw.degrade_reason || "").trim();
    return {
      ok: raw.ok !== false && segments.length > 0,
      title: String(raw.title || "家庭绘本"),
      degraded: degraded,
      note: note || (degraded ? "已回退小舒内置声线，仍可继续阅读。" : ""),
      degrade_reason: String(raw.degrade_reason || ""),
      segments: segments,
    };
  }

  function sanitizeTimelineItem(item) {
    const raw = item && typeof item === "object" ? item : {};
    const cleaned = {};
    TIMELINE_PUBLIC_FIELDS.forEach((key) => {
      if (Object.prototype.hasOwnProperty.call(raw, key)) cleaned[key] = raw[key];
    });
    BIOMETRIC_KEYS.forEach((key) => {
      delete cleaned[key];
    });
    return cleaned;
  }

  function formatTimelineTime(value) {
    if (value == null || value === "") return "—";
    const num = Number(value);
    if (!Number.isFinite(num) || num <= 0) return String(value);
    const ms = num < 1e12 ? num * 1000 : num;
    try {
      return new Date(ms).toLocaleString("zh-CN", { hour12: false });
    } catch (_) {
      return String(value);
    }
  }

  function ensureCss() {
    if (typeof document === "undefined") return;
    if (document.querySelector('link[data-experience-ui="1"]')) return;
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = "/static/experience-ui.css";
    link.dataset.experienceUi = "1";
    document.head.appendChild(link);
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  }

  function mountExperienceUI(root, options) {
    if (!root || typeof root.appendChild !== "function") {
      throw new Error("mountExperienceUI 需要一个 DOM 根节点");
    }
    const opts = options || {};
    const getAdvancedToken = typeof opts.getAdvancedToken === "function" ? opts.getAdvancedToken : () => "";
    const getMemberId = typeof opts.getMemberId === "function" ? opts.getMemberId : () => "";

    ensureCss();
    root.innerHTML = "";

    let destroyed = false;
    const state = {
      role: opts.role || "parent",
      scene: opts.scene || "public_chat",
      gameContext: Boolean(opts.gameContext || opts.game_context),
      homework: Boolean(opts.homework),
      userOverride: opts.userOverride || opts.user_override || null,
      tab: "story",
      storyPlan: null,
      speakingIndex: -1,
      sequenceToken: 0,
      sequenceTimer: 0,
    };

    const shell = el("section", "experience-ui");
    shell.setAttribute("data-experience-ui", "1");

    const header = el("div", "experience-ui-header");
    const titleWrap = el("div");
    titleWrap.appendChild(el("h2", "experience-ui-title", "家庭体验台"));
    const sub = el("p", "experience-ui-sub", "绘本台、创意工坊与成长时间轴。家长解锁后可用。");
    titleWrap.appendChild(sub);
    header.appendChild(titleWrap);
    shell.appendChild(header);

    const lockBox = el("div", "experience-ui-lock");
    lockBox.hidden = true;
    shell.appendChild(lockBox);

    const silentCard = el("article", "experience-ui-silent-card");
    silentCard.hidden = true;
    silentCard.appendChild(el("h3", "", "静默卡片"));
    const silentBody = el("p", "", "");
    silentCard.appendChild(silentBody);
    shell.appendChild(silentCard);

    const tabs = el("div", "experience-ui-tabs");
    const tabButtons = {};
    [
      ["story", "绘本台"],
      ["creative", "创意工坊"],
      ["timeline", "成长时间轴"],
    ].forEach(([id, label]) => {
      const btn = el("button", "experience-ui-tab", label);
      btn.type = "button";
      btn.dataset.tab = id;
      btn.addEventListener("click", () => {
        state.tab = id;
        renderTabs();
        if (id === "timeline") loadTimeline();
      });
      tabButtons[id] = btn;
      tabs.appendChild(btn);
    });
    shell.appendChild(tabs);

    const storyPanel = buildStoryPanel();
    const creativePanel = buildCreativePanel();
    const timelinePanel = buildTimelinePanel();
    shell.appendChild(storyPanel.panel);
    shell.appendChild(creativePanel.panel);
    shell.appendChild(timelinePanel.panel);
    root.appendChild(shell);

    function currentMode() {
      return chooseOutputMode(state.scene, {
        role: state.role,
        gameContext: state.gameContext,
        homework: state.homework,
        userOverride: state.userOverride,
      });
    }

    function tokenOrEmpty() {
      if (destroyed) return "";
      try {
        return String(getAdvancedToken() || "").trim();
      } catch (_) {
        return "";
      }
    }

    function memberOrEmpty() {
      try {
        return String(getMemberId() || "").trim();
      } catch (_) {
        return "";
      }
    }

    function unlocked() {
      return Boolean(tokenOrEmpty());
    }

    function authHeaders(extra) {
      const headers = new Headers(extra || {});
      const tok = tokenOrEmpty();
      if (tok) headers.set("X-Advanced-Token", tok);
      return headers;
    }

    function showLock(message) {
      lockBox.hidden = false;
      lockBox.textContent = message || "需要家长解锁高级配置后，才能打开绘本台、创意工坊和成长时间轴。";
      storyPanel.setEnabled(false);
      creativePanel.setEnabled(false);
      timelinePanel.clearPrivate();
      timelinePanel.setMessage("未解锁，不会读取或展示任何成员的成长时间轴。", "lock");
    }

    function hideLock() {
      lockBox.hidden = true;
      lockBox.textContent = "";
      storyPanel.setEnabled(true);
      creativePanel.setEnabled(true);
    }

    function applyDuFlexChrome() {
      const mode = currentMode();
      shell.dataset.outputMode = mode;
      if (mode === "silent_card_only") {
        silentCard.hidden = false;
        silentBody.textContent = state.homework || HOMEWORK_SCENES.indexOf(norm(state.scene)) !== -1
          ? "作业看图场景：只显示卡片，不自动播报。儿童护栏与个人锁仍然生效。"
          : "游戏伴随场景：只显示卡片，不自动播报。儿童护栏与个人锁仍然生效。";
      } else if (mode === "stay_silent") {
        silentCard.hidden = false;
        silentBody.textContent = "当前场景保持安静，不播报、不展开私人内容。";
      } else if (LEARNING_STUCK_SCENES.indexOf(norm(state.scene)) !== -1) {
        silentCard.hidden = false;
        silentBody.textContent = "学习卡壳：先出卡片，再给一句短提示。不会直接给出最终答案。";
      } else {
        silentCard.hidden = true;
        silentBody.textContent = "";
      }
    }

    function renderTabs() {
      Object.keys(tabButtons).forEach((id) => {
        tabButtons[id].classList.toggle("is-active", id === state.tab);
      });
      storyPanel.panel.hidden = state.tab !== "story";
      creativePanel.panel.hidden = state.tab !== "creative";
      timelinePanel.panel.hidden = state.tab !== "timeline";
    }

    async function apiFetch(url, fetchOpts) {
      const token = tokenOrEmpty();
      const member = memberOrEmpty();
      const resp = await fetch(url, Object.assign({ redirect: "error" }, fetchOpts || {}, {
        headers: authHeaders((fetchOpts && fetchOpts.headers) || {}),
      }));
      let data = null;
      try {
        data = await resp.json();
      } catch (_) {
        data = {
          ok: false,
          error: resp.status === 403 ? "advanced_unlock_required" : "接口返回无法解析，未展示私人内容",
        };
      }
      // A late result must not update a new unlock or speak after a lock.
      if (!token || token !== tokenOrEmpty() || member !== memberOrEmpty()) {
        throw new Error("Experience session changed");
      }
      return { resp, data };
    }

    function handleAuthFailure(status, data) {
      if (status === 403 || (data && data.error === "advanced_unlock_required")) {
        showLock("接口返回 403：需要家长解锁。未展示任何成员时间轴或其他私人内容。");
        return true;
      }
      return false;
    }

    function cancelUtterance() {
      state.speakingIndex = -1;
      if (global.speechSynthesis) {
        try { global.speechSynthesis.cancel(); } catch (_) {}
      }
      storyPanel.markSpeaking(-1);
    }

    function stopSpeech() {
      state.sequenceToken += 1;
      if (state.sequenceTimer) {
        global.clearTimeout(state.sequenceTimer);
        state.sequenceTimer = 0;
      }
      cancelUtterance();
    }

    function speakSegment(segment, index, onend) {
      if (!segment || !unlocked()) return;
      cancelUtterance();
      state.speakingIndex = index;
      storyPanel.markSpeaking(index);
      const text = String(segment.text || "");
      let finished = false;
      const finish = () => {
        if (finished) return;
        finished = true;
        if (typeof onend === "function") onend();
        else if (state.speakingIndex === index) stopSpeech();
      };
      if (global.speechSynthesis && typeof global.SpeechSynthesisUtterance === "function") {
        const utter = new global.SpeechSynthesisUtterance(text);
        utter.lang = "zh-CN";
        utter.rate = Math.max(0.85, Math.min(1.25, Number(segment.speed) || 1));
        utter.onend = finish;
        utter.onerror = finish;
        global.speechSynthesis.speak(utter);
        return;
      }
      // Only ask the host for TTS when this browser cannot read the segment.
      try {
        root.dispatchEvent(new CustomEvent("xiaoshu:experience-speak", {
          bubbles: true,
          detail: { segment: segment, index: index, mode: currentMode() },
        }));
      } catch (_) {}
      finish();
    }

    function speakSequence(segments, startIndex, token) {
      const list = segments || [];
      const idx = Number(startIndex) || 0;
      const seq = token == null ? state.sequenceToken : token;
      if (idx >= list.length) {
        stopSpeech();
        return;
      }
      const seg = list[idx];
      speakSegment(seg, idx, () => {
        const pause = Math.max(0, Number(seg && seg.pause_ms) || 240);
        state.sequenceTimer = global.setTimeout(() => {
          if (state.sequenceToken !== seq) return;
          speakSequence(list, idx + 1, seq);
        }, pause);
      });
    }

    function buildStoryPanel() {
      const panel = el("div", "experience-ui-panel");
      panel.dataset.panel = "story";
      const titleField = field("绘本标题", "input", { placeholder: "家庭绘本" });
      const bookField = field("书目 ID（可选）", "input", { placeholder: "book-forest" });
      const textField = field("故事正文", "textarea", { placeholder: "清晨的露珠挂在草叶上。\n小兔子：我们去采蘑菇吧？" });
      const actions = el("div", "experience-ui-row");
      const submit = el("button", "experience-ui-btn primary", "生成分镜");
      submit.type = "button";
      const autoRead = el("label", "experience-ui-toggle");
      const autoReadInput = document.createElement("input");
      autoReadInput.type = "checkbox";
      autoRead.appendChild(autoReadInput);
      autoRead.appendChild(document.createTextNode("生成后逐段朗读"));
      actions.appendChild(submit);
      actions.appendChild(autoRead);
      const status = el("div", "experience-ui-empty", "尚未生成分镜。");
      const segmentsBox = el("div", "experience-ui-segments");
      panel.appendChild(titleField.wrap);
      panel.appendChild(bookField.wrap);
      panel.appendChild(textField.wrap);
      panel.appendChild(actions);
      panel.appendChild(status);
      panel.appendChild(segmentsBox);

      function setEnabled(on) {
        submit.disabled = !on;
        titleField.input.disabled = !on;
        bookField.input.disabled = !on;
        textField.input.disabled = !on;
        autoReadInput.disabled = !on;
      }

      function setStatus(text, kind) {
        status.className = kind === "error" ? "experience-ui-error"
          : kind === "banner" ? "experience-ui-banner"
          : "experience-ui-empty";
        status.textContent = text;
      }

      function markSpeaking(index) {
        Array.prototype.forEach.call(segmentsBox.querySelectorAll(".experience-ui-segment"), (node) => {
          node.classList.toggle("is-speaking", Number(node.dataset.index) === index);
        });
      }

      function renderPlan(plan) {
        segmentsBox.innerHTML = "";
        const segments = (plan && plan.segments) || [];
        if (!segments.length) {
          setStatus("没有可展示的分镜。", "empty");
          return;
        }
        if (plan.degraded) {
          setStatus("绘本导演已降级：" + (plan.note || plan.degrade_reason || "使用小舒内置声线，仍可继续阅读。"), "banner");
        } else {
          setStatus("已生成 " + segments.length + " 段分镜。", "banner");
        }
        const silent = !shouldAutoSpeak(currentMode());
        autoReadInput.disabled = silent || !unlocked();
        if (silent) autoReadInput.checked = false;
        const autoAllowed = shouldAutoSpeak(currentMode()) && autoReadInput.checked;
        segments.forEach((seg, idx) => {
          const card = el("article", "experience-ui-segment");
          card.dataset.index = String(idx);
          const meta = el("div", "experience-ui-segment-meta");
          meta.appendChild(el("span", "experience-ui-chip", seg.kind || "narration"));
          meta.appendChild(el("span", "", "角色 " + (seg.speaker || "旁白")));
          meta.appendChild(el("span", "", "声线 " + (seg.voice_id || "默认")));
          card.appendChild(meta);
          card.appendChild(el("p", "experience-ui-segment-text", seg.text || ""));
          const row = el("div", "experience-ui-row");
          const readToggle = el("label", "experience-ui-toggle");
          const box = document.createElement("input");
          box.type = "checkbox";
          box.addEventListener("change", () => {
            if (box.checked) speakSegment(seg, idx);
            else if (state.speakingIndex === idx) stopSpeech();
          });
          readToggle.appendChild(box);
          readToggle.appendChild(document.createTextNode("朗读本段"));
          row.appendChild(readToggle);
          card.appendChild(row);
          segmentsBox.appendChild(card);
        });
        if (autoAllowed && segments[0]) {
          speakSequence(segments, 0);
        }
      }

      submit.addEventListener("click", async () => {
        if (!unlocked()) {
          showLock();
          return;
        }
        const text = String(textField.input.value || "").trim();
        if (!text) {
          setStatus("请先填写故事正文。", "error");
          return;
        }
        setStatus("正在生成分镜…", "empty");
        try {
          const { resp, data } = await apiFetch("/api/household/story/direct", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              text: text,
              title: String(titleField.input.value || "").trim(),
              book_id: String(bookField.input.value || "").trim(),
            }),
          });
          if (handleAuthFailure(resp.status, data)) return;
          if (!resp.ok || !data || data.ok === false) {
            setStatus((data && (data.error || data.detail)) || "绘本导演暂时不可用，未展示分镜。", "error");
            return;
          }
          state.storyPlan = normalizeStoryPlan(data);
          renderPlan(state.storyPlan);
        } catch (err) {
          setStatus("绘本请求失败，请稍后重试。", "error");
        }
      });

      return { panel, setEnabled, markSpeaking, setStatus };
    }

    function buildCreativePanel() {
      const panel = el("div", "experience-ui-panel");
      panel.dataset.panel = "creative";
      panel.hidden = true;
      const actionField = field("创意动作", "select");
      CREATIVE_WHITELIST.forEach((action) => {
        const opt = document.createElement("option");
        opt.value = action;
        opt.textContent = action;
        actionField.input.appendChild(opt);
      });
      const pathField = field("工作区内相对路径", "input", { placeholder: "art.png" });
      const outField = field("输出相对路径", "input", { placeholder: "art_crop.png" });
      const extraField = field("附加参数（JSON，可选）", "textarea", { placeholder: "{\"x\":0,\"y\":0,\"width\":80,\"height\":60}" });
      extraField.input.style.minHeight = "72px";
      const submit = el("button", "experience-ui-btn primary", "执行白名单动作");
      submit.type = "button";
      const status = el("div", "experience-ui-empty", "仅允许 import_copy / crop / deshadow_brighten / export_growth_card。");
      panel.appendChild(actionField.wrap);
      panel.appendChild(pathField.wrap);
      panel.appendChild(outField.wrap);
      panel.appendChild(extraField.wrap);
      panel.appendChild(submit);
      panel.appendChild(status);

      function setEnabled(on) {
        submit.disabled = !on;
        actionField.input.disabled = !on;
        pathField.input.disabled = !on;
        outField.input.disabled = !on;
        extraField.input.disabled = !on;
      }

      function setStatus(text, kind) {
        status.className = kind === "error" ? "experience-ui-error"
          : kind === "banner" ? "experience-ui-banner"
          : "experience-ui-empty";
        status.textContent = text;
      }

      submit.addEventListener("click", async () => {
        if (!unlocked()) {
          showLock();
          return;
        }
        const action = String(actionField.input.value || "").trim();
        if (!isCreativeActionAllowed(action)) {
          setStatus("已拒绝未授权动作：" + action, "error");
          return;
        }
        let extra = {};
        const rawExtra = String(extraField.input.value || "").trim();
        if (rawExtra) {
          try {
            extra = JSON.parse(rawExtra);
          } catch (_) {
            setStatus("附加参数必须是 JSON 对象。", "error");
            return;
          }
        }
        const payload = Object.assign({}, extra, { action: action });
        const rel = String(pathField.input.value || "").trim();
        const outputRel = String(outField.input.value || "").trim();
        if (rel && !payload.rel_path && action !== "import_copy") payload.rel_path = rel;
        if (rel && action === "import_copy" && !payload.source) payload.source = rel;
        if (outputRel && !payload.output_rel) payload.output_rel = outputRel;
        setStatus("正在执行…", "empty");
        try {
          const { resp, data } = await apiFetch("/api/household/creative/execute", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          if (handleAuthFailure(resp.status, data)) return;
          if (!resp.ok || !data || data.ok === false) {
            setStatus((data && (data.error || data.detail)) || "创意动作被拒绝。", "error");
            return;
          }
          const degraded = data.degraded ? "（已降级到本机处理）" : "";
          setStatus("完成 " + data.action + degraded + (data.output_path ? " → " + data.output_path : ""), "banner");
        } catch (_) {
          setStatus("创意工坊请求失败，请稍后重试。", "error");
        }
      });

      return { panel, setEnabled, setStatus };
    }

    function buildTimelinePanel() {
      const panel = el("div", "experience-ui-panel");
      panel.dataset.panel = "timeline";
      panel.hidden = true;
      const refresh = el("button", "experience-ui-btn", "刷新时间轴");
      refresh.type = "button";
      const status = el("div", "experience-ui-empty", "打开本页后读取当前成员的成长时间轴。");
      const list = el("div", "experience-ui-timeline");
      panel.appendChild(refresh);
      panel.appendChild(status);
      panel.appendChild(list);

      function setMessage(text, kind) {
        status.className = kind === "error" || kind === "lock" ? "experience-ui-error"
          : kind === "banner" ? "experience-ui-banner"
          : "experience-ui-empty";
        status.textContent = text;
      }

      function clearPrivate() {
        list.innerHTML = "";
      }

      function renderItems(items) {
        clearPrivate();
        const safeItems = (items || []).map(sanitizeTimelineItem);
        if (!safeItems.length) {
          setMessage("这位成员还没有成长记录。", "empty");
          return;
        }
        setMessage("共 " + safeItems.length + " 条。只显示类别、主题、状态与时间。", "banner");
        safeItems.forEach((item) => {
          const card = el("article", "experience-ui-timeline-item");
          const meta = el("div", "experience-ui-timeline-meta");
          meta.appendChild(el("span", "experience-ui-chip", item.category || "未分类"));
          meta.appendChild(el("span", "", item.topic || "未命名主题"));
          meta.appendChild(el("span", "", "状态 " + (item.status || "unknown")));
          card.appendChild(meta);
          const timeLine = el("div", "experience-ui-timeline-meta");
          timeLine.appendChild(el("span", "", "开始 " + formatTimelineTime(item.t_valid_from)));
          timeLine.appendChild(el("span", "", "结束 " + formatTimelineTime(item.t_valid_until)));
          card.appendChild(timeLine);
          list.appendChild(card);
        });
      }

      refresh.addEventListener("click", () => loadTimeline());

      return { panel, setMessage, clearPrivate, renderItems, refresh };
    }

    async function loadTimeline() {
      timelinePanel.clearPrivate();
      if (!unlocked()) {
        showLock();
        return;
      }
      const memberId = memberOrEmpty();
      if (!memberId) {
        timelinePanel.setMessage("未选择成员，无法读取成长时间轴。", "error");
        return;
      }
      timelinePanel.setMessage("正在读取成长时间轴…", "empty");
      try {
        const { resp, data } = await apiFetch(
          "/api/household/members/" + encodeURIComponent(memberId) + "/growth_timeline?limit=50",
          { method: "GET" }
        );
        if (handleAuthFailure(resp.status, data)) {
          timelinePanel.clearPrivate();
          return;
        }
        if (!resp.ok || !data || data.ok === false) {
          timelinePanel.clearPrivate();
          timelinePanel.setMessage((data && data.error) || "无法读取成长时间轴，未展示任何记录。", "error");
          return;
        }
        timelinePanel.renderItems(data.items || []);
      } catch (_) {
        timelinePanel.clearPrivate();
        timelinePanel.setMessage("时间轴请求失败，请稍后重试。", "error");
      }
    }

    function field(label, kind, attrs) {
      const wrap = el("label", "experience-ui-field");
      wrap.appendChild(el("span", "", label));
      const input = document.createElement(kind === "textarea" ? "textarea" : kind === "select" ? "select" : "input");
      if (kind === "input") input.type = "text";
      Object.keys(attrs || {}).forEach((key) => {
        input.setAttribute(key, attrs[key]);
      });
      wrap.appendChild(input);
      return { wrap, input };
    }

    function refreshGate() {
      applyDuFlexChrome();
      renderTabs();
      if (!unlocked()) showLock();
      else {
        hideLock();
        if (state.tab === "timeline") loadTimeline();
      }
    }

    refreshGate();

    return {
      destroy() {
        destroyed = true;
        stopSpeech();
        root.innerHTML = "";
      },
      refresh: refreshGate,
      setScene(next) {
        const patch = next || {};
        if (patch.scene != null) state.scene = patch.scene;
        if (patch.role != null) state.role = patch.role;
        if (patch.gameContext != null || patch.game_context != null) {
          state.gameContext = Boolean(patch.gameContext || patch.game_context);
        }
        if (patch.homework != null) state.homework = Boolean(patch.homework);
        if (patch.userOverride != null || patch.user_override != null) {
          state.userOverride = patch.userOverride != null ? patch.userOverride : patch.user_override;
        }
        refreshGate();
      },
      getOutputMode: currentMode,
    };
  }

  const api = {
    mountExperienceUI,
    chooseOutputMode,
    shouldAutoSpeak,
    isCreativeActionAllowed,
    sanitizeTimelineItem,
    normalizeStoryPlan,
    CREATIVE_WHITELIST,
    OUTPUT_MODES,
  };

  global.mountExperienceUI = mountExperienceUI;
  global.XiaoshuExperienceUI = api;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
