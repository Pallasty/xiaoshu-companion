(() => {
  "use strict";
  const root = document.getElementById("roleWorkflowSection");
  if (!root) return;
  const $ = (id) => document.getElementById(id);
  const roleSelect = $("roleWorkflowRole");
  const workflowSelect = $("roleWorkflowType");
  const backendSelect = $("roleWorkflowBackend");
  const toolsBox = $("roleWorkflowTools");
  const instructions = $("roleWorkflowInstructions");
  const status = $("roleWorkflowStatus");
  const description = $("roleWorkflowDescription");
  const saveButton = $("roleWorkflowSave");
  const resetButton = $("roleWorkflowReset");
  const eventsBox = $("roleWorkflowLockEvents");
  const terminalStatus = $("roleWorkflowTerminalStatus");
  const terminalReset = $("roleWorkflowTerminalReset");
  let data = null;
  let request = null;
  let generation = 0;
  let busy = false;

  const reasons = {
    "voiceprint:audio_too_short": "语音过短，无法识别声纹",
    "voiceprint:low_confidence": "声纹识别置信度低",
    "voiceprint:ambiguous": "声纹识别存在歧义",
    "voiceprint:unavailable": "声纹识别不可用",
    "voiceprint:different_member": "识别到另一位成员",
    "member_switch": "切换成员",
    "websocket_disconnected": "连接断开",
    "grant_expired": "解锁已过期",
    "manual_lock": "手动结束个人对话",
    "reauthenticate": "重新验证个人身份",
    "member_role_changed": "成员角色已更改",
    "member_deleted": "成员已删除",
    "passcode_changed": "密码已更改",
    "face_identity_conflict": "人脸与当前成员不一致",
    "identity:conflict": "人脸与声纹不一致",
    "identity:stale_or_unknown": "人脸识别结果已过期或无法确认",
    "identity:group": "检测到多人",
    "identity:unavailable": "身份识别不可用",
    "public_terminal": "公共终端",
    "advanced_lock:manual": "手动锁定高级配置",
    "advanced_lock:websocket_disconnected": "连接断开，撤销高级解锁",
    "advanced_lock:member_switch": "切换成员，撤销高级解锁",
    "advanced_lock:identity_lock": "身份检查，撤销高级解锁",
    "advanced_lock:non_admin_member": "当前成员不是管理员",
    "advanced_lock:expired": "高级解锁已过期",
    "advanced_lock:manual_or_unspecified": "撤销高级解锁",
  };

  function setBusy(value) {
    busy = value;
    root.querySelectorAll("select, input, textarea, button").forEach((el) => {
      el.disabled = value || !data;
    });
    if (!value && data) applyRoleLimits();
  }

  function applyRoleLimits() {
    const guest = roleSelect.value === "guest";
    backendSelect.disabled = busy || guest;
    const workflow = workflowSelect.value;
    toolsBox.querySelectorAll("input").forEach((el) => {
      const local = ["home_status", "assistant_status", "ab_memory_search", "story_bookmark"].includes(el.value);
      el.disabled = busy || guest || workflow === "conversation" ||
        (workflow === "local_readonly" && !local);
    });
    description.textContent = data?.workflows[workflow]?.description || "";
  }

  function render() {
    if (!data) return;
    const cfg = data.roles[roleSelect.value];
    workflowSelect.replaceChildren();
    cfg.available_workflows.forEach((key) => {
      const option = document.createElement("option");
      option.value = key;
      option.textContent = data.workflows[key].label;
      workflowSelect.appendChild(option);
    });
    workflowSelect.value = cfg.workflow;
    backendSelect.value = cfg.backend;
    instructions.value = cfg.instructions || "";
    toolsBox.replaceChildren();
    if (!cfg.available_tools.length) {
      const empty = document.createElement("small");
      empty.textContent = "访客不使用家庭工具。";
      toolsBox.appendChild(empty);
    }
    cfg.available_tools.forEach((name) => {
      const label = document.createElement("label");
      label.className = "mode-check";
      const input = document.createElement("input");
      input.type = "checkbox";
      input.value = name;
      input.checked = cfg.tools.includes(name);
      label.append(input, document.createTextNode(" " + (data.tool_labels[name] || name)));
      toolsBox.appendChild(label);
    });
    setBusy(busy);
  }

  async function loadEvents(gen) {
    try {
      const resp = await request("/api/parent/advanced/lock_events");
      if (gen !== generation || !resp.ok) return;
      const result = await resp.json();
      if (gen !== generation) return;
      eventsBox.replaceChildren();
      const events = result.events || [];
      if (!events.length) {
        const li = document.createElement("li");
        li.textContent = "本次服务启动后暂无锁定记录。";
        eventsBox.appendChild(li);
      }
      events.slice(0, 20).forEach((event) => {
        const li = document.createElement("li");
        const time = new Date(event.ts * 1000).toLocaleTimeString();
        const action = event.action === "restricted_turn" ? "保留解锁，仅限制本轮" : "已锁定";
        li.textContent = `${time} · ${reasons[event.reason] || event.reason} · ${action}`;
        eventsBox.appendChild(li);
      });
    } catch (_) {}
  }

  async function loadTerminal(gen, reset = false) {
    if (!terminalStatus || !terminalReset || !request) return;
    try {
      const options = reset ? {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reset_shared: true }),
      } : {};
      const resp = await request("/api/parent/advanced/terminal_access", options);
      const result = await resp.json();
      if (gen !== generation) return;
      if (!resp.ok) {
        terminalStatus.textContent = resp.status === 403 ? "" : (result.error || "无法读取当前终端状态。");
        terminalReset.classList.add("hidden");
        return;
      }
      if (!result.connected) terminalStatus.textContent = "";
      else if (result.personal) terminalStatus.textContent = "当前浏览器是个人终端：声纹不确定时保留解锁，并限制当轮操作。";
      else terminalStatus.textContent = "当前浏览器按共享终端处理：声纹不确定时会锁定。";
      terminalReset.classList.toggle("hidden", !result.can_reset);
    } catch (_) {}
  }

  const diagList = $("turnDiagnosticsList");
  const heading = $("turnDiagnosticsSection")?.querySelector('summary');
  if (heading) heading.textContent = '语音、任务查询与受限对话诊断';
  const diagCheck = $("turnDiagnosticsStoreText");
  const diagStatus = $("turnDiagnosticsStatus");
  let diagSeq = 0;
  let diagSaving = false;
  const vpReasons = {
    matched: "已识别", audio_too_short: "语音过短", low_confidence: "置信度低",
    ambiguous: "识别存在歧义", unavailable: "识别不可用", disabled: "声纹识别未开启",
    no_enrolled: "没有已录制的声纹",
  };
  const intentNames = {
    home_status: "家庭设备查询", home: "家庭设备查询", assistant_status: "小舒状态查询",
    memory: "个人记忆", weather: "天气", story: "故事", incomplete: "未说完的句子",
    conversation: "普通对话", freehand_sessions: "工作进度",
  };
  const memberName = (id) => {
    const options = Array.from(document.querySelectorAll("#advTargetMemberSelect option"));
    const found = options.find((o) => o.value === id);
    return found ? found.textContent.replace(/（[^）]*）$/, "") : (id || "未知成员");
  };
  const fmt = (v) => typeof v === "number" ? v.toFixed(2) : "—";

  const focusReasons = {
    active: '关注有效（未读取任务）', missing: '未找到关注', expired: '关注已过期', cancelled: '已主动取消关注',
    changed: '关注对象已变更或无法接续', unavailable: '原会话不可用', mismatch: '工作或工具不匹配',
    read_unavailable: '本次读取不可用，关注保留', read_ok: '已读取进度，不代表任务完成',
    unlock: '需同一家长重新解锁', terminal: '非个人终端', identity: '本轮身份未确认',
    personal: '未取得个人对话权限', privacy: '当前成员的安全锁已开启',
    member_tasks: '模型与工具权限 → 本人 → Agent 目录白名单 → 对话查询任务',
    role_tasks: '角色与技能 → 家长 → 电脑节点任务',
    denied: '成员或工作流不允许查看', interrupted: '未取得查询结果',
  };
  function renderDiagnostics(result) {
    if (!diagList) return;
    const until = Number(result.text_until || 0);
    diagCheck.checked = until > 0;
    diagStatus.textContent = until > 0
      ? `正在临时保存受限对话原文，${new Date(until * 1000).toLocaleString()} 自动关闭。关闭后会删除已保存的原文。`
      : "当前不保存受限对话原文。";
    diagList.replaceChildren();
    const events = result.events || [];
    if (!events.length) {
      const li = document.createElement("li");
      li.textContent = "暂无诊断记录。";
      diagList.appendChild(li);
    }
    events.slice(0, 30).forEach((e) => {
      const li = document.createElement("li");
      li.style.marginBottom = "10px";
      const lines = [];
      const access = e.identity_locked ? "已锁定" : e.restricted ? "限制本轮" : "正常";
      lines.push(`${new Date(e.ts * 1000).toLocaleTimeString()} · ${memberName(e.member_id)} · ${e.input === "voice" ? "语音" : "文字"} · ${access}`);
      if (e.focus_result) {
        const reason = focusReasons[e.focus_result] || '状态未确认';
        li.textContent = `${new Date(e.ts * 1000).toLocaleTimeString()} · ${e.input === 'voice' ? '语音' : '文字'} · 工作进度：${reason}`;
        diagList.appendChild(li);
        return;
      }
      const v = e.voiceprint;
      if (v) {
        let text = `声纹：${vpReasons[v.reason] || v.reason || "未知"}`;
        if (typeof v.score === "number") {
          text += ` · 分数 ${fmt(v.score)}（阈值 ${fmt(v.threshold)}） · 第二候选 ${fmt(v.second_score)} · 差距 ${fmt(v.margin)}（要求 ${fmt(v.required_margin)}） · 有效语音 ${fmt(v.duration_s)} 秒`;
          if (v.candidate_id) text += ` · 最接近 ${memberName(v.candidate_id)}`;
        }
        lines.push(text);
      }
      if (e.restriction_reason && e.restriction_reason.startsWith("identity:")) {
        lines.push(`限制原因：${reasons[e.restriction_reason] || e.restriction_reason}`);
      }
      const tools = (e.tools || []).map((t) => `${(data && data.tool_labels && data.tool_labels[t.name]) || t.name}（${t.status === "ok" ? "成功" : t.status}）`);
      lines.push(`类型：${intentNames[e.intent] || e.intent || "普通对话"} · 工具：${tools.length ? tools.join("、") : "无"}${e.backend ? " · " + e.backend : ""}${typeof e.total_ms === "number" ? " · " + (e.total_ms / 1000).toFixed(1) + " 秒" : ""}${e.outcome && e.outcome !== "completed" ? " · " + (e.outcome === "cancelled" ? "已取消" : "出错") : ""}`);
      if (e.user_text) {
        lines.push(`用户：${e.user_text}`);
        if (e.assistant_text) lines.push(`小舒：${e.assistant_text}`);
      }
      lines.forEach((line) => {
        const div = document.createElement("div");
        div.textContent = line;
        li.appendChild(div);
      });
      diagList.appendChild(li);
    });
  }

  async function loadDiagnostics(gen, change) {
    if (!diagList || !request) return;
    const saving = typeof change === "boolean";
    if (diagSaving && !saving) return;
    const seq = ++diagSeq;
    if (saving) { diagSaving = true; diagCheck.disabled = true; }
    try {
      const options = saving ? {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ store_text: change }),
      } : {};
      const resp = await request("/api/parent/advanced/turn_diagnostics", options);
      if (gen !== generation || seq !== diagSeq) return;
      if (!resp.ok) throw new Error(resp.status === 403 ? "仅管理员解锁后可查看诊断记录。" : "无法读取或保存诊断设置。");
      const result = await resp.json();
      if (gen !== generation || seq !== diagSeq) return;
      renderDiagnostics(result);
    } catch (err) {
      if (gen === generation && seq === diagSeq) {
        if (saving) diagCheck.checked = !change;
        diagStatus.textContent = err.message || "无法读取诊断记录。";
      }
    } finally {
      if (saving) {
        diagSaving = false;
        if (gen === generation) diagCheck.disabled = !data;
      }
    }
  }

  if (diagCheck) diagCheck.addEventListener("change", () => {
    if (data && request) loadDiagnostics(generation, diagCheck.checked);
  });
  if ($("turnDiagnosticsRefresh")) $("turnDiagnosticsRefresh").addEventListener("click", () => {
    if (data && request) loadDiagnostics(generation);
  });

  async function load(fetcher) {
    if (fetcher) request = fetcher;
    if (!request) return;
    const gen = ++generation;
    busy = false;
    try {
      const resp = await request("/api/parent/advanced/role_workflows");
      if (gen !== generation) return;
      if (!resp.ok) throw new Error("无法读取角色工作流，请重新解锁高级配置。");
      const result = await resp.json();
      if (gen !== generation) return;
      data = result;
      status.textContent = "";
      render();
      await loadEvents(gen);
      await loadTerminal(gen);
      await loadDiagnostics(gen);
    } catch (err) {
      if (gen === generation) status.textContent = err.message || "无法读取角色工作流。";
    }
  }

  function clear() {
    generation++;
    data = null;
    request = null;
    busy = false;
    instructions.value = "";
    toolsBox.replaceChildren();
    eventsBox.replaceChildren();
    diagSeq++;
    if (diagList) diagList.replaceChildren();
    if (diagCheck) diagCheck.checked = false;
    if (diagStatus) diagStatus.textContent = "";
    if (terminalStatus) terminalStatus.textContent = "";
    if (terminalReset) terminalReset.classList.add("hidden");
    status.textContent = "";
    description.textContent = "";
    setBusy(false);
  }

  async function save(reset = false) {
    if (!data || !request || busy) return;
    const gen = generation;
    const role = roleSelect.value;
    const body = reset ? { reset: true } : {
      workflow: workflowSelect.value,
      backend: backendSelect.value,
      tools: Array.from(toolsBox.querySelectorAll("input:checked")).map((el) => el.value),
      instructions: instructions.value,
    };
    setBusy(true);
    status.textContent = "正在保存…";
    try {
      const resp = await request(`/api/parent/advanced/role_workflows/${encodeURIComponent(role)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const result = await resp.json();
      if (gen !== generation) return;
      if (!resp.ok || !result.ok) {
        throw new Error(resp.status === 403 ? "高级解锁已失效，请重新解锁。" : (result.error || "保存失败。"));
      }
      data = result;
      status.textContent = reset ? "已恢复默认工作流。" : "已保存，从下一轮对话开始生效。";
      window.dispatchEvent(new CustomEvent("xiaoshu-role-workflows-saved"));
    } catch (err) {
      if (gen === generation) status.textContent = err.message || "保存失败。";
    } finally {
      if (gen === generation) {
        busy = false;
        if (reset || status.textContent.startsWith("已保存") || status.textContent.startsWith("已恢复")) render();
        else setBusy(false);
      }
    }
  }

  if (terminalReset) terminalReset.addEventListener("click", () => {
    if (data && request) loadTerminal(generation, true);
  });
  roleSelect.addEventListener("change", () => {
    status.textContent = "";
    render();
  });
  workflowSelect.addEventListener("change", applyRoleLimits);
  saveButton.addEventListener("click", () => save(false));
  resetButton.addEventListener("click", () => save(true));
  $("roleWorkflowRefreshEvents").addEventListener("click", () => {
    if (request) loadEvents(generation);
  });
  setBusy(false);
  window.xiaoshuRoleWorkflows = { load, clear };
})();
