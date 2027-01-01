/* Xiaoshu Companion Stage 1 — LAN Mobile WebSocket + WebAudio VAD + Gapless Interruptible TTS */

(() => {
  const connDot = document.getElementById("connDot");
  const connText = document.getElementById("connText");
  const routeBadge = document.getElementById("routeBadge");
  const stateLabel = document.getElementById("stateLabel");
  const stageMeta = document.getElementById("stageMeta");
  const vuFill = document.getElementById("vuFill");
  const thinkingMotionSelect = document.getElementById("thinkingMotionSelect");
  const feedbackZone = document.getElementById("feedbackZone");
  const historyTopBar = document.getElementById("historyTopBar");
  const loadOlderHistoryBtn = document.getElementById("loadOlderHistoryBtn");
  const clearScreenBtn = document.getElementById("clearScreenBtn");
  const chatHistory = document.getElementById("chatHistory");
  const scrollBottomBtn = document.getElementById("scrollBottomBtn");
  const userBubble = document.getElementById("userBubble");
  const botBubble = document.getElementById("botBubble");
  const audioResumeBanner = document.getElementById("audioResumeBanner");
  const visualCard = document.getElementById("visualCard");
  const cardTitle = document.getElementById("cardTitle");
  const cardPoints = document.getElementById("cardPoints");
  const cardLinks = document.getElementById("cardLinks");
  const aiPrefsHeading = document.getElementById("aiPrefsHeading");
  const prefMaxRecordSlider = document.getElementById("prefMaxRecordSlider");
  const prefMaxRecordVal = document.getElementById("prefMaxRecordVal");
  const prefMaxInputSlider = document.getElementById("prefMaxInputSlider");
  const prefMaxInputVal = document.getElementById("prefMaxInputVal");
  const prefMemoryMode = document.getElementById("prefMemoryMode");
  const prefToneStyle = document.getElementById("prefToneStyle");
  const prefCustomToneNote = document.getElementById("prefCustomToneNote");
  const prefReasoningDepthSlider = document.getElementById("prefReasoningDepthSlider");
  const prefReasoningDepthVal = document.getElementById("prefReasoningDepthVal");
  const prefOutputLengthSlider = document.getElementById("prefOutputLengthSlider");
  const prefOutputLengthVal = document.getElementById("prefOutputLengthVal");
  const prefWebSearchCheck = document.getElementById("prefWebSearchCheck");
  const prefRecommendLinksCheck = document.getElementById("prefRecommendLinksCheck");
  const prefCnResourcesCheck = document.getElementById("prefCnResourcesCheck");
  const prefOverseasResourcesCheck = document.getElementById("prefOverseasResourcesCheck");
  const prefChildSafeCheck = document.getElementById("prefChildSafeCheck");
  const prefResourceSitesGrid = document.getElementById("prefResourceSitesGrid");
  const prefSitesPolicyHint = document.getElementById("prefSitesPolicyHint");
  const configMemberBar = document.getElementById("configMemberBar");
  const configMemberPills = document.getElementById("configMemberPills");
  const liveUserActions = document.getElementById("liveUserActions");
  const liveEditQBtn = document.getElementById("liveEditQBtn");
  const liveRecallQBtn = document.getElementById("liveRecallQBtn");
  const liveBotActions = document.getElementById("liveBotActions");
  const liveReplayBtn = document.getElementById("liveReplayBtn");
  const liveLikeBtn = document.getElementById("liveLikeBtn");
  const liveDislikeBtn = document.getElementById("liveDislikeBtn");
  const liveRegenBtn = document.getElementById("liveRegenBtn");
  const liveRegenModelSelect = document.getElementById("liveRegenModelSelect");
  const liveDeepBtn = document.getElementById("liveDeepBtn");
  const liveCopyBtn = document.getElementById("liveCopyBtn");
  const codexEffortSelect = document.getElementById("codexEffortSelect");
  const codexTimeoutSelect = document.getElementById("codexTimeoutSelect");
  const codexEphemeralCheck = document.getElementById("codexEphemeralCheck");
  const freehandModelInput = document.getElementById("freehandModelInput");
  const freehandEffortSelect = document.getElementById("freehandEffortSelect");
  const freehandTimeoutInput = document.getElementById("freehandTimeoutInput");
  const cursorModelSelect = document.getElementById("cursorModelSelect");
  const cursorModeSelect = document.getElementById("cursorModeSelect");
  const cursorTimeoutSelect = document.getElementById("cursorTimeoutSelect");
  const keyboardToggleBtn = document.getElementById("keyboardToggleBtn");
  const quickKeyboardBar = document.getElementById("quickKeyboardBar");
  const quickKeyboardInput = document.getElementById("quickKeyboardInput");
  const quickKeyboardCloseBtn = document.getElementById("quickKeyboardCloseBtn");
  const photoChoiceSheet = document.getElementById("photoChoiceSheet");
  const photoChoiceCameraBtn = document.getElementById("photoChoiceCameraBtn");
  const photoChoiceAlbumBtn = document.getElementById("photoChoiceAlbumBtn");
  const photoChoiceBackBtn = document.getElementById("photoChoiceBackBtn");
  const quickAlbumInput = document.getElementById("quickAlbumInput");
  const talkBtn = document.getElementById("talkBtn");
  const talkIcon = document.getElementById("talkIcon");
  const talkText = document.getElementById("talkText");
  const holdTalkBtn = document.getElementById("holdTalkBtn");
  const holdTalkIcon = document.getElementById("holdTalkIcon");
  const holdTalkText = document.getElementById("holdTalkText");
  const quickPhotoBtn = document.getElementById("quickPhotoBtn");
  const quickPhotoText = document.getElementById("quickPhotoText");
  const quickPhotoInput = document.getElementById("quickPhotoInput");
  const childQuickChips = document.getElementById("childQuickChips");
  const stageMain = document.getElementById("stageMain");
  const memberUiProfileSelect = document.getElementById("memberUiProfileSelect");
  const memberThemeSelect = document.getElementById("memberThemeSelect");
  const stopBtn = document.getElementById("stopBtn");
  const avatarZone = document.getElementById("avatarZone");
  const parentToggle = document.getElementById("parentToggle");
  const parentDrawer = document.getElementById("parentDrawer");
  const voiceSelect = document.getElementById("voiceSelect");
  const avatarPicker = document.getElementById("avatarPicker");
  const linglianStage = document.querySelector(".linglian-stage");
  const memberPrefHint = document.getElementById("memberPrefHint");
  const cloudModeSelect = document.getElementById("cloudModeSelect");
  const cloudBackendSelect = document.getElementById("cloudBackendSelect");
  const codexModelSelect = document.getElementById("codexModelSelect");
  const autoStopVad = document.getElementById("autoStopVad");
  const visionConsentCheck = document.getElementById("visionConsentCheck");
  const onkyoL1Check = document.getElementById("onkyoL1Check");
  const homeL1Check = document.getElementById("homeL1Check");
  const cloudLookupCheck = document.getElementById("cloudLookupCheck");
  const voiceprintCheck = document.getElementById("voiceprintCheck");
  const advancedGateBar = document.getElementById("advancedGateBar");
  const advancedConfigToggleBtn = document.getElementById("advancedConfigToggleBtn");
  const advancedLockNowBtn = document.getElementById("advancedLockNowBtn");
  const advancedConfigPanel = document.getElementById("advancedConfigPanel");
  const advancedUnlockStatusLine = document.getElementById("advancedUnlockStatusLine");
  const codexSandboxSelect = document.getElementById("codexSandboxSelect");
  const cursorExecModeSelect = document.getElementById("cursorExecModeSelect");
  const agentWorkspaceSelect = document.getElementById("agentWorkspaceSelect");
  const ttsEngineModeSelect = document.getElementById("ttsEngineModeSelect");
  const advTargetMemberSelect = document.getElementById("advTargetMemberSelect");
  const advMemberPills = document.getElementById("advMemberPills");
  const familyDailyModeCheck = document.getElementById("familyDailyModeCheck");
  let familyDailyModeEnabled = false;
  let privacyLocked = false, publicOnly = false;
  const closeOperations = window.setupHomeOperations?.(() => advancedUnlockToken, () => {
    if (!advancedUnlockToken || ws?.readyState !== WebSocket.OPEN || recording || startingRecording) return false;
    parentDrawer.classList.add('hidden');
    triggerQuestionTurn('我的跨端关注还有效吗？');
    return true;
  }, () => detectSatelliteKind() === 'desktop');
  const resumeDaily = document.getElementById("resumeDaily");
  const advMemberPolicyHint = document.getElementById("advMemberPolicyHint");
  const advMemberBackendSelect = document.getElementById("advMemberBackendSelect");
  const advMemberTtsSelect = document.getElementById("advMemberTtsSelect");
  const advMemberBudgetInput = document.getElementById("advMemberBudgetInput");
  const advMemberVisionCheck = document.getElementById("advMemberVisionCheck");
  const advPublicSkillCheck = document.getElementById("advPublicSkillCheck");
  const advPublicMethodCheck = document.getElementById("advPublicMethodCheck");
  const advPublicCoachCheck = document.getElementById("advPublicCoachCheck");
  const advMemberLookupCheck = document.getElementById("advMemberLookupCheck");
  const advMemberDesktopAgentCheck = document.getElementById("advMemberDesktopAgentCheck");
  const advDesktopCliSection = document.getElementById("advDesktopCliSection");
  const advDesktopCliNote = document.getElementById("advDesktopCliNote");
  let memberAdvancedPoliciesCache = {};
  let advSelectedMemberId = "";
  const codexTrustMcpCheck = document.getElementById("codexTrustMcpCheck");
  const cursorApproveMcpsCheck = document.getElementById("cursorApproveMcpsCheck");
  const changePasscodeForm = document.getElementById("changePasscodeForm");
  const newAdvancedPasscodeInput = document.getElementById("newAdvancedPasscodeInput");
  const changePasscodeStatusLine = document.getElementById("changePasscodeStatusLine");
  const advancedUnlockModal = document.getElementById("advancedUnlockModal");
  const advancedModalCloseBtn = document.getElementById("advancedModalCloseBtn");
  const advancedSetupForm = document.getElementById("advancedSetupForm");
  const advancedSetupCode1 = document.getElementById("advancedSetupCode1");
  const advancedSetupCode2 = document.getElementById("advancedSetupCode2");
  const advancedUnlockMethods = document.getElementById("advancedUnlockMethods");
  const advancedPasscodeForm = document.getElementById("advancedPasscodeForm");
  const advancedPasscodeInput = document.getElementById("advancedPasscodeInput");


  const advancedModalMsg = document.getElementById("advancedModalMsg");
  let advancedUnlockToken = "";
  let relay;
  let experienceStudio = null;
  let personalKey = "";
  let personalTimer;
  const personalLock = document.getElementById("personalLock");
  const personalDialog = document.getElementById("personalDialog");
  const personalCode = document.getElementById("personalCode");

  function privateFetch(url, options = {}) {
    const headers = new Headers(options.headers);
    if (advancedUnlockToken) headers.set("X-Advanced-Token", advancedUnlockToken);
    if (personalKey && url.startsWith("/api/household/history?")) headers.set("X-Member-Token", personalKey);
    return fetch(url, { ...options, headers, redirect: "error" });
  }

  const idDialog = document.getElementById("identityDialog");
  const idVideo = document.getElementById("identityVideo");
  const idPin = document.getElementById("identityPin");
  const idResult = document.getElementById("identityResult");
  const idManage = document.getElementById("identityManage");
  let captureEpoch = 0;
  let previewTimer;
  function stopIdentity() {
    captureEpoch++;
    clearTimeout(previewTimer);
    idPin.value = "";
    idVideo.srcObject?.getTracks().forEach(track => track.stop());
    idVideo.srcObject = null;
  }
  document.getElementById("identityOpen").onclick = () => {
    closeCamera();
    stopIdentity();
    idManage.open = false;
    idManage.hidden = !personalKey;
    document.getElementById("identityTitle").textContent =
      "本机认人 · " + (memberSelect.selectedOptions[0]?.textContent || activeMemberId);
    idResult.textContent = personalKey ? "撤销登记无需开镜头。" : "长期登记请先点锁开启个人对话。";
    idDialog.showModal();
  };
  document.getElementById("identityPreview").onclick = async () => {
    stopIdentity();
    const epoch = captureEpoch;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "user" }, width: { ideal: 640 } }, audio: false
      });
      if (epoch !== captureEpoch || !idDialog.open || document.hidden) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      idVideo.srcObject = stream;
      previewTimer = setTimeout(stopIdentity, 30000);
      await idVideo.play();
      idResult.textContent = "预览最多 30 秒，拍摄后自动关镜头。";
    } catch (_) {
      if (epoch === captureEpoch) {
        stopIdentity();
        idResult.textContent = "请检查前置镜头权限。";
      }
    }
  };
  async function captureIdentity(action) {
    const target = activeMemberId;
    const grant = personalKey;
    if (action !== "probe" && (!grant || !/^\d{6}$/.test(idPin.value))) {
      idResult.textContent = "请家长输入 6 位高级密码。";
      return;
    }
    if (action !== "forget" && (!idVideo.srcObject || !idVideo.videoWidth)) {
      idResult.textContent = "请先打开预览并等待画面出现。";
      return;
    }
    const epoch = ++captureEpoch;
    const frames = [];
    try {
      const count = action === "enroll" ? 3 : action === "probe" ? 1 : 0;
      for (let i = 0; i < count; i++) {
        if (i) await new Promise(resolve => setTimeout(resolve, 450));
        if (epoch !== captureEpoch || !idDialog.open || document.hidden ||
            target !== activeMemberId || grant !== personalKey || !idVideo.srcObject) return;
        const canvas = document.createElement("canvas");
        const scale = Math.min(1, 640 / Math.max(idVideo.videoWidth, idVideo.videoHeight));
        canvas.width = Math.round(idVideo.videoWidth * scale);
        canvas.height = Math.round(idVideo.videoHeight * scale);
        canvas.getContext("2d").drawImage(idVideo, 0, 0, canvas.width, canvas.height);
        frames.push({b64: canvas.toDataURL("image/jpeg", 0.85).split(",")[1]});
        idResult.textContent = `已采集 ${i + 1} / ${count}`;
      }
      sendJson({type: "identity", action, member_id: target, consent: true, frames,
                passcode: action === "probe" ? undefined : idPin.value});
      idResult.textContent = "正在本机处理…";
    } finally {
      if (epoch === captureEpoch) stopIdentity();
    }
  }
  for (const action of ["Probe", "Enroll", "Forget"]) {
    document.getElementById("identity" + action).onclick = () => captureIdentity(action.toLowerCase());
  }
  document.getElementById("identityClose").onclick = () => idDialog.close();
  idDialog.addEventListener("close", stopIdentity);
  document.addEventListener("visibilitychange", () => { if (document.hidden) idDialog.close(); });

  const portraitDialog = document.getElementById("portraitDialog");
  const portraitOpen = document.getElementById("portraitOpen");
  const portraitVideo = document.getElementById("portraitVideo");
  const portraitResult = document.getElementById("portraitResult");
  let portraitTimer;
  function stopPortrait() {
    clearTimeout(portraitTimer);
    portraitVideo.srcObject?.getTracks().forEach((t) => t.stop());
    portraitVideo.srcObject = null;
  }
  portraitOpen.addEventListener("click", async () => {
    if (!personalKey) return;
    closeCamera();
    portraitResult.textContent = "请只让本人入镜，拍摄后自动关镜头。";
    portraitDialog.showModal();
    const grant = personalKey;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "user" }, width: { ideal: 640 } }, audio: false
      });
      if (!portraitDialog.open || grant !== personalKey || portraitVideo.srcObject) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      portraitVideo.srcObject = stream;
      portraitTimer = setTimeout(stopPortrait, 30000);
      await portraitVideo.play();
    } catch (_) {
      stopPortrait();
      portraitResult.textContent = "前置镜头不可用，请检查浏览器权限。";
    }
  });
  function takePortrait(action) {
    if (!personalKey || !portraitVideo.srcObject || !portraitVideo.videoWidth) {
      portraitResult.textContent = "请等预览出现，镜头已关时请重新打开照镜子。";
      return;
    }
    const canvas = document.createElement("canvas");
    const scale = Math.min(1, 768 / Math.max(portraitVideo.videoWidth, portraitVideo.videoHeight));
    canvas.width = Math.round(portraitVideo.videoWidth * scale);
    canvas.height = Math.round(portraitVideo.videoHeight * scale);
    try {
      canvas.getContext("2d").drawImage(portraitVideo, 0, 0, canvas.width, canvas.height);
      const b64 = canvas.toDataURL("image/jpeg", 0.86).split(",")[1];
      sendJson({type: "portrait", action, member_id: activeMemberId, consent: true, frame: {b64}});
      portraitResult.textContent = "镜头已关，正在本机处理…";
    } finally {
      stopPortrait();
    }
  }
  document.getElementById("portraitCheck").onclick = () => takePortrait("check");
  document.getElementById("portraitEnroll").onclick = () => takePortrait("enroll");
  document.getElementById("portraitClear").onclick = () => {
    stopPortrait();
    sendJson({type: "portrait", action: "clear"});
  };
  document.getElementById("portraitClose").onclick = () => portraitDialog.close();
  portraitDialog.addEventListener("close", () => { stopPortrait(); portraitResult.textContent = ""; });
  document.addEventListener("visibilitychange", () => { if (document.hidden) portraitDialog.close(); });

  const draftDialog = document.getElementById("memoryDraftDialog");
  const draftText = document.getElementById("memoryDraftText");
  let draftTimer, draftGrant = "", draftMember = "";
  function closeDraft(confirm = false) {
    clearTimeout(draftTimer);
    if (draftGrant && draftGrant === personalKey && draftMember === activeMemberId) {
      sendJson({type: "confirm_memory_draft", confirm, member_id: draftMember, history_token: draftGrant});
    }
    draftGrant = draftMember = draftText.textContent = "";
    draftDialog.close();
  }
  document.getElementById("memoryDraftSave").onclick = () => closeDraft(true);
  document.getElementById("memoryDraftSkip").onclick = () => closeDraft();
  draftDialog.addEventListener("cancel", () => closeDraft());
  document.addEventListener("visibilitychange", () => { if (document.hidden && draftDialog.open) closeDraft(); });

  function clearPersonalAccess() {
    clearStatusReply();
    if (recording || startingRecording) stopRecording(false);
    clearTimeout(personalTimer);
    personalKey = "";
    closeDraft();
    stopIdentity();
    idDialog.close();
    personalDialog.close();
    if (historyList) historyList.replaceChildren();
    portraitOpen.hidden = true;
    portraitDialog.close();
    stopPortrait();
    personalLock.textContent = "🔒";
    personalLock.title = "公开模式，点此解锁个人对话";
    personalLock.setAttribute("aria-label", "解锁个人对话");
    lastHydratedMemberId = "";
    if (chatHistory) chatHistory.replaceChildren();
    historyHasMore = false;
    oldestLoadedTurnId = null;
    updateHistoryTopBar();
    if (userBubble) userBubble.textContent = "";
    if (botBubble) {
      botBubble.textContent = familyDailyModeEnabled && !privacyLocked && !publicOnly
        ? "家庭日常模式已开启，直接说话就能记录对话与学习记忆；需要电脑节点或修改高级权限时请点锁解锁。"
        : "公开模式可以直接聊天。需要个人记忆时，请家长点锁解锁。";
    }
    updatePublicModeBanner();
    liveTurnArchived = true;
    renderCard(null);
  }

  function updatePublicModeBanner() {
    const pubBanner = document.getElementById("publicModeBanner");
    if (!pubBanner) return;
    if (personalKey) {
      pubBanner.style.display = "none";
      return;
    }
    const active = getActiveMemberObj();
    const isHouseholdMember = active && (active.role === "child" || active.role === "parent");
    const span = pubBanner.querySelector("span");
    const btn = document.getElementById("publicModeUnlockBtn");
    pubBanner.style.display = "flex";
    const daily = familyDailyModeEnabled && isHouseholdMember && !privacyLocked && !publicOnly;
    personalLock.textContent = daily ? "🔓" : "🔒";
    personalLock.title = daily ? "开启安全锁，保护此成员的私人对话" : "解锁个人对话";
    personalLock.setAttribute("aria-label", personalLock.title);
    if (daily) {
      pubBanner.style.background = "rgba(86,214,158,0.12)";
      pubBanner.style.borderColor = "rgba(86,214,158,0.35)";
      if (span) span.textContent = `🏠 家庭日常模式（${active.display_name}）· 免锁聊天，点击 🔓 保护私人对话`;
      if (btn) btn.textContent = "验证查看历史";
    } else {
      pubBanner.style.background = "rgba(255,196,87,0.14)";
      pubBanner.style.borderColor = "rgba(255,196,87,0.35)";
      if (span) span.textContent = privacyLocked ? "🔒 安全锁已开启 · 仅公开聊天" : "🔒 公开基础模式（无个人记忆、工具与电脑节点权限）";
      if (btn) btn.textContent = "点此解锁";
    }
  }

  personalLock.addEventListener("click", () => {
    const member = getActiveMemberObj();
    if (personalKey || (familyDailyModeEnabled && !privacyLocked && !publicOnly && ["child", "parent"].includes(member?.role))) {
      stopPlayback();
      closeOperations?.();
      broadcasts?.reset();
      clearPersonalAccess();
      sendJson({ type: "lock_member", member_id: activeMemberId });
      return;
    }
    showPersonalDialog();
  });
  document.getElementById("publicModeUnlockBtn")?.addEventListener("click", showPersonalDialog);
  function showPersonalDialog() {
    resumeDaily.checked = false;
    document.getElementById("resumeDailyLabel").hidden = !privacyLocked || !familyDailyModeEnabled;
    document.getElementById("personalTarget").textContent = "当前成员为 " + (getActiveMemberObj()?.display_name || activeMemberId);
    personalCode.value = "";
    personalDialog.showModal();
    personalCode.focus();
  }
  document.getElementById("personalCancel").addEventListener("click", () => personalDialog.close());
  personalDialog.addEventListener("close", () => { personalCode.value = ""; });
  document.getElementById("personalForm").addEventListener("submit", (event) => {
    event.preventDefault();
    sendJson({ type: "unlock_member", member_id: activeMemberId, passcode: personalCode.value, resume_daily: resumeDaily.checked });
    personalCode.value = "";
    personalDialog.close();
  });

  let advancedUnlockTimer = null;
  const textForm = document.getElementById("textForm");
  const textInput = document.getElementById("textInput");
  const metaLine = document.getElementById("metaLine");
  const meterLine = document.getElementById("meterLine");
  const onkyoLine = document.getElementById("onkyoLine");
  const gatewayLine = document.getElementById("gatewayLine");
  const linglianAvatarImg = document.getElementById("linglianAvatar");
  const avatarRig = document.getElementById("avatarRig");
  const avatarBlinkGroup = document.getElementById("avatarBlinkGroup");
  const avatarMouthGroup = document.getElementById("avatarMouthGroup");
  const avatarFxOverlay = document.getElementById("avatarFxOverlay");
  const avatarHalo = document.getElementById("avatarHalo");

  // Phase 1: Visually calibrated per-avatar blink coordinates (viewBox 0..100) + local eyelid tone
  const AVATAR_EYE_RIGS = {
    xiaoshu:  { lx: 45.8, ly: 45.5, lrx: 4.0, lry: 5.4, rx: 66.2, ry: 45.5, rrx: 4.0, rry: 5.4, lid: "#d8c5f0", lash: "#4a2c59" },
    linglian: { lx: 45.8, ly: 45.5, lrx: 4.0, lry: 5.4, rx: 66.2, ry: 45.5, rrx: 4.0, rry: 5.4, lid: "#d8c5f0", lash: "#4a2c59" },
    dengdou:  { lx: 36.5, ly: 48.5, lrx: 6.4, lry: 5.8, rx: 63.0, ry: 43.0, rrx: 5.8, rry: 5.6, lid: "#f6ce71", lash: "#523a16" },
    paotuan:  { lx: 37.5, ly: 46.5, lrx: 6.8, lry: 5.4, rx: 66.2, ry: 46.0, rrx: 6.4, rry: 5.2, lid: "#f7b2a6", lash: "#592b3a" },
    yuya:     { lx: 41.2, ly: 52.7, lrx: 3.8, lry: 3.6, rx: 58.8, ry: 51.4, rrx: 3.8, rry: 3.6, lid: "#f0eee0", lash: "#4d3522" },
    xinghe:   { lx: 45.5, ly: 31.2, lrx: 2.5, lry: 2.4, rx: 55.0, ry: 30.2, rrx: 2.5, rry: 2.4, lid: "#2e8f89", lash: "#0b2e33" },
    yunshu:   { lx: 48.5, ly: 37.5, lrx: 4.6, lry: 4.6, rx: 65.5, ry: 35.8, rrx: 4.3, rry: 4.5, lid: "#ede2ce", lash: "#4b3621" },
    xinghang: { lx: 36.2, ly: 39.5, lrx: 3.9, lry: 3.8, rx: 51.0, ry: 42.0, rrx: 4.3, rry: 3.9, lid: "#f5ebe0", lash: "#2b3048" },
    longya:   { lx: 45.5, ly: 32.0, lrx: 4.9, lry: 4.9, rx: 63.8, ry: 29.8, rrx: 3.6, rry: 4.3, lid: "#b6c96c", lash: "#3a451a" },
    qinyun:   { lx: 40.4, ly: 39.5, lrx: 3.0, lry: 3.2, rx: 53.1, ry: 36.8, rrx: 3.2, rry: 3.2, lid: "#f2e5cb", lash: "#384b44" },
    jixin:    { lx: 43.5, ly: 42.2, lrx: 2.8, lry: 3.0, rx: 56.5, ry: 42.2, rrx: 2.8, rry: 3.0, lid: "#2e5c3e", lash: "#152b1e" },
    helv:     { lx: 42.6, ly: 46.3, lrx: 3.6, lry: 4.6, rx: 64.1, ry: 45.5, rrx: 3.6, rry: 4.8, lid: "#a8ccb0", lash: "#2c4635" },
    yesui:    { lx: 39.6, ly: 45.9, lrx: 4.0, lry: 5.8, rx: 61.1, ry: 44.3, rrx: 3.8, rry: 5.4, lid: "#7372be", lash: "#241d4a" },
    mianer:   { lx: 43.0, ly: 44.5, lrx: 4.6, lry: 3.6, rx: 67.2, ry: 40.4, rrx: 4.4, rry: 3.6, lid: "#fce8c9", lash: "#5e4328" },
    lurong:   { lx: 37.3, ly: 45.7, lrx: 4.6, lry: 3.6, rx: 60.7, ry: 42.4, rrx: 4.4, rry: 3.6, lid: "#d1e4df", lash: "#29464d" },
    taoqiu:   { lx: 36.1, ly: 46.5, lrx: 4.6, lry: 3.8, rx: 61.1, ry: 43.0, rrx: 4.4, rry: 3.8, lid: "#fbd1a4", lash: "#5e3622" },
  };
  let blinkTimerId = null;

  // Phase 2: Avatar-specific signature ambient micro-motion layer
  function renderAvatarSignatureFx(avatarId) {
    if (!avatarFxOverlay) return;
    if (avatarRig) avatarRig.dataset.avatarId = avatarId || "";
    const fxMap = {
      yuya: `
        <g class="fx-dew"><circle cx="67" cy="14" r="3.2" fill="#fde047" opacity="0.55"/><path d="M67 9 L68.2 12.8 L72 14 L68.2 15.2 L67 19 L65.8 15.2 L62 14 L65.8 12.8 Z" fill="#fef9c3"/></g>
        <circle class="fx-mote" cx="22" cy="34" r="1.8" fill="#6ee7b7"/>
        <circle class="fx-mote d2" cx="80" cy="48" r="1.5" fill="#a7f3d0"/>
        <circle class="fx-mote d3" cx="26" cy="72" r="1.3" fill="#fde68a"/>`,
      feiya: `
        <g class="fx-dew"><circle cx="84" cy="13" r="3" fill="#fde047" opacity="0.5"/><path d="M84 9 L85 12 L88 13 L85 14 L84 17 L83 14 L80 13 L83 12 Z" fill="#fef9c3"/></g>
        <circle class="fx-mote" cx="18" cy="40" r="1.8" fill="#6ee7b7"/>
        <circle class="fx-mote d2" cx="80" cy="68" r="1.5" fill="#86efac"/>`,
      xinghe: `
        <g class="fx-orbit"><ellipse cx="50" cy="52" rx="41" ry="18" transform="rotate(-18 50 52)" fill="none" stroke="#6ee7b7" stroke-opacity="0.34" stroke-width="0.9" stroke-dasharray="3 5"/><circle cx="88" cy="40" r="1.9" fill="#fde68a"/></g>
        <g class="fx-orbit-rev"><circle cx="14" cy="60" r="1.4" fill="#38bdf8" opacity="0.85"/></g>
        <circle class="fx-mote" cx="24" cy="24" r="1.5" fill="#fef08a"/>
        <circle class="fx-mote d2" cx="78" cy="26" r="1.3" fill="#67e8f9"/>`,
      yesui: `
        <g class="fx-orbit"><circle cx="50" cy="50" r="42" fill="none" stroke="#c4b5fd" stroke-opacity="0.32" stroke-width="0.9" stroke-dasharray="2 6"/><circle cx="50" cy="8" r="1.8" fill="#fde68a"/></g>
        <circle class="fx-mote" cx="20" cy="28" r="1.5" fill="#fde68a"/>
        <circle class="fx-mote d2" cx="82" cy="64" r="1.4" fill="#c4b5fd"/>`,
      jixin: `
        <circle class="fx-heart" cx="50" cy="60" r="11" fill="#fbbf24" opacity="0.35"/>
        <g class="fx-gear"><circle cx="16" cy="48" r="8" fill="none" stroke="#f59e0b" stroke-opacity="0.52" stroke-width="1.3" stroke-dasharray="2.4 2.2"/></g>
        <g class="fx-gear-rev"><circle cx="84" cy="48" r="8" fill="none" stroke="#fbbf24" stroke-opacity="0.52" stroke-width="1.3" stroke-dasharray="2.4 2.2"/></g>
        <circle class="fx-mote d2" cx="50" cy="14" r="1.6" fill="#6ee7b7"/>`,
      xinghang: `
        <g class="fx-orbit"><ellipse cx="50" cy="42" rx="38" ry="15" transform="rotate(-14 50 42)" fill="none" stroke="#93c5fd" stroke-opacity="0.38" stroke-width="1" stroke-dasharray="4 4"/><circle cx="87" cy="34" r="2.2" fill="#fde047"/></g>
        <circle class="fx-mote" cx="20" cy="20" r="1.5" fill="#fef08a"/>
        <circle class="fx-mote d3" cx="82" cy="68" r="1.5" fill="#93c5fd"/>`,
      chayun: `
        <path class="fx-steam" d="M44 58 Q41 51 45 45" stroke="#fde68a" stroke-width="1.4"/>
        <path class="fx-steam d2" d="M50 56 Q53 49 49 43" stroke="#fef3c7" stroke-width="1.5"/>
        <path class="fx-steam d3" d="M56 58 Q59 51 55 45" stroke="#fde68a" stroke-width="1.3"/>
        <circle class="fx-heart" cx="50" cy="63" r="8.5" fill="#f59e0b" opacity="0.28"/>`,
      qinyun: `
        <path class="fx-mote" d="M22 36 Q26 32 28 36 Q24 40 22 36 Z" fill="#5eead4" opacity="0.75"/>
        <path class="fx-mote d2" d="M78 30 Q82 26 84 30 Q80 34 78 30 Z" fill="#99f6e4" opacity="0.75"/>
        <circle class="fx-mote d3" cx="76" cy="66" r="1.6" fill="#fef9c3"/>`,
      helv: `
        <path class="fx-mote" d="M20 34 Q24 30 26 34 Q22 38 20 34 Z" fill="#6ee7b7" opacity="0.75"/>
        <path class="fx-mote d2" d="M80 42 Q84 38 86 42 Q82 46 80 42 Z" fill="#a7f3d0" opacity="0.75"/>`,
      yunshu: `
        <path class="fx-mote" d="M22 24 Q26 19 29 24 Q25 27 22 24 Z" fill="#fbbf24" opacity="0.82"/>
        <circle class="fx-mote d2" cx="80" cy="34" r="1.6" fill="#93c5fd"/>
        <circle class="fx-mote d3" cx="24" cy="64" r="1.4" fill="#fde68a"/>`,
      longya: `
        <path class="fx-mote" d="M18 32 Q22 27 25 32 Q21 35 18 32 Z" fill="#a3e635" opacity="0.8"/>
        <circle class="fx-mote d2" cx="82" cy="36" r="1.8" fill="#fde047"/>
        <circle class="fx-mote d3" cx="78" cy="70" r="1.5" fill="#86efac"/>`,
      paotuan: `
        <circle class="fx-bubble" cx="22" cy="36" r="2.8" fill="none" stroke="#f9a8d4" stroke-width="1.1"/>
        <circle class="fx-bubble d2" cx="82" cy="32" r="2.2" fill="none" stroke="#bae6fd" stroke-width="1.1"/>
        <circle class="fx-bubble d3" cx="78" cy="62" r="1.8" fill="none" stroke="#fbcfe8" stroke-width="1"/>`,
      dengdou: `
        <circle class="fx-dew" cx="84" cy="24" r="5" fill="#fde047" opacity="0.45"/>
        <circle class="fx-mote" cx="20" cy="34" r="1.8" fill="#fcd34d"/>
        <circle class="fx-mote d2" cx="78" cy="68" r="1.6" fill="#fef08a"/>`,
      lurong: `
        <circle class="fx-bubble" cx="22" cy="32" r="2.4" fill="none" stroke="#7dd3fc" stroke-width="1.1"/>
        <circle class="fx-bubble d2" cx="80" cy="40" r="2.0" fill="none" stroke="#bae6fd" stroke-width="1.1"/>`,
      linglian: `
        <circle class="fx-mote" cx="22" cy="28" r="1.6" fill="#e9d5ff"/>
        <circle class="fx-mote d2" cx="80" cy="32" r="1.8" fill="#fef08a"/>
        <circle class="fx-mote d3" cx="76" cy="66" r="1.4" fill="#ddd6fe"/>`,
      xiaoshu: `
        <circle class="fx-mote" cx="22" cy="28" r="1.6" fill="#e9d5ff"/>
        <circle class="fx-mote d2" cx="80" cy="32" r="1.8" fill="#fef08a"/>
        <circle class="fx-mote d3" cx="76" cy="66" r="1.4" fill="#ddd6fe"/>`,
    };
    avatarFxOverlay.innerHTML = fxMap[avatarId] || "";
  }

  function renderAvatarBlinkRig(avatarId) {
    if (!avatarBlinkGroup) return;
    const rig = AVATAR_EYE_RIGS[avatarId];
    if (!rig) {
      avatarBlinkGroup.innerHTML = "";
      return;
    }
    const mkEye = (cx, cy, rx, ry) => (
      `<ellipse class="eye-lid" cx="${cx}" cy="${cy}" rx="${rx}" ry="${ry}" fill="${rig.lid}"/>` +
      `<path class="eye-lash" d="M ${(cx - rx * 0.72).toFixed(1)} ${(cy + ry * 0.12).toFixed(1)} Q ${cx} ${(cy + ry * 0.55).toFixed(1)} ${(cx + rx * 0.72).toFixed(1)} ${(cy + ry * 0.12).toFixed(1)}" stroke="${rig.lash}" stroke-width="1.15"/>`
    );
    avatarBlinkGroup.innerHTML = mkEye(rig.lx, rig.ly, rig.lrx, rig.lry) + mkEye(rig.rx, rig.ry, rig.rrx, rig.rry);
  }

  // Per-avatar mouth rigs calibrated to the painted mouth on each 512px sprite.
  // Coordinates are SVG viewBox 0..100. Happy/curious sprites move the mouth, so each
  // speaking expression keeps its own center. Hair-covered faces have no painted mouth;
  // those rigs sit on the facial midline below the eyes.
  const AVATAR_MOUTH_RIGS = {
    linglian: {
      idle:    { mx: 56.0, my: 53.2, rx: 2.2, ry: 1.2, fill: "#4a2c59", tongue: "#7a5088" },
      happy:   { mx: 49.2, my: 53.6, rx: 2.2, ry: 1.2, fill: "#4a2c59", tongue: "#7a5088" },
      curious: { mx: 51.6, my: 53.0, rx: 2.2, ry: 1.2, fill: "#4a2c59", tongue: "#7a5088" },
    },
    dengdou: {
      idle:    { mx: 52.3, my: 54.4, rx: 5.5, ry: 6.3, fill: "#952604", tongue: "#fa8e6d" },
      happy:   { mx: 58.8, my: 54.6, rx: 5.1, ry: 5.7, fill: "#982802", tongue: "#f78463" },
      curious: { mx: 57.7, my: 54.9, rx: 1.8, ry: 2.2, fill: "#a73a0d", tongue: "#f2835c" },
    },
    paotuan: {
      idle:    { mx: 53.4, my: 54.9, rx: 3.4, ry: 4.7, fill: "#b13417", tongue: "#fa8a7b" },
      happy:   { mx: 56.1, my: 52.5, rx: 5.5, ry: 5.1, fill: "#a2321b", tongue: "#f67d6c" },
      curious: { mx: 56.5, my: 53.4, rx: 1.8, ry: 2.3, fill: "#983113", tongue: "#f07c6a" },
    },
    feiya: {
      idle:    { mx: 44.9, my: 58.2, rx: 4.7, ry: 6.1, fill: "#b52e0b", tongue: "#fb9b81" },
      happy:   { mx: 41.0, my: 59.3, rx: 5.5, ry: 6.4, fill: "#a02b0d", tongue: "#f88f75" },
      curious: { mx: 41.2, my: 58.4, rx: 1.6, ry: 2.0, fill: "#9f320c", tongue: "#f38367" },
    },
    mianer: {
      idle:    { mx: 58.1, my: 52.2, rx: 5.0, ry: 5.1, fill: "#a72e20", tongue: "#fb8b78" },
      happy:   { mx: 56.6, my: 49.5, rx: 5.1, ry: 5.0, fill: "#a52c1d", tongue: "#f88474" },
      curious: { mx: 55.6, my: 47.5, rx: 1.3, ry: 1.6, fill: "#a73d29", tongue: "#eb7e6c" },
    },
    lurong: {
      idle:    { mx: 51.2, my: 52.8, rx: 4.8, ry: 5.2, fill: "#932a22", tongue: "#fa8577" },
      happy:   { mx: 52.5, my: 54.8, rx: 4.9, ry: 5.2, fill: "#912720", tongue: "#f97e72" },
      curious: { mx: 55.3, my: 54.3, rx: 1.8, ry: 2.4, fill: "#7b281b", tongue: "#e98173" },
    },
    taoqiu: {
      idle:    { mx: 50.8, my: 53.8, rx: 5.1, ry: 5.6, fill: "#a32c20", tongue: "#fb8272" },
      happy:   { mx: 57.6, my: 52.2, rx: 5.7, ry: 5.3, fill: "#8b281b", tongue: "#f07b68" },
      curious: { mx: 59.7, my: 54.8, rx: 2.1, ry: 3.2, fill: "#882517", tongue: "#e97763" },
    },
    helv: {
      idle:    { mx: 53.4, my: 54.0, rx: 2.2, ry: 1.2, fill: "#2c4635", tongue: "#5d8a70" },
      happy:   { mx: 53.0, my: 52.1, rx: 3.0, ry: 1.1, fill: "#3d220b", tongue: "#8a5a32" },
      curious: { mx: 53.8, my: 53.8, rx: 2.2, ry: 1.2, fill: "#2c4635", tongue: "#5d8a70" },
    },
    yesui: {
      idle:    { mx: 50.7, my: 53.4, rx: 2.2, ry: 1.2, fill: "#241d4a", tongue: "#4a4580" },
      happy:   { mx: 51.0, my: 52.8, rx: 2.2, ry: 1.2, fill: "#241d4a", tongue: "#4a4580" },
      curious: { mx: 49.4, my: 53.2, rx: 2.2, ry: 1.2, fill: "#241d4a", tongue: "#4a4580" },
    },
    yunshu: {
      idle:    { mx: 58.6, my: 42.9, rx: 2.4, ry: 1.0, fill: "#633106", tongue: "#c6810f" },
      happy:   { mx: 58.6, my: 44.0, rx: 2.7, ry: 2.0, fill: "#451503", tongue: "#c27641" },
      curious: { mx: 57.5, my: 42.9, rx: 2.2, ry: 1.1, fill: "#2a0700", tongue: "#c27d0b" },
    },
    xinghang: {
      idle:    { mx: 42.8, my: 45.7, rx: 1.7, ry: 1.3, fill: "#6e3024", tongue: "#e69d83" },
      happy:   { mx: 43.3, my: 45.5, rx: 1.9, ry: 1.4, fill: "#6e3024", tongue: "#e89f82" },
      curious: { mx: 42.6, my: 44.6, rx: 0.9, ry: 0.9, fill: "#96462f", tongue: "#d7856a" },
    },
    qinyun: {
      idle:    { mx: 46.2, my: 42.4, rx: 1.3, ry: 0.6, fill: "#8a5a3a", tongue: "#e8c8a8" },
      happy:   { mx: 46.8, my: 42.3, rx: 1.7, ry: 1.1, fill: "#975931", tongue: "#eacbb0" },
      curious: { mx: 46.5, my: 42.4, rx: 0.7, ry: 0.6, fill: "#906443", tongue: "#e2996d" },
    },
    jixin: {
      idle:    { mx: 56.5, my: 48.7, rx: 2.0, ry: 0.6, fill: "#2a1d0c", tongue: "#c5bf61" },
      happy:   { mx: 58.0, my: 47.4, rx: 2.0, ry: 1.4, fill: "#6a2502", tongue: "#ddb740" },
      curious: { mx: 58.5, my: 45.7, rx: 0.9, ry: 0.6, fill: "#1a1408", tongue: "#8a7a40" },
    },
    yuya: {
      idle:    { mx: 50.1, my: 57.0, rx: 2.6, ry: 0.7, fill: "#7a4038", tongue: "#f0c8b8" },
      happy:   { mx: 51.3, my: 57.5, rx: 2.3, ry: 1.5, fill: "#953625", tongue: "#ee917a" },
      curious: { mx: 53.2, my: 57.2, rx: 0.8, ry: 0.8, fill: "#76200e", tongue: "#ee987d" },
    },
    xinghe: {
      idle:    { mx: 50.4, my: 34.3, rx: 1.6, ry: 0.6, fill: "#2a4a40", tongue: "#6d9a88" },
      happy:   { mx: 50.3, my: 34.4, rx: 1.7, ry: 0.7, fill: "#642a1a", tongue: "#a5c19e" },
      curious: { mx: 50.6, my: 33.6, rx: 1.6, ry: 0.5, fill: "#2a4038", tongue: "#6d9a88" },
    },
    longya: {
      idle:    { mx: 54.6, my: 43.7, rx: 7.2, ry: 3.5, fill: "#1c0301", tongue: "#c78756" },
      happy:   { mx: 54.6, my: 40.1, rx: 7.5, ry: 4.4, fill: "#130201", tongue: "#c46739" },
      curious: { mx: 54.6, my: 42.6, rx: 5.8, ry: 2.0, fill: "#310c03", tongue: "#bc6a38" },
    },
    chayun: {
      idle:    { mx: 49.3, my: 45.7, rx: 2.3, ry: 0.7, fill: "#6b3a1e", tongue: "#f3d2a8" },
      happy:   { mx: 49.5, my: 44.5, rx: 2.4, ry: 1.8, fill: "#b55125", tongue: "#f3966b" },
      curious: { mx: 52.3, my: 44.3, rx: 0.8, ry: 0.8, fill: "#4e1c00", tongue: "#db8550" },
    },
  };

  function renderAvatarMouthRig(avatarId, exprKey) {
    if (!avatarMouthGroup) return;
    const spriteId = avatarId === "xiaoshu" ? "linglian" : avatarId;
    const pack = AVATAR_MOUTH_RIGS[spriteId];
    if (!pack) {
      avatarMouthGroup.innerHTML = "";
      return;
    }
    const key = (exprKey === "happy" || exprKey === "curious") ? exprKey : "idle";
    const m = pack[key] || pack.idle;
    const mx = m.mx.toFixed(1);
    const my = m.my.toFixed(1);
    const rx = m.rx.toFixed(1);
    const ry = m.ry.toFixed(1);
    const ty = (m.my + m.ry * 0.35).toFixed(1);
    const trx = (m.rx * 0.62).toFixed(1);
    const try_ = (m.ry * 0.48).toFixed(1);
    avatarMouthGroup.innerHTML =
      `<g class="mouth-shape">` +
      `<ellipse cx="${mx}" cy="${my}" rx="${rx}" ry="${ry}" fill="${m.fill}" opacity="0.9"/>` +
      `<ellipse cx="${mx}" cy="${ty}" rx="${trx}" ry="${try_}" fill="${m.tongue}" opacity="0.72"/>` +
      `</g>`;
  }

  function scheduleNextBlink() {
    if (blinkTimerId) clearTimeout(blinkTimerId);
    const delay = 2800 + Math.random() * 3400;
    blinkTimerId = setTimeout(() => {
      if (avatarRig && avatarBlinkGroup && avatarBlinkGroup.childNodes.length > 0 && document.body.dataset.state !== "stopped") {
        avatarRig.classList.add("is-blinking");
        setTimeout(() => {
          avatarRig.classList.remove("is-blinking");
          // 20% chance of a natural double-blink
          if (Math.random() < 0.2) {
            setTimeout(() => {
              avatarRig.classList.add("is-blinking");
              setTimeout(() => avatarRig.classList.remove("is-blinking"), 135);
            }, 140);
          }
        }, 155);
      }
      scheduleNextBlink();
    }, delay);
  }
  scheduleNextBlink();
  const memberSelect = document.getElementById("memberSelect");
  const memberPill = memberSelect ? memberSelect.closest(".member-pill") : null;
  const vpToast = document.getElementById("vpToast");
  const historyStatsLine = document.getElementById("historyStatsLine");
  const viewHistoryBtn = document.getElementById("viewHistoryBtn");
  const clearMemberHistoryBtn = document.getElementById("clearMemberHistoryBtn");
  const clearAllHistoryBtn = document.getElementById("clearAllHistoryBtn");
  const historyList = document.getElementById("historyList");
  const memberAddForm = document.getElementById("memberAddForm");
  const newMemberName = document.getElementById("newMemberName");
  const newMemberRole = document.getElementById("newMemberRole");
  const voiceprintMemberSelect = document.getElementById("voiceprintMemberSelect");
  const voiceprintStatusLine = document.getElementById("voiceprintStatusLine");
  const enrollVoiceprintBtn = document.getElementById("enrollVoiceprintBtn");
  const clearMemberVpBtn = document.getElementById("clearMemberVpBtn");
  const clearAllVpBtn = document.getElementById("clearAllVpBtn");
  const parentWorkspaceBox = document.getElementById("parentWorkspaceBox");
  const parentWorkspaceGuardLine = document.getElementById("parentWorkspaceGuardLine");
  const refreshNodeTasksBtn = document.getElementById("refreshNodeTasksBtn");
  const nodeTasksList = document.getElementById("nodeTasksList");
  let nodeTasksMember = null;
  let nodeTasksVersion = 0;
  const agentPolicyEditor = document.getElementById("agentPolicyEditor");
  const policyAllowNodeTasksCheck = document.getElementById("policyAllowNodeTasksCheck");
  const policyReadPathsInput = document.getElementById("policyReadPathsInput");
  const policyWritePathsInput = document.getElementById("policyWritePathsInput");
  const saveAgentPolicyBtn = document.getElementById("saveAgentPolicyBtn");
  const agentPolicyStatusLine = document.getElementById("agentPolicyStatusLine");
  const memoryStatsLine = document.getElementById("memoryStatsLine");
  const viewMemoriesBtn = document.getElementById("viewMemoriesBtn");
  const memoriesList = document.getElementById("memoriesList");
  const memoryAddForm = document.getElementById("memoryAddForm");
  const newMemoryContent = document.getElementById("newMemoryContent");
  const newMemoryScope = document.getElementById("newMemoryScope");
  const proposalsBox = document.getElementById("proposalsBox");
  const proposalsList = document.getElementById("proposalsList");
  const runNightlyConsolidateBtn = document.getElementById("runNightlyConsolidateBtn");
  const nightlyConsolidateStatus = document.getElementById("nightlyConsolidateStatus");
  const visionToggleBtn = document.getElementById("visionToggleBtn");
  const visionPanel = document.getElementById("visionPanel");
  const visionPrivacyBadge = document.getElementById("visionPrivacyBadge");
  const cameraPreview = document.getElementById("cameraPreview");
  const snapFrameBtn = document.getElementById("snapFrameBtn");
  const photoFileInput = document.getElementById("photoFileInput");
  const closeCameraBtn = document.getElementById("closeCameraBtn");
  const visionHintLine = document.getElementById("visionHintLine");
  const pendingPhotoBar = document.getElementById("pendingPhotoBar");
  const pendingPhotoThumb = document.getElementById("pendingPhotoThumb");
  const pendingPhotoLabel = document.getElementById("pendingPhotoLabel");
  const askPhotoNowBtn = document.getElementById("askPhotoNowBtn");
  const clearPhotoBtn = document.getElementById("clearPhotoBtn");

  // Stage 2 on-demand camera & frame capture state (strictly off by default)
  let cameraStream = null;
  let cameraActive = false;
  let pendingVisionFrames = [];
  let speechStartFrame = null;
  let speechStartThumbPixels = null;

  let ws = null;
  let broadcasts;
  let reconnectTimer = null;
  let activeTurnId = 0;
  let playbackVolume = 0.9;
  let currentTtsSpeed = 1.02;
  let activeMemberId = localStorage.getItem("xiaoshu_member_id") || "child";
  const DEFAULT_AVATAR_PRESETS = [
    { id: "xiaoshu", label: "经典小树苗", emoji: "🌱" },
    { id: "sunflower", label: "暖阳向日葵", emoji: "🌻" },
    { id: "starcat", label: "星云小猫", emoji: "🐱" },
    { id: "owl", label: "书卷猫头鹰", emoji: "🦉" },
  ];
  let avatarPresets = DEFAULT_AVATAR_PRESETS;
  let currentAvatarId = "xiaoshu";
  try {
    const cachedAvatar = localStorage.getItem("xiaoshu_avatar_" + activeMemberId);
    if (cachedAvatar) currentAvatarId = cachedAvatar;
  } catch (_) {}
  let membersCache = [];
  let currentUiProfile = "parent_pro";
  let startingRecording = false;
  let recordingHoldMode = false;
  let holdPointerId = null;
  let selectedVoiceprintMemberId = activeMemberId;

  // Gapless Web Audio API playback engine (interruptible)
  let playbackCtx = null;
  let playbackGain = null;
  let playbackAnalyser = null;
  let playbackAnalyserBuf = null;
  let mouthMeterRafId = null;
  let mouthSmoothLevel = 0;
  let playbackGen = 0;
  let nextPlayTime = 0;
  let playing = false;
  let autoplayBlocked = false;
  let decodingInProgress = false;
  let currentDecodingItem = null;
  let pendingDecodeQueue = [];
  let decodedWaitQueue = [];
  const activeSources = new Map();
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
  // One lease per capture, including microphone permission and AudioContext startup.
  let micCaptureEpoch = 0;
  let recording = false;
  let pcmChunks = [];
  let inputSampleRate = 48000;
  let speechDetected = false;
  let silenceMs = 0;
  let recordMs = 0;

  const SILENCE_THRESHOLD = 0.016;
  const SILENCE_LIMIT_MS = 1150;
  let currentMaxRecordMs = 20000;
  const DEPTH_SLIDER_VALUES = ["fast", "balanced", "deep"];
  const DEPTH_SLIDER_LABELS = { fast: "极速简答", balanced: "智能均衡", deep: "深度知识推理" };
  const OUTPUT_LENGTH_VALUES = ["auto", "quick", "200", "400"];
  const OUTPUT_LENGTH_LABELS = { auto: "自动", quick: "快速回复", "200": "200字", "400": "400字" };

  const STATE_TEXT = {
    idle: "点下面按钮和我说话吧！",
    listening: "小树正在认真听你说…",
    thinking: "小树正在动脑筋想一想…",
    speaking: "小树正在回答（点我可打断）",
    stopped: "已停下来啦，想聊时再点说话！",
  };

  const UI_PROFILE_LABELS = {
    parent_pro: "专业工作台",
    child_easy: "儿童一键模式",
    hold_to_talk: "按住说话模式",
  };

  let vpToastTimer = null;
  function showVoiceprintToast(text) {
    if (!vpToast) return;
    vpToast.textContent = text;
    vpToast.classList.remove("hidden");
    if (memberPill) memberPill.classList.add("vp-matched");
    if (vpToastTimer) clearTimeout(vpToastTimer);
    vpToastTimer = setTimeout(() => {
      vpToast.classList.add("hidden");
      if (memberPill) memberPill.classList.remove("vp-matched");
      vpToastTimer = null;
    }, 4500);
  }

  function idleTextForProfile(profile) {
    if (profile === "child_easy") return "点大按钮跟我说话，或者拍张照给我看吧！";
    if (profile === "hold_to_talk") return "按住下方绿色按钮说话，松开就发送";
    return STATE_TEXT.idle;
  }

  const STAGE_DEFAULT_TEXT = {
    hearing: "🎧 正在认真听清你说的话…",
    routing: "🌱 小树正在动脑筋想一想…",
    searching: "🔍 正在帮你查阅科普资料与视频…",
    deep_thinking: "🧠 深脑正在努力思考…",
    organizing: "📝 正在整理答案并准备朗读…",
  };

  const THINKING_MOTION_KEY = "xiaoshu_thinking_motion";
  let thinkingStartedAt = 0;
  let thinkingTicker = null;
  let currentThinkingStage = "";
  let currentThinkingBackend = "";

  function applyThinkingMotionPreset(mode, persist = false) {
    const valid = mode === "gentle" || mode === "minimal" ? mode : "vivid";
    document.body.dataset.thinkingMotion = valid;
    if (thinkingMotionSelect && thinkingMotionSelect.value !== valid) {
      thinkingMotionSelect.value = valid;
    }
    if (persist) {
      try {
        localStorage.setItem(THINKING_MOTION_KEY, valid);
      } catch (_e) {}
    }
  }

  function updateStageMetaDisplay() {
    if (!stageMeta) return;
    if (document.body.dataset.state !== "thinking") {
      stageMeta.classList.add("hidden");
      stageMeta.textContent = "";
      return;
    }
    const elapsedSec = thinkingStartedAt ? Math.max(0, Math.floor((Date.now() - thinkingStartedAt) / 1000)) : 0;
    const motion = document.body.dataset.thinkingMotion || "vivid";
    if (motion === "minimal" && elapsedSec < 2) {
      stageMeta.classList.add("hidden");
      return;
    }
    let hint = "推理进行中";
    if (currentThinkingStage === "hearing") {
      hint = "语音识别中";
    } else if (currentThinkingStage === "searching") {
      hint = "检索资料与视频中";
    } else if (currentThinkingStage === "organizing") {
      hint = "马上开口回答";
    } else if (currentThinkingStage === "deep_thinking") {
      if (elapsedSec >= 12) {
        hint = "问题很有深度，马上就好";
      } else if (elapsedSec >= 5) {
        hint = "正在认真组织答案";
      } else {
        hint = currentThinkingBackend === "local_qwen4" ? "本地深脑计算中" : "深度推理进行中";
      }
    }
    stageMeta.textContent = elapsedSec > 0 ? `${hint} · ${elapsedSec}s` : `${hint}…`;
    stageMeta.classList.remove("hidden");
  }

  function startThinkingTicker() {
    if (!thinkingStartedAt) {
      thinkingStartedAt = Date.now();
    }
    updateStageMetaDisplay();
    if (!thinkingTicker) {
      thinkingTicker = setInterval(updateStageMetaDisplay, 1000);
    }
  }

  function stopThinkingTicker() {
    if (thinkingTicker) {
      clearInterval(thinkingTicker);
      thinkingTicker = null;
    }
    thinkingStartedAt = 0;
    currentThinkingStage = "";
    currentThinkingBackend = "";
    if (stageMeta) {
      stageMeta.classList.add("hidden");
      stageMeta.textContent = "";
    }
  }

  // Phase 3: State- & emotion-driven multi-expression sprite switching + zero-flicker preloading
  const preloadedExprUrls = new Set();
  let currentExprKey = "idle";

  function preloadAvatarExpressions(preset) {
    if (!preset || !preset.expressions) return;
    Object.values(preset.expressions).forEach((url) => {
      if (url && !preloadedExprUrls.has(url)) {
        preloadedExprUrls.add(url);
        const img = new Image();
        img.src = url;
      }
    });
  }

  function resolveAvatarExpressionKey(state, emotion) {
    if (state === "thinking") return "thinking";
    if (state === "listening" || emotion === "curious") return "curious";
    if (state === "speaking") {
      if (emotion === "calm" || emotion === "gentle") return "idle";
      return "happy";
    }
    return "idle";
  }

  function syncAvatarExpressionSprite(state, emotion) {
    if (!linglianAvatarImg) return;
    let preset = avatarPresets.find((p) => p.id === currentAvatarId);
    // Default "xiaoshu" renders linglian's sprite, so share linglian's expression pack seamlessly.
    if (preset && preset.id === "xiaoshu" && !preset.image_url) {
      const linglian = avatarPresets.find((p) => p.id === "linglian");
      if (linglian && linglian.image_url) preset = linglian;
    }
    if (!preset || !preset.image_url) {
      currentExprKey = "idle";
      if (avatarBlinkGroup) avatarBlinkGroup.style.display = "";
      renderAvatarMouthRig(currentAvatarId, "idle");
      return;
    }
    const exprs = preset.expressions || {};
    const wanted = resolveAvatarExpressionKey(state || document.body.dataset.state || "idle", emotion || document.body.dataset.emotion || "happy");
    const targetUrl = (wanted !== "idle" && exprs[wanted]) ? exprs[wanted] : preset.image_url;
    const effectiveKey = (wanted !== "idle" && exprs[wanted]) ? wanted : "idle";

    if (linglianAvatarImg.getAttribute("src") !== targetUrl) {
      linglianAvatarImg.src = targetUrl;
      if (avatarRig && effectiveKey !== currentExprKey) {
        avatarRig.classList.remove("expr-swap");
        void avatarRig.offsetWidth;
        avatarRig.classList.add("expr-swap");
      }
    }
    currentExprKey = effectiveKey;
    // Pause idle eyelid blink overlay whenever showing an alternate expression sprite (eye geometry differs)
    if (avatarBlinkGroup) {
      avatarBlinkGroup.style.display = (effectiveKey === "idle") ? "" : "none";
    }
    renderAvatarMouthRig(currentAvatarId, effectiveKey);
  }

  function setVisualState(state, emotion = "happy", opts = null) {
    const prevState = document.body.dataset.state || "";
    document.body.dataset.state = state;
    document.body.dataset.emotion = emotion || "happy";
    syncAvatarExpressionSprite(state, emotion);
    if (state === "thinking") {
      const stage = (opts && opts.stage) || currentThinkingStage || "routing";
      const backend = (opts && opts.backend) || (stage === currentThinkingStage ? currentThinkingBackend : "");
      const stageLabel = (opts && opts.stageLabel) || "";
      currentThinkingStage = stage;
      currentThinkingBackend = backend;
      document.body.dataset.stage = stage;
      document.body.dataset.backend = backend;
      if (prevState !== "thinking") {
        thinkingStartedAt = Date.now();
      }
      stateLabel.textContent = stageLabel || STAGE_DEFAULT_TEXT[stage] || STATE_TEXT.thinking;
      startThinkingTicker();
    } else {
      delete document.body.dataset.stage;
      delete document.body.dataset.backend;
      stopThinkingTicker();
      if (vuFill && state !== "listening") {
        vuFill.style.width = "0%";
      }
      stateLabel.textContent = state === "idle" ? idleTextForProfile(currentUiProfile) : (STATE_TEXT[state] || STATE_TEXT.idle);
    }
  }

  const CARD_KIND_ICON = {
    summary: "✨ ",
    vision: "🔍 ",
    steps: "🪜 ",
    quiz: "🎯 ",
    safety: "🛡️ ",
  };

  let liveTurnArchived = true;
  let lastHydratedMemberId = "";
  let liveTurnMeta = { dbTurnId: 0, userText: "", botText: "", rating: 0 };
  let configTargetMemberId = "";

  const REGEN_MODEL_OPTIONS = [
    ["", "自动模型"],
    ["local_qwen4", "本地 Qwen4"],
    ["codex_exec", "Codex/GPT"],
    ["freehand_cli", "Freehand CLI"],
    ["cursor_cli", "Cursor CLI"],
    ["kilo_autofree", "Kilo Free"],
    ["grok_http", "Grok"],
  ];

  async function copyTextToClipboard(text, btn) {
    const clean = (text || "").trim();
    if (!clean) return;
    let ok = false;
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(clean);
        ok = true;
      }
    } catch (_) {}
    if (!ok) {
      try {
        const ta = document.createElement("textarea");
        ta.value = clean;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        ok = document.execCommand("copy");
        document.body.removeChild(ta);
      } catch (_) {}
    }
    if (btn) {
      const prev = btn.textContent;
      btn.textContent = ok ? "✅ 已复制" : "复制失败";
      setTimeout(() => { btn.textContent = prev; }, 1600);
    }
  }

  function replayAnswerVoice(text, emotion = "happy") {
    const clean = (text || "").trim();
    if (!clean) return;
    unlockPlaybackAudio();
    stopPlayback();
    sendJson({ type: "replay_tts", text: clean, emotion });
    if (stateLabel) stateLabel.textContent = "正在重播语音…";
  }

  async function rateTurnById(dbTurnId, nextRating, likeBtn, dislikeBtn) {
    const finalRating = nextRating;
    if (likeBtn) likeBtn.classList.toggle("is-active", finalRating === 1);
    if (dislikeBtn) dislikeBtn.classList.toggle("is-active-warn", finalRating === -1);
    if (dbTurnId > 0) {
      try {
        await privateFetch(`/api/household/turns/${encodeURIComponent(dbTurnId)}/feedback`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ rating: finalRating }),
        });
      } catch (_) {}
    }
    if (metaLine) {
      metaLine.textContent = finalRating === 1 ? "已点赞该回答 👍" : (finalRating === -1 ? "已标记该回答需改进 👎" : "已取消评价");
    }
  }

  function openQuickKeyboardWithText(prefill = "") {
    if (!quickKeyboardBar || !quickKeyboardInput) return;
    quickKeyboardBar.classList.remove("hidden");
    if (prefill) {
      quickKeyboardInput.value = prefill;
    }
    requestAnimationFrame(() => {
      quickKeyboardInput.focus();
      try {
        quickKeyboardInput.setSelectionRange(quickKeyboardInput.value.length, quickKeyboardInput.value.length);
      } catch (_) {}
    });
  }

  function triggerQuestionTurn(qText, { overrideBackend = "", deepMode = false } = {}) {
    const clean = (qText || "").trim();
    if (!clean) return;
    unlockPlaybackAudio();
    stopPlayback();
    const labelPrefix = deepMode ? "[深入解答] " : (overrideBackend ? `[重答:${overrideBackend}] ` : "");
    beginNewUserTurn(`${labelPrefix}${clean}`);
    liveTurnMeta.userText = clean;
    setVisualState("thinking", "curious");
    const payload = {
      type: "text_turn",
      text: deepMode ? `请针对这个问题给出更深入、结构更清晰、细节更扎实的详细解答：${clean}` : clean,
    };
    if (overrideBackend) payload.override_backend = overrideBackend;
    if (deepMode) {
      payload.force_deep = true;
      payload.override_depth = "deep";
      payload.override_output_length = "400";
    } else if (overrideBackend) {
      payload.force_deep = true;
    }
    sendJson(payload);
  }

  async function recallTurn(dbTurnId, wrapEl, isLive = false) {
    if (dbTurnId > 0) {
      try {
        await privateFetch(`/api/household/turns/${encodeURIComponent(dbTurnId)}`, { method: "DELETE" });
      } catch (_) {}
    }
    if (isLive) {
      stopPlayback();
      userBubble.classList.add("hidden");
      userBubble.textContent = "";
      if (liveUserActions) liveUserActions.classList.add("hidden");
      if (liveBotActions) liveBotActions.classList.add("hidden");
      botBubble.textContent = "已撤回上一条提问，想聊什么可以随时再问我哦。";
      renderCard(null);
      liveTurnArchived = true;
      liveTurnMeta = { dbTurnId: 0, userText: "", botText: "", rating: 0 };
    } else if (wrapEl && wrapEl.parentNode) {
      wrapEl.parentNode.removeChild(wrapEl);
    }
    if (metaLine) metaLine.textContent = "已撤回并删除该轮提问记录";
  }

  function formatShortTime(tsMs) {
    const d = new Date(tsMs || Date.now());
    const hh = String(d.getHours()).padStart(2, "0");
    const mm = String(d.getMinutes()).padStart(2, "0");
    return `${hh}:${mm}`;
  }

  function isFeedNearBottom() {
    if (!feedbackZone) return true;
    const gap = feedbackZone.scrollHeight - feedbackZone.scrollTop - feedbackZone.clientHeight;
    return gap < 72;
  }

  function updateScrollBottomBtn() {
    if (!scrollBottomBtn || !feedbackZone) return;
    const show = !isFeedNearBottom() && feedbackZone.scrollHeight > feedbackZone.clientHeight + 40;
    scrollBottomBtn.classList.toggle("hidden", !show);
  }

  function scrollFeedToBottom(force = false) {
    if (!feedbackZone) return;
    if (!force && !isFeedNearBottom()) {
      updateScrollBottomBtn();
      return;
    }
    requestAnimationFrame(() => {
      feedbackZone.scrollTop = feedbackZone.scrollHeight;
      updateScrollBottomBtn();
    });
  }

  function createHistoryTurnNode({ userText = "", botText = "", cardEl = null, tsMs = Date.now(), routeLabel = "", dbTurnId = 0, rating = 0 }) {
    const wrap = document.createElement("div");
    wrap.className = "history-turn";
    if (dbTurnId) wrap.dataset.dbTurnId = String(dbTurnId);
    const cleanUserText = (userText || "").replace(/^我：/, "").trim();
    const cleanBotText = (botText || "").trim();
    if (tsMs) {
      const stamp = document.createElement("div");
      stamp.className = "turn-timestamp";
      stamp.textContent = routeLabel ? `${formatShortTime(tsMs)} · ${routeLabel}` : formatShortTime(tsMs);
      wrap.appendChild(stamp);
    }
    if (cleanUserText) {
      const ub = document.createElement("div");
      ub.className = "bubble user-bubble";
      ub.textContent = `我：${cleanUserText}`;
      wrap.appendChild(ub);

      const uActs = document.createElement("div");
      uActs.className = "msg-actions user-actions";
      const editBtn = document.createElement("button");
      editBtn.type = "button";
      editBtn.className = "act-btn";
      editBtn.textContent = "✏️ 修改";
      editBtn.addEventListener("click", () => openQuickKeyboardWithText(cleanUserText));
      const recallBtn = document.createElement("button");
      recallBtn.type = "button";
      recallBtn.className = "act-btn warn";
      recallBtn.textContent = "↩️ 撤回";
      recallBtn.addEventListener("click", () => recallTurn(dbTurnId, wrap, false));
      uActs.appendChild(editBtn);
      uActs.appendChild(recallBtn);
      wrap.appendChild(uActs);
    }
    if (cleanBotText) {
      const bb = document.createElement("div");
      bb.className = "bubble bot-bubble";
      bb.textContent = cleanBotText;
      wrap.appendChild(bb);

      let curRating = Number(rating) || 0;
      const bActs = document.createElement("div");
      bActs.className = "msg-actions bot-actions";

      const replayBtn = document.createElement("button");
      replayBtn.type = "button";
      replayBtn.className = "act-btn";
      replayBtn.textContent = "🔊 重播";
      replayBtn.addEventListener("click", () => replayAnswerVoice(cleanBotText));

      const likeBtn = document.createElement("button");
      likeBtn.type = "button";
      likeBtn.className = `act-btn${curRating === 1 ? " is-active" : ""}`;
      likeBtn.textContent = "👍";
      const dislikeBtn = document.createElement("button");
      dislikeBtn.type = "button";
      dislikeBtn.className = `act-btn${curRating === -1 ? " is-active-warn" : ""}`;
      dislikeBtn.textContent = "👎 需改进";
      likeBtn.addEventListener("click", () => {
        curRating = curRating === 1 ? 0 : 1;
        rateTurnById(dbTurnId, curRating, likeBtn, dislikeBtn);
      });
      dislikeBtn.addEventListener("click", () => {
        curRating = curRating === -1 ? 0 : -1;
        rateTurnById(dbTurnId, curRating, likeBtn, dislikeBtn);
      });

      const modelSel = document.createElement("select");
      modelSel.className = "act-model-select";
      modelSel.title = "选择重新回答使用的模型";
      REGEN_MODEL_OPTIONS.forEach(([val, lbl]) => {
        const opt = document.createElement("option");
        opt.value = val;
        opt.textContent = lbl;
        modelSel.appendChild(opt);
      });

      const regenBtn = document.createElement("button");
      regenBtn.type = "button";
      regenBtn.className = "act-btn";
      regenBtn.textContent = "🔄 重答";
      regenBtn.addEventListener("click", () => triggerQuestionTurn(cleanUserText || cleanBotText.slice(0, 60), { overrideBackend: modelSel.value }));

      const deepBtn = document.createElement("button");
      deepBtn.type = "button";
      deepBtn.className = "act-btn accent";
      deepBtn.textContent = "🔎 深入解答";
      deepBtn.addEventListener("click", () => triggerQuestionTurn(cleanUserText || cleanBotText.slice(0, 60), { deepMode: true }));

      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "act-btn";
      copyBtn.textContent = "📋 复制";
      copyBtn.addEventListener("click", () => copyTextToClipboard(cleanBotText, copyBtn));

      bActs.appendChild(replayBtn);
      bActs.appendChild(likeBtn);
      bActs.appendChild(dislikeBtn);
      bActs.appendChild(regenBtn);
      bActs.appendChild(modelSel);
      bActs.appendChild(deepBtn);
      bActs.appendChild(copyBtn);
      wrap.appendChild(bActs);
    }
    if (cardEl) {
      const cloned = cardEl.cloneNode(true);
      cloned.removeAttribute("id");
      cloned.classList.remove("hidden");
      cloned.querySelectorAll("[id]").forEach((el) => el.removeAttribute("id"));
      wrap.appendChild(cloned);
    }
    return wrap;
  }

  function archiveCurrentTurnToHistory() {
    if (!chatHistory || liveTurnArchived) return;
    const uText = !userBubble.classList.contains("hidden") ? (userBubble.textContent || "").trim() : "";
    const bText = (botBubble.textContent || "").trim();
    const hasCard = visualCard && !visualCard.classList.contains("hidden");
    if (!uText && !hasCard) {
      liveTurnArchived = true;
      return;
    }
    const routeTag = routeBadge && !routeBadge.classList.contains("hidden") ? routeBadge.textContent.trim() : "";
    const node = createHistoryTurnNode({
      userText: liveTurnMeta.userText || uText,
      botText: bText && bText !== "小树正在认真思考…" ? bText : "",
      cardEl: hasCard ? visualCard : null,
      tsMs: Date.now(),
      routeLabel: routeTag,
      dbTurnId: liveTurnMeta.dbTurnId || 0,
      rating: liveTurnMeta.rating || 0,
    });
    chatHistory.appendChild(node);
    while (chatHistory.children.length > 80) {
      chatHistory.removeChild(chatHistory.firstChild);
    }
    liveTurnArchived = true;
    updateHistoryTopBar();
  }

  function beginNewUserTurn(displayText) {
    clearStatusReply();
    archiveCurrentTurnToHistory();
    const cleanQ = (displayText || "").replace(/^我：/, "").trim();
    userBubble.textContent = `我：${cleanQ}`;
    userBubble.classList.remove("hidden");
    if (liveUserActions) liveUserActions.classList.remove("hidden");
    if (liveBotActions) liveBotActions.classList.add("hidden");
    if (liveLikeBtn) liveLikeBtn.classList.remove("is-active");
    if (liveDislikeBtn) liveDislikeBtn.classList.remove("is-active-warn");
    botBubble.textContent = "小树正在认真思考…";
    renderCard(null);
    liveTurnArchived = false;
    liveTurnMeta = { dbTurnId: 0, userText: cleanQ, botText: "", rating: 0 };
    scrollFeedToBottom(true);
  }

  let oldestLoadedTurnId = null;
  let historyHasMore = false;
  let historyLoadingMore = false;
  let historyScreenCleared = false;

  function updateHistoryTopBar() {
    if (!historyTopBar) return;
    const hasVisibleHistory = Boolean(
      chatHistory && chatHistory.querySelector(".history-turn")
    );
    const showLoadBtn = historyHasMore || historyScreenCleared;
    const showClearBtn = hasVisibleHistory;
    if (loadOlderHistoryBtn) {
      loadOlderHistoryBtn.classList.toggle("hidden", !showLoadBtn);
      if (!historyLoadingMore) {
        loadOlderHistoryBtn.textContent = historyScreenCleared
          ? "⬆️ 恢复历史对话"
          : "⬆️ 加载更早的对话";
      }
    }
    if (clearScreenBtn) {
      clearScreenBtn.classList.toggle("hidden", !showClearBtn);
    }
    historyTopBar.classList.toggle("hidden", !showLoadBtn && !showClearBtn);
  }

  async function hydrateChatHistoryForMember(memberId) {
    if (!chatHistory || !memberId || !personalKey) return;
    const grant = personalKey;
    lastHydratedMemberId = memberId;
    oldestLoadedTurnId = null;
    historyHasMore = false;
    historyScreenCleared = false;
    updateHistoryTopBar();
    try {
      const resp = await privateFetch(`/api/household/history?member_id=${encodeURIComponent(memberId)}&limit=12`);
      if (!resp.ok) return;
      const d = await resp.json();
      if (grant !== personalKey || lastHydratedMemberId !== memberId) return;
      const turns = Array.isArray(d.turns) ? d.turns.slice().reverse() : [];
      chatHistory.innerHTML = "";
      turns.forEach((t) => {
        if (!t || (!t.user_text && !t.assistant_text)) return;
        const node = createHistoryTurnNode({
          userText: t.user_text || "",
          botText: t.assistant_text || "",
          tsMs: (t.created_at || 0) * 1000,
          routeLabel: t.route || "",
          dbTurnId: Number(t.id) || 0,
          rating: Number(t.feedback_rating) || 0,
        });
        chatHistory.appendChild(node);
      });
      oldestLoadedTurnId = d.next_before_id || (turns.length ? Number(turns[0].id) || null : null);
      historyHasMore = Boolean(d.has_more);
      updateHistoryTopBar();
      scrollFeedToBottom(true);
    } catch (_) {}
  }

  async function loadOlderHistoryForMember() {
    if (!chatHistory || !activeMemberId || historyLoadingMore) return;
    if (historyScreenCleared) {
      await hydrateChatHistoryForMember(activeMemberId);
      return;
    }
    if (!historyHasMore || !oldestLoadedTurnId) return;
    historyLoadingMore = true;
    if (loadOlderHistoryBtn) {
      loadOlderHistoryBtn.disabled = true;
      loadOlderHistoryBtn.textContent = "⏳ 正在加载更早对话…";
    }
    const grant = personalKey;
    const targetMemberId = activeMemberId;
    try {
      const prevHeight = feedbackZone ? feedbackZone.scrollHeight : 0;
      const resp = await privateFetch(
        `/api/household/history?member_id=${encodeURIComponent(targetMemberId)}&limit=12&before_id=${encodeURIComponent(oldestLoadedTurnId)}`
      );
      if (!resp.ok) return;
      const d = await resp.json();
      if (grant !== personalKey || lastHydratedMemberId !== targetMemberId) return;
      const turns = Array.isArray(d.turns) ? d.turns.slice().reverse() : [];
      const frag = document.createDocumentFragment();
      turns.forEach((t) => {
        if (!t || (!t.user_text && !t.assistant_text)) return;
        frag.appendChild(
          createHistoryTurnNode({
            userText: t.user_text || "",
            botText: t.assistant_text || "",
            tsMs: (t.created_at || 0) * 1000,
            routeLabel: t.route || "",
            dbTurnId: Number(t.id) || 0,
            rating: Number(t.feedback_rating) || 0,
          })
        );
      });
      chatHistory.insertBefore(frag, chatHistory.firstChild);
      if (d.next_before_id) oldestLoadedTurnId = d.next_before_id;
      historyHasMore = Boolean(d.has_more);
      if (feedbackZone) {
        const delta = feedbackZone.scrollHeight - prevHeight;
        if (delta > 0) feedbackZone.scrollTop += delta;
      }
    } catch (_) {
    } finally {
      historyLoadingMore = false;
      if (loadOlderHistoryBtn) loadOlderHistoryBtn.disabled = false;
      updateHistoryTopBar();
    }
  }

  function clearScreenDisplayOnly() {
    if (!chatHistory) return;
    chatHistory.innerHTML = "";
    const divider = document.createElement("div");
    divider.className = "history-round-divider";
    divider.innerHTML = "<span>新的一轮</span>";
    chatHistory.appendChild(divider);
    if (userBubble) {
      userBubble.textContent = "";
      userBubble.classList.add("hidden");
    }
    if (liveUserActions) liveUserActions.classList.add("hidden");
    if (liveBotActions) liveBotActions.classList.add("hidden");
    if (botBubble) {
      botBubble.textContent = "已开启新的一轮对话！想聊什么随时告诉我哦（历史记录已安全保留）";
    }
    liveTurnArchived = true;
    historyScreenCleared = true;
    updateHistoryTopBar();
    scrollFeedToBottom(true);
  }

  if (loadOlderHistoryBtn) {
    loadOlderHistoryBtn.addEventListener("click", loadOlderHistoryForMember);
  }
  if (clearScreenBtn) {
    clearScreenBtn.addEventListener("click", clearScreenDisplayOnly);
  }

  if (feedbackZone) {
    feedbackZone.addEventListener("scroll", updateScrollBottomBtn, { passive: true });
  }
  if (scrollBottomBtn) {
    scrollBottomBtn.addEventListener("click", () => scrollFeedToBottom(true));
  }

  function parseEmbeddableVideo(lk) {
    if (!lk || !lk.url) return null;
    if (lk.embed_url && (lk.embed_url.startsWith("https://player.bilibili.com/") || lk.embed_url.startsWith("https://www.youtube-nocookie.com/embed/"))) {
      return { embedUrl: lk.embed_url, thumb: lk.thumb || "" };
    }
    const url = String(lk.url || "");
    const mBili = url.match(/bilibili\.com\/video\/(BV[0-9A-Za-z]{6,20})/i);
    if (mBili) {
      return {
        embedUrl: `https://player.bilibili.com/player.html?bvid=${mBili[1]}&page=1&high_quality=1&danmaku=0`,
        thumb: lk.thumb || "",
      };
    }
    const mYt = url.match(/(?:youtube\.com\/watch\?[^#]*\bv=|youtu\.be\/|youtube\.com\/shorts\/)([0-9A-Za-z_-]{11})/i);
    if (mYt) {
      return {
        embedUrl: `https://www.youtube-nocookie.com/embed/${mYt[1]}`,
        thumb: lk.thumb || `https://i.ytimg.com/vi/${mYt[1]}/hqdefault.jpg`,
      };
    }
    return null;
  }

  function buildResourceLinkItem(lk) {
    const isVideo = lk.kind === "video";
    const isOverseas = lk.region === "overseas";
    const embedInfo = isVideo ? parseEmbeddableVideo(lk) : null;

    if (embedInfo) {
      const wrap = document.createElement("div");
      wrap.className = "inline-video-card";

      const previewRow = document.createElement("div");
      previewRow.className = "inline-video-preview-row";

      const thumbBtn = document.createElement("button");
      thumbBtn.type = "button";
      thumbBtn.className = "inline-video-thumb-btn";
      thumbBtn.title = "点击在聊天区内直接播放";
      if (embedInfo.thumb) {
        const img = document.createElement("img");
        img.src = embedInfo.thumb;
        img.alt = lk.title || "视频封面";
        img.loading = "lazy";
        img.referrerPolicy = "no-referrer";
        img.onerror = () => img.remove();
        thumbBtn.appendChild(img);
      }
      const playOverlay = document.createElement("span");
      playOverlay.className = "inline-video-play-icon";
      playOverlay.textContent = "▶";
      thumbBtn.appendChild(playOverlay);

      const info = document.createElement("div");
      info.className = "inline-video-info";

      const badge = document.createElement("span");
      badge.className = `card-link-badge video${isOverseas ? " overseas" : ""}`;
      badge.textContent = `${isOverseas ? "🌍" : "📺"} ${lk.site || "推荐视频"} · 可就地播放`;
      info.appendChild(badge);

      const titleEl = document.createElement("div");
      titleEl.className = "card-link-title";
      titleEl.textContent = lk.title || lk.url;
      info.appendChild(titleEl);

      if (lk.meta || isOverseas) {
        const metaEl = document.createElement("div");
        metaEl.className = "card-link-meta";
        metaEl.textContent = lk.meta || "海外站点 · 需网络工具";
        info.appendChild(metaEl);
      }

      const actions = document.createElement("div");
      actions.className = "inline-video-actions";

      const togglePlayBtn = document.createElement("button");
      togglePlayBtn.type = "button";
      togglePlayBtn.className = "mini-btn inline-video-toggle-btn";
      togglePlayBtn.textContent = "▶ 就地播放";

      const extLink = document.createElement("a");
      extLink.className = "mini-btn inline-video-ext-btn";
      extLink.href = lk.url;
      extLink.target = "_blank";
      extLink.rel = "noopener noreferrer";
      extLink.textContent = "↗ 原站打开";

      actions.appendChild(togglePlayBtn);
      actions.appendChild(extLink);
      info.appendChild(actions);

      previewRow.appendChild(thumbBtn);
      previewRow.appendChild(info);
      wrap.appendChild(previewRow);

      const playerSlot = document.createElement("div");
      playerSlot.className = "inline-video-player-slot hidden";
      wrap.appendChild(playerSlot);

      const togglePlayer = () => {
        const open = !playerSlot.classList.contains("hidden");
        if (open) {
          playerSlot.innerHTML = "";
          playerSlot.classList.add("hidden");
          togglePlayBtn.textContent = "▶ 就地播放";
          return;
        }
        const iframe = document.createElement("iframe");
        const sep = embedInfo.embedUrl.includes("?") ? "&" : "?";
        iframe.src = `${embedInfo.embedUrl}${sep}autoplay=1`;
        iframe.className = "inline-video-iframe";
        iframe.allow = "autoplay; fullscreen; picture-in-picture";
        iframe.allowFullscreen = true;
        iframe.referrerPolicy = "no-referrer";
        iframe.loading = "lazy";
        playerSlot.innerHTML = "";
        playerSlot.appendChild(iframe);
        playerSlot.classList.remove("hidden");
        togglePlayBtn.textContent = "✕ 收起播放";
        scrollFeedToBottom(false);
      };

      thumbBtn.addEventListener("click", togglePlayer);
      togglePlayBtn.addEventListener("click", togglePlayer);
      return wrap;
    }

    const a = document.createElement("a");
    a.className = "card-link-item";
    a.href = lk.url;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    const badge = document.createElement("span");
    badge.className = `card-link-badge${isVideo ? " video" : ""}${isOverseas ? " overseas" : ""}`;
    const icon = isOverseas ? "🌍" : (isVideo ? "📺" : "🔗");
    badge.textContent = `${icon} ${lk.site || (isVideo ? "推荐视频" : "推荐阅读")}`;
    const body = document.createElement("span");
    body.className = "card-link-body";
    const titleEl = document.createElement("span");
    titleEl.className = "card-link-title";
    titleEl.textContent = lk.title || lk.url;
    body.appendChild(titleEl);
    if (lk.meta || isOverseas) {
      const metaEl = document.createElement("span");
      metaEl.className = "card-link-meta";
      metaEl.textContent = lk.meta || "海外站点 · 需网络工具";
      body.appendChild(metaEl);
    }
    const arrowEl = document.createElement("span");
    arrowEl.className = "card-link-arrow";
    arrowEl.setAttribute("aria-hidden", "true");
    arrowEl.textContent = "↗";
    a.appendChild(badge);
    a.appendChild(body);
    a.appendChild(arrowEl);
    return a;
  }

  const computeRefresh = new Map([
    ['overview', '家庭计算中心'], ['local', '主工作站忙吗？'], ['windows', 'Windows 工作站在线吗？'],
    ['compare', '哪台电脑比较空闲？'], ['bridge', 'Agent Bridge 在线吗？'], ['model', '本地模型能用吗？'],
  ]);

  function clearStatusReply() {
    if (!currentReply?.statusCard) return;
    currentReply.statusCard = false;
    currentReply.fullText = '';
    liveTurnMeta.botText = '';
    botBubble.textContent = '';
    renderCard(null);
  }

  function renderCard(card, statusCard = false) {
    if (['task_focus', 'compute_status'].includes(visualCard.dataset.kind)) {
      visualCard.querySelector('.focus-refresh')?.remove();
      cardTitle.textContent = cardPoints.textContent = '';
      delete visualCard.dataset.kind;
    }
    const hasLinks = card && Array.isArray(card.links) && card.links.length > 0;
    const hasPoints = card && Array.isArray(card.points) && card.points.length > 0;
    if (!card || (!card.title && !hasPoints && !hasLinks)) {
      visualCard.classList.add("hidden");
      if (cardLinks) {
        cardLinks.innerHTML = "";
        cardLinks.classList.add("hidden");
      }
      return;
    }
    const kind = statusCard ? card.kind : (CARD_KIND_ICON[card.kind] ? card.kind : "summary");
    visualCard.dataset.kind = kind;
    cardTitle.textContent = `${statusCard ? "" : CARD_KIND_ICON[kind]}${card.title || "小树小笔记"}`;
    cardPoints.innerHTML = "";
    (card.points || []).forEach((pt) => {
      const li = document.createElement("li");
      li.textContent = pt;
      cardPoints.appendChild(li);
    });
    if (cardLinks) {
      cardLinks.innerHTML = "";
      const validLinks = (card.links || []).filter(
        (lk) => lk && typeof lk.url === "string" && (lk.url.startsWith("https://") || lk.url.startsWith("http://"))
      );
      if (validLinks.length > 0) {
        validLinks.forEach((lk) => {
          cardLinks.appendChild(buildResourceLinkItem(lk));
        });
        cardLinks.classList.remove("hidden");
      } else {
        cardLinks.classList.add("hidden");
      }
    }
    const prompt = kind === 'task_focus' ? '再查这项任务的进度' : computeRefresh.get(card.scope);
    if (statusCard && prompt) {
      const refresh = document.createElement('button');
      refresh.type = 'button';
      refresh.className = 'focus-refresh';
      refresh.textContent = '再查一次';
      refresh.onclick = () => {
        if (advancedUnlockToken && ws?.readyState === WebSocket.OPEN && !recording && !startingRecording) {
          triggerQuestionTurn(prompt);
        }
      };
      visualCard.appendChild(refresh);
    }
    visualCard.classList.remove("hidden");
    scrollFeedToBottom(false);
  }

  function updateVisionPrivacyBadge(cloudAllowed) {
    if (!visionPrivacyBadge) return;
    if (cloudAllowed) {
      visionPrivacyBadge.textContent = "☁️ 家长已允许画面发云端";
      visionPrivacyBadge.classList.add("cloud");
    } else {
      visionPrivacyBadge.textContent = "🔒 仅本地 MI50 看图";
      visionPrivacyBadge.classList.remove("cloud");
    }
  }

  function appendPendingVisionFrame(frame) {
    if (!frame) return;
    if (pendingVisionFrames.length === 0) {
      pendingVisionFrames = [{ ...frame, tag: "before" }];
    } else if (pendingVisionFrames.length === 1) {
      pendingVisionFrames = [pendingVisionFrames[0], { ...frame, tag: "after" }];
    } else {
      pendingVisionFrames = [pendingVisionFrames[0], { ...frame, tag: "after" }];
    }
    renderPendingPhotos();
  }

  function renderPendingPhotos() {
    if (!pendingPhotoBar) return;
    if (pendingVisionFrames.length === 0) {
      pendingPhotoBar.classList.add("hidden");
      if (askPhotoNowBtn) askPhotoNowBtn.textContent = "✨ 直接问小树";
      return;
    }
    const last = pendingVisionFrames[pendingVisionFrames.length - 1];
    if (pendingPhotoThumb) {
      pendingPhotoThumb.src = `data:${last.mime_type};base64,${last.b64}`;
    }
    if (pendingPhotoLabel) {
      pendingPhotoLabel.textContent = pendingVisionFrames.length >= 2
        ? "已准备 2 张前后对比画面，点击即可分析变化！"
        : "已准备 1 张画面（再拍 1 张可做前后变化对比）";
    }
    if (askPhotoNowBtn) {
      askPhotoNowBtn.textContent = pendingVisionFrames.length >= 2 ? "🔍 对比两张图" : "✨ 直接问小树";
    }
    pendingPhotoBar.classList.remove("hidden");
  }

  function clearPendingPhotos() {
    pendingVisionFrames = [];
    renderPendingPhotos();
  }

  function captureVideoFrame(tag = "snap") {
    if (!cameraActive || !cameraPreview || !cameraPreview.videoWidth || !cameraPreview.videoHeight) {
      return null;
    }
    const maxDim = 768;
    const vw = cameraPreview.videoWidth;
    const vh = cameraPreview.videoHeight;
    const scale = Math.min(1, maxDim / Math.max(vw, vh));
    const cw = Math.max(16, Math.round(vw * scale));
    const ch = Math.max(16, Math.round(vh * scale));
    const canvas = document.createElement("canvas");
    canvas.width = cw;
    canvas.height = ch;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(cameraPreview, 0, 0, cw, ch);
    const dataUrl = canvas.toDataURL("image/jpeg", 0.78);
    const b64 = dataUrl.split(",", 2)[1] || "";

    // Also compute a 32x32 grayscale thumbnail for change-gated sampling
    const tCanvas = document.createElement("canvas");
    tCanvas.width = 32;
    tCanvas.height = 32;
    const tCtx = tCanvas.getContext("2d");
    tCtx.drawImage(cameraPreview, 0, 0, 32, 32);
    const rgba = tCtx.getImageData(0, 0, 32, 32).data;
    const gray = new Uint8Array(32 * 32);
    for (let i = 0; i < 32 * 32; i++) {
      gray[i] = (rgba[i * 4] * 3 + rgba[i * 4 + 1] * 6 + rgba[i * 4 + 2]) / 10;
    }
    return {
      frame: { b64, mime_type: "image/jpeg", ts_ms: Date.now(), tag },
      gray,
    };
  }

  function frameMeanAbsDiff(a, b) {
    if (!a || !b || a.length !== b.length) return 255;
    let sum = 0;
    for (let i = 0; i < a.length; i++) sum += Math.abs(a[i] - b[i]);
    return sum / a.length;
  }

  async function openCamera() {
    if (cameraActive) return;
    if (visionPanel) visionPanel.classList.remove("hidden");
    if (visionToggleBtn) visionToggleBtn.classList.add("active");
    try {
      cameraStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 960 }, height: { ideal: 720 } },
        audio: false,
      });
      if (cameraPreview) {
        cameraPreview.srcObject = cameraStream;
        await cameraPreview.play().catch(() => {});
      }
      cameraActive = true;
      if (visionHintLine) {
        visionHintLine.textContent = "镜头已就绪（按需抓帧）：说话时会自动看一眼，或点“拍给小树看”。";
      }
    } catch (_) {
      cameraActive = false;
      if (visionHintLine) {
        visionHintLine.textContent = "未获取到实时镜头权限，可以点“选照片”拍照或选图给小树看哦。";
      }
    }
  }

  function closeCamera() {
    cameraActive = false;
    speechStartFrame = null;
    speechStartThumbPixels = null;
    if (cameraStream) {
      try { cameraStream.getTracks().forEach((t) => t.stop()); } catch (_) {}
      cameraStream = null;
    }
    if (cameraPreview) cameraPreview.srcObject = null;
    if (visionPanel) visionPanel.classList.add("hidden");
    if (visionToggleBtn) visionToggleBtn.classList.remove("active");
  }

  function loadPhotoFile(file, autoAskPrompt = "") {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        const maxDim = 768;
        const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
        const cw = Math.max(16, Math.round(img.width * scale));
        const ch = Math.max(16, Math.round(img.height * scale));
        const canvas = document.createElement("canvas");
        canvas.width = cw;
        canvas.height = ch;
        canvas.getContext("2d").drawImage(img, 0, 0, cw, ch);
        const b64 = (canvas.toDataURL("image/jpeg", 0.78).split(",", 2)[1]) || "";
        if (b64) {
          const frame = { b64, mime_type: "image/jpeg", ts_ms: Date.now(), tag: "photo" };
          if (autoAskPrompt) {
            unlockPlaybackAudio();
            stopPlayback();
            clearPendingPhotos();
            beginNewUserTurn("[📸 已拍图] 帮我看看这张图！");
            setVisualState("thinking", "curious");
            sendJson({ type: "text_turn", text: autoAskPrompt, images: [frame] });
          } else {
            appendPendingVisionFrame(frame);
          }
        }
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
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
      try {
        playbackAnalyser = playbackCtx.createAnalyser();
        playbackAnalyser.fftSize = 256;
        playbackAnalyser.smoothingTimeConstant = 0.55;
        playbackAnalyserBuf = new Uint8Array(playbackAnalyser.fftSize);
        playbackGain.connect(playbackAnalyser);
      } catch (_) {
        playbackAnalyser = null;
        playbackAnalyserBuf = null;
      }
    }
    return playbackCtx;
  }

  function applyVoiceLevel(level) {
    const clamped = Math.max(0, Math.min(1, level));
    if (avatarRig) {
      avatarRig.style.setProperty("--voice-level", clamped.toFixed(3));
    }
    const stage = avatarRig && avatarRig.parentElement;
    if (stage) {
      stage.style.setProperty("--voice-level", clamped.toFixed(3));
    }
    if (avatarMouthGroup) {
      const talking = clamped > 0.045 && document.body.dataset.state === "speaking";
      avatarMouthGroup.classList.toggle("is-talking", talking);
      const openScale = 0.18 + clamped * 1.02;
      const opacity = talking ? Math.min(0.92, 0.35 + clamped * 0.7) : 0;
      avatarMouthGroup.style.setProperty("--mouth-open", openScale.toFixed(3));
      avatarMouthGroup.style.setProperty("--mouth-opacity", opacity.toFixed(3));
    }
  }

  function stopMouthMeter() {
    if (mouthMeterRafId !== null) {
      cancelAnimationFrame(mouthMeterRafId);
      mouthMeterRafId = null;
    }
    mouthSmoothLevel = 0;
    applyVoiceLevel(0);
  }

  function startMouthMeter() {
    if (mouthMeterRafId !== null) return;
    if (!playbackAnalyser || !playbackAnalyserBuf) return;
    const tick = () => {
      if (!playing && activeSources.size === 0) {
        stopMouthMeter();
        return;
      }
      playbackAnalyser.getByteTimeDomainData(playbackAnalyserBuf);
      let sumSq = 0;
      for (let i = 0; i < playbackAnalyserBuf.length; i += 1) {
        const v = (playbackAnalyserBuf[i] - 128) / 128;
        sumSq += v * v;
      }
      const rms = Math.sqrt(sumSq / playbackAnalyserBuf.length);
      // Map typical TTS RMS (0.015..0.22) smoothly to 0..1
      const norm = Math.max(0, Math.min(1, (rms - 0.012) * 5.2));
      mouthSmoothLevel = mouthSmoothLevel * 0.42 + norm * 0.58;
      applyVoiceLevel(mouthSmoothLevel);
      mouthMeterRafId = requestAnimationFrame(tick);
    };
    mouthMeterRafId = requestAnimationFrame(tick);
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
    startMouthMeter();
    if (item.text) {
      if (item.seq === 0) {
        currentReply.chunksShown = [item.text];
      } else {
        currentReply.chunksShown.push(item.text);
      }
      // Always keep full reply visible so interrupting audio never cuts off text
      if (currentReply.fullText) {
        botBubble.textContent = currentReply.fullText;
      } else {
        botBubble.textContent = currentReply.chunksShown.join("");
      }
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
      stopMouthMeter();
      if (currentReply.fullText && currentReply.chunksShown.length === 0) {
        botBubble.textContent = currentReply.fullText;
      }
      if (!recording) {
        if (deferredState) {
          const next = deferredState;
          deferredState = null;
          setVisualState(next.state, next.emotion, {
            stage: next.stage || "",
            stageLabel: next.stageLabel || "",
            backend: next.backend || "",
          });
        } else if (document.body.dataset.state === "speaking") {
          setVisualState("idle", currentReply.emotion || "happy");
        }
      }
    }
  }

  function sendPlaybackReceipt(type, item) {
    if (!item || !item.playbackId || !item.chunkId || item.receiptSent) return;
    item.receiptSent = true;
    sendJson({
      type,
      turn_id: item.turnId,
      playback_id: item.playbackId,
      chunk_id: item.chunkId,
    });
  }

  function hasPlaybackId(playbackId) {
    if (!playbackId) return false;
    if (currentDecodingItem && currentDecodingItem.playbackId === playbackId) return true;
    for (const item of pendingDecodeQueue) {
      if (item && item.playbackId === playbackId) return true;
    }
    for (const item of decodedWaitQueue) {
      if (item && item.playbackId === playbackId) return true;
    }
    for (const item of activeSources.values()) {
      if (item && item.playbackId === playbackId) return true;
    }
    return false;
  }

  function scheduleDecodedItem(item) {
    if (item.gen !== playbackGen || item.turnId < activeTurnId) {
      sendPlaybackReceipt("playback_aborted", item);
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
    activeSources.set(src, item);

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
      if (item.gen === playbackGen && item.turnId >= activeTurnId) {
        sendPlaybackReceipt("playback_ended", item);
      } else {
        sendPlaybackReceipt("playback_aborted", item);
      }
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
        if (!item) continue;
        if (item.gen !== playbackGen || item.turnId < activeTurnId) {
          sendPlaybackReceipt("playback_aborted", item);
          continue;
        }
        const ctx = ensurePlaybackAudio();
        if (ctx.state === "suspended") {
          try {
            await ctx.resume();
          } catch (_) {}
        }
        currentDecodingItem = item;
        try {
          const audioBuffer = await ctx.decodeAudioData(item.arrayBuffer.slice(0));
          currentDecodingItem = null;
          if (item.gen !== playbackGen || item.turnId < activeTurnId) {
            sendPlaybackReceipt("playback_aborted", item);
            continue;
          }
          scheduleDecodedItem({
            turnId: item.turnId,
            playbackId: item.playbackId,
            chunkId: item.chunkId,
            receiptSent: item.receiptSent,
            seq: item.seq,
            total: item.total,
            text: item.text,
            emotion: item.emotion,
            gen: item.gen,
            audioBuffer,
          });
        } catch (_) {
          currentDecodingItem = null;
          // Skip corrupt chunk without stalling the queue, and report abort receipt.
          sendPlaybackReceipt("playback_aborted", item);
        }
      }
    } finally {
      currentDecodingItem = null;
      decodingInProgress = false;
      checkPlaybackFinished();
    }
  }

  function enqueueAudioChunk(msg) {
    const turnId = msg.turn_id || 0;
    const playbackId = typeof msg.playback_id === "string" ? msg.playback_id : "";
    const chunkId = typeof msg.chunk_id === "string" ? msg.chunk_id : "";
    if (turnId < activeTurnId || !msg.wav_b64) {
      if (playbackId && chunkId) {
        sendPlaybackReceipt("playback_aborted", { turnId, playbackId, chunkId, receiptSent: false });
      }
      return;
    }
    let arrayBuffer;
    try {
      arrayBuffer = base64ToArrayBuffer(msg.wav_b64);
    } catch (_) {
      if (playbackId && chunkId) {
        sendPlaybackReceipt("playback_aborted", { turnId, playbackId, chunkId, receiptSent: false });
      }
      return;
    }
    pendingDecodeQueue.push({
      turnId,
      playbackId,
      chunkId,
      receiptSent: false,
      seq: msg.seq || 0,
      total: msg.total || 1,
      text: msg.text || "",
      emotion: msg.emotion || currentReply.emotion || "happy",
      gen: playbackGen,
      arrayBuffer,
    });
    drainDecodeQueue();
  }

  function stopPlayback(opts) {
    broadcasts?.dismiss();
    const sendAbort = !opts || opts.sendAbort !== false;
    const abortedItems = [];
    if (currentDecodingItem) {
      abortedItems.push(currentDecodingItem);
    }
    pendingDecodeQueue.forEach((item) => abortedItems.push(item));
    decodedWaitQueue.forEach((item) => abortedItems.push(item));
    activeSources.forEach((item) => abortedItems.push(item));

    playbackGen += 1;
    pendingDecodeQueue = [];
    decodedWaitQueue = [];
    clearSubtitleTimers();
    hideAudioResumeBanner();
    activeSources.forEach((_item, src) => {
      try {
        src.onended = null;
        src.stop(0);
        src.disconnect();
      } catch (_) {}
    });
    activeSources.clear();
    nextPlayTime = 0;
    playing = false;
    stopMouthMeter();
    deferredState = null;
    if (sendAbort) {
      abortedItems.forEach((item) => sendPlaybackReceipt("playback_aborted", item));
    }
    // Preserve full reply text whenever playback stops or is interrupted
    if (currentReply && currentReply.fullText) {
      botBubble.textContent = currentReply.fullText;
    }
  }

  function renderMeter(m) {
    if (!m || !meterLine) return;
    const volPct = Math.round(playbackVolume * 100);
    meterLine.textContent =
      `计量表：云端 ${m.cloud_calls_used}/${m.cloud_turn_budget} · 即时指令 ${m.instant_commands}` +
      ` · 均值 ASR ${m.asr_avg_ms}ms / 快脑 ${m.fast_llm_avg_ms}ms / TTS ${m.tts_avg_ms}ms` +
      ` · 音量 ${volPct}% / 语速 ${currentTtsSpeed}x`;
  }

  function syncCodexModelOptions(backends, selectedModel) {
    if (!codexModelSelect) return;
    const models = backends && backends.codex_exec && Array.isArray(backends.codex_exec.available_models)
      ? backends.codex_exec.available_models
      : null;
    if (models && models.length) {
      const current = selectedModel || codexModelSelect.value;
      codexModelSelect.innerHTML = "";
      models.forEach((slug) => {
        const opt = document.createElement("option");
        opt.value = slug;
        opt.textContent = slug === "gpt-6.3-astra" ? `${slug}（旗舰）` : (slug === "gpt-6.2-sol" ? `${slug}（轻快）` : slug);
        codexModelSelect.appendChild(opt);
      });
      if (current) codexModelSelect.value = current;
    } else if (selectedModel) {
      codexModelSelect.value = selectedModel;
    }
  }

  function applyControls(c) {
    if (!c) return;
    if (cloudModeSelect && c.cloud_mode) cloudModeSelect.value = c.cloud_mode;
    if (cloudBackendSelect && c.cloud_backend) cloudBackendSelect.value = c.cloud_backend;
    if (codexModelSelect && c.codex_model) codexModelSelect.value = c.codex_model;
    if (visionConsentCheck) {
      visionConsentCheck.checked = Boolean(c.vision_cloud_consent);
      updateVisionPrivacyBadge(visionConsentCheck.checked);
    }
    if (onkyoL1Check) onkyoL1Check.checked = Boolean(c.onkyo_l1_enabled);
    if (homeL1Check) homeL1Check.checked = Boolean(c.home_l1_enabled);
    if (codexEffortSelect && c.codex_reasoning_effort) codexEffortSelect.value = c.codex_reasoning_effort;
    if (codexTimeoutSelect && c.codex_timeout_s) codexTimeoutSelect.value = String(c.codex_timeout_s);
    if (codexEphemeralCheck && typeof c.codex_ephemeral === "boolean") codexEphemeralCheck.checked = c.codex_ephemeral;
    if (freehandModelInput && c.freehand_model) freehandModelInput.value = c.freehand_model;
    if (freehandEffortSelect && c.freehand_effort) freehandEffortSelect.value = c.freehand_effort;
    if (freehandTimeoutInput && c.freehand_timeout_s) freehandTimeoutInput.value = String(c.freehand_timeout_s);
    if (cursorModelSelect && c.cursor_cli_model) cursorModelSelect.value = c.cursor_cli_model;
    if (cursorModeSelect && c.cursor_cli_mode) cursorModeSelect.value = c.cursor_cli_mode;
    if (cursorTimeoutSelect && c.cursor_cli_timeout_s) cursorTimeoutSelect.value = String(c.cursor_cli_timeout_s);
    if (cloudLookupCheck && typeof c.cloud_lookup_enabled === "boolean") {
      cloudLookupCheck.checked = c.cloud_lookup_enabled;
    }
    if (voiceprintCheck && typeof c.voiceprint_enabled === "boolean") {
      voiceprintCheck.checked = c.voiceprint_enabled;
    }
    if (typeof c.family_daily_mode === "boolean") {
      familyDailyModeEnabled = c.family_daily_mode;
      if (familyDailyModeCheck) familyDailyModeCheck.checked = c.family_daily_mode;
      updatePublicModeBanner();
    }
    if (codexSandboxSelect && c.codex_sandbox_mode) codexSandboxSelect.value = c.codex_sandbox_mode;
    if (cursorExecModeSelect && c.cursor_exec_mode) cursorExecModeSelect.value = c.cursor_exec_mode;
    if (codexTrustMcpCheck && typeof c.codex_trust_mcp === "boolean") codexTrustMcpCheck.checked = c.codex_trust_mcp;
    if (cursorApproveMcpsCheck && typeof c.cursor_approve_mcps === "boolean") cursorApproveMcpsCheck.checked = c.cursor_approve_mcps;
    if (agentWorkspaceSelect && c.agent_workspace_dir) {
      const hasOpt = Array.from(agentWorkspaceSelect.options).some((o) => o.value === c.agent_workspace_dir);
      if (hasOpt) agentWorkspaceSelect.value = c.agent_workspace_dir;
    }
    if (ttsEngineModeSelect && c.tts_engine_mode) {
      const hasOpt = Array.from(ttsEngineModeSelect.options).some((o) => o.value === c.tts_engine_mode);
      if (hasOpt) ttsEngineModeSelect.value = c.tts_engine_mode;
    }
  }

  function applyAvatar(avatarId) {
    const preset = avatarPresets.find((p) => p.id === avatarId) || avatarPresets[0] || { id: "xiaoshu", label: "经典小树苗" };
    const known = preset.id;
    const changed = known !== currentAvatarId;
    currentAvatarId = known;

    if (preset.image_url && linglianAvatarImg) {
      // Xidengpu Lotus Friend PNG sprite + authentic theme palette & halo glow
      linglianAvatarImg.src = preset.image_url;
      linglianAvatarImg.alt = preset.label || known;
      renderAvatarBlinkRig(known);
      document.querySelectorAll(".linglian-avatar[data-avatar]").forEach((el) => {
        el.classList.toggle("hidden", el !== linglianAvatarImg);
      });
      if (preset.bg_top) document.documentElement.style.setProperty("--bg-top", preset.bg_top);
      if (preset.bg_bottom) document.documentElement.style.setProperty("--bg-bottom", preset.bg_bottom);
      if (avatarHalo && preset.halo_rgb) {
        avatarHalo.style.background = `radial-gradient(circle, rgba(${preset.halo_rgb}, 0.65) 0%, rgba(${preset.halo_rgb}, 0) 72%)`;
      }
    } else {
      if (linglianAvatarImg) {
        linglianAvatarImg.src = "/static/linglian.png";
        linglianAvatarImg.alt = "小树 · 铃帘形象";
      }
      document.documentElement.style.removeProperty("--bg-top");
      document.documentElement.style.removeProperty("--bg-bottom");
      if (avatarHalo) avatarHalo.style.background = "";
      document.querySelectorAll(".linglian-avatar[data-avatar]").forEach((el) => {
        el.classList.toggle("hidden", el.dataset.avatar !== known);
      });
    }
    renderAvatarBlinkRig(known);
    renderAvatarMouthRig(known, currentExprKey);
    renderAvatarSignatureFx(known);
    preloadAvatarExpressions(preset);
    syncAvatarExpressionSprite(document.body.dataset.state || "idle", document.body.dataset.emotion || "happy");
    if (avatarPicker) {
      avatarPicker.querySelectorAll(".avatar-choice").forEach((btn) => {
        const on = btn.dataset.avatar === known;
        btn.classList.toggle("selected", on);
        btn.setAttribute("aria-checked", on ? "true" : "false");
      });
    }
    if (changed && linglianStage) {
      linglianStage.classList.remove("avatar-switching");
      void linglianStage.offsetWidth;
      linglianStage.classList.add("avatar-switching");
    }
    try { localStorage.setItem("xiaoshu_avatar_" + activeMemberId, known); } catch (_) {}
  }

  function renderAvatarPicker() {
    if (!avatarPicker) return;
    avatarPicker.innerHTML = "";
    avatarPresets.forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "avatar-choice";
      btn.dataset.avatar = p.id;
      btn.setAttribute("role", "radio");
      btn.title = p.tagline ? `${p.label} — ${p.tagline}` : p.label;
      if (p.image_url) {
        const img = document.createElement("img");
        img.src = p.image_url;
        img.alt = "";
        img.className = "avatar-thumb";
        img.setAttribute("aria-hidden", "true");
        btn.appendChild(img);
      } else {
        const stageEl = document.querySelector('.linglian-avatar[data-avatar="' + p.id + '"]');
        if (stageEl) {
          const thumb = stageEl.cloneNode(true);
          thumb.removeAttribute("id");
          thumb.classList.remove("linglian-avatar", "hidden");
          thumb.classList.add("avatar-thumb");
          thumb.setAttribute("aria-hidden", "true");
          btn.appendChild(thumb);
        } else {
          const span = document.createElement("span");
          span.textContent = p.emoji || "🌱";
          btn.appendChild(span);
        }
      }
      const label = document.createElement("span");
      label.textContent = p.label;
      btn.appendChild(label);
      btn.addEventListener("click", () => {
        applyAvatar(p.id);
        sendJson({ type: "set_avatar", avatar_id: p.id });
      });
      avatarPicker.appendChild(btn);
    });
    applyAvatar(currentAvatarId);
  }

  function syncVoiceSelect(voice) {
    if (!voiceSelect || !voice) return;
    if ([...voiceSelect.options].some((o) => o.value === voice)) {
      voiceSelect.value = voice;
    }
  }

  function getActiveMemberObj() {
    return membersCache.find((m) => m.member_id === activeMemberId) || null;
  }

  function getSelectedVoiceprintMember() {
    const id = (voiceprintMemberSelect && voiceprintMemberSelect.value) || selectedVoiceprintMemberId || activeMemberId;
    return membersCache.find((m) => m.member_id === id) || getActiveMemberObj();
  }

  function updateVoiceprintButtonLabels() {
    const target = getSelectedVoiceprintMember();
    const label = target ? target.display_name : activeMemberId;
    if (enrollVoiceprintBtn && !enrollVoiceprintBtn.disabled) {
      enrollVoiceprintBtn.textContent = `为「${label}」录声纹(3秒)`;
    }
    if (clearMemberVpBtn) {
      clearMemberVpBtn.textContent = `清「${label}」声纹`;
    }
  }

  function applyUiProfile(profile) {
    const valid = ["parent_pro", "child_easy", "hold_to_talk"];
    const next = valid.includes(profile) ? profile : "parent_pro";
    currentUiProfile = next;
    if (stageMain) {
      stageMain.dataset.uiProfile = next;
    }
    document.body.dataset.uiProfile = next;
    if (memberUiProfileSelect) {
      memberUiProfileSelect.value = next;
    }
    if (!recording) {
      if (next === "child_easy") {
        talkText.textContent = "按一下说话";
        if (quickPhotoText) quickPhotoText.textContent = "一键拍图问";
        if (document.body.dataset.state === "idle") {
          stateLabel.textContent = "点大按钮跟我说话，或者拍张照给我看吧！";
        }
      } else if (next === "hold_to_talk") {
        if (holdTalkText) holdTalkText.textContent = "按住说话，松开发送";
        if (quickPhotoText) quickPhotoText.textContent = "拍图问";
        if (document.body.dataset.state === "idle") {
          stateLabel.textContent = "按住下方绿色按钮说话，松开就发送";
        }
      } else {
        talkText.textContent = "点击说话";
        if (document.body.dataset.state === "idle") {
          stateLabel.textContent = STATE_TEXT.idle;
        }
      }
    }
  }

  function getAdvTargetMemberObj() {
    const mid = advSelectedMemberId || (advTargetMemberSelect ? advTargetMemberSelect.value : "") || activeMemberId;
    return membersCache.find((m) => m.member_id === mid) || getActiveMemberObj();
  }

  var agentPolicyCache = agentPolicyCache || {};
  var agentPolicyRequests = agentPolicyRequests || {};
  var agentPolicyEditorMember = agentPolicyEditorMember || "";
  var agentPolicyDirty = agentPolicyDirty || false;
  var agentPolicySaving = agentPolicySaving || "";

  function clearAgentPolicyCache() {
    agentPolicyCache = {};
    agentPolicyRequests = {};
    agentPolicyEditorMember = "";
    agentPolicyDirty = false;
    agentPolicySaving = "";
    if (policyReadPathsInput) policyReadPathsInput.value = "";
    if (policyWritePathsInput) policyWritePathsInput.value = "";
    if (saveAgentPolicyBtn) saveAgentPolicyBtn.disabled = true;
    if (agentPolicyStatusLine) agentPolicyStatusLine.textContent = "未加载";
  }

  function setAgentPolicyEditable(enabled) {
    [policyReadPathsInput, policyWritePathsInput, policyAllowNodeTasksCheck, saveAgentPolicyBtn].forEach((el) => {
      if (el) el.disabled = !enabled;
    });
  }

  async function loadAgentPolicy(memberId, force = false) {
    if (!memberId || !advancedUnlockToken) return;
    if (!force && agentPolicyRequests[memberId]) return agentPolicyRequests[memberId];
    const token = advancedUnlockToken;
    const requests = agentPolicyRequests;
    const request = (async () => {
      try {
        const resp = await privateFetch(`/api/household/members/${encodeURIComponent(memberId)}/agent_policy`, { cache: "no-store" });
        const d = await resp.json();
        if (token !== advancedUnlockToken || requests !== agentPolicyRequests || requests[memberId] !== request) return;
        if (!resp.ok || !d.ok || d.member_id !== memberId || !d.agent_policy) {
          throw new Error(d.error || `HTTP ${resp.status}`);
        }
        agentPolicyCache[memberId] = { policy: d.agent_policy };
      } catch (err) {
        if (token !== advancedUnlockToken || requests !== agentPolicyRequests || requests[memberId] !== request) return;
        agentPolicyCache[memberId] = { error: err.message || "网络错误" };
      }
      delete requests[memberId];
      const current = getAdvTargetMemberObj();
      if (current && current.member_id === memberId) {
        if (!agentPolicyDirty || agentPolicyEditorMember !== memberId) {
          agentPolicyEditorMember = "";
          renderParentWorkspacePanel();
        }
      }
    })();
    requests[memberId] = request;
    return request;
  }

  function renderParentWorkspacePanel() {
    if (!parentWorkspaceBox) return;
    const member = getAdvTargetMemberObj();
    const isParent = member && member.role === "parent";
    if (nodeTasksMember && (!isParent || nodeTasksMember !== member.member_id)) clearNodeTasks();
    if (!isParent) {
      if (agentPolicyEditor) agentPolicyEditor.classList.add("hidden");
      if (refreshNodeTasksBtn) refreshNodeTasksBtn.classList.add("hidden");
      agentPolicyEditorMember = "";
      agentPolicyDirty = false;
      if (parentWorkspaceGuardLine) {
        const who = member ? `「${member.display_name}」` : "当前成员";
        parentWorkspaceGuardLine.textContent = `${who} 为非家长角色，主机目录白名单与电脑节点任务已按角色边界硬隔离关闭（在上方家庭成员列表点击爸爸/妈妈/Cedric 等家长成员即可分别配置）。`;
      }
      return;
    }
    if (agentPolicyEditor) agentPolicyEditor.classList.remove("hidden");
    if (refreshNodeTasksBtn) refreshNodeTasksBtn.classList.remove("hidden");
    const mid = member.member_id;
    const name = member.display_name || mid;
    const setText = (id, text) => {
      const el = document.getElementById(id);
      if (el) el.textContent = text;
    };
    setText("agentPolicyTitle", `「${name}」的 Agent 目录白名单`);
    setText("policyReadPathsLabel", `「${name}」可读目录白名单（每行一个绝对路径）`);
    setText("policyWritePathsLabel", `「${name}」可写目录白名单（默认留空＝禁止写入）`);
    if (saveAgentPolicyBtn) saveAgentPolicyBtn.textContent = `💾 保存「${name}」的目录白名单`;
    if (parentWorkspaceGuardLine) {
      parentWorkspaceGuardLine.textContent = `当前正在配置家长「${name}」（${mid}）的 Agent 目录白名单；敏感凭据目录（.ssh / machine.env / .agent-bridge-secure）永久禁访。`;
    }
    if (agentPolicyEditorMember !== mid) {
      agentPolicyEditorMember = "";
      agentPolicyDirty = false;
    }
    const entry = advancedUnlockToken ? agentPolicyCache[mid] : null;
    if (!entry || !entry.policy) {
      agentPolicyEditorMember = "";
      agentPolicyDirty = false;
      if (policyReadPathsInput) policyReadPathsInput.value = "";
      if (policyWritePathsInput) policyWritePathsInput.value = "";
      if (policyAllowNodeTasksCheck) policyAllowNodeTasksCheck.checked = false;
      setAgentPolicyEditable(false);
      if (agentPolicyStatusLine) {
        agentPolicyStatusLine.textContent = !advancedUnlockToken
          ? "请先解锁高级配置"
          : entry && entry.error
            ? `读取「${name}」的白名单失败：${entry.error}。请点击“重新读取成员配置”。`
            : `正在读取「${name}」的白名单…`;
      }
      if (advancedUnlockToken && !entry) loadAgentPolicy(mid);
      return;
    }
    const policy = entry.policy;
    if (agentPolicyEditorMember === mid && agentPolicyDirty) {
      setAgentPolicyEditable(!agentPolicySaving);
      return;
    }
    agentPolicyEditorMember = mid;
    if (policyAllowNodeTasksCheck) policyAllowNodeTasksCheck.checked = Boolean(policy.allow_node_tasks !== false);
    if (policyReadPathsInput) policyReadPathsInput.value = (policy.read_paths || []).join("\n");
    if (policyWritePathsInput) policyWritePathsInput.value = (policy.write_paths || []).join("\n");
    setAgentPolicyEditable(!agentPolicySaving);
    if (agentPolicyStatusLine) {
      const rc = (policy.read_paths || []).length;
      const wc = (policy.write_paths || []).length;
      agentPolicyStatusLine.textContent = `「${name}」已配置：可读 ${rc} 个目录 · 可写 ${wc} 个目录${wc === 0 ? "（默认只读）" : ""}`;
    }
  }

  [policyReadPathsInput, policyWritePathsInput, policyAllowNodeTasksCheck].forEach((el) => {
    if (el) el.addEventListener("input", () => {
      if (agentPolicyEditorMember) agentPolicyDirty = true;
    });
    if (el && el.type === "checkbox") el.addEventListener("change", () => {
      if (agentPolicyEditorMember) agentPolicyDirty = true;
    });
  });

  function clearNodeTasks() {
    nodeTasksVersion++;
    nodeTasksMember = null;
    nodeTasksList?.classList.add('hidden');
    nodeTasksList?.replaceChildren();
  }

  function heartbeatAge(checkedAt, stamp) {
    if (!Number.isSafeInteger(checkedAt) || !Number.isSafeInteger(stamp) ||
        stamp <= 0 || stamp > checkedAt) return '时间未确认';
    return checkedAt - stamp <= 60 ? '60 秒内' : '超过 60 秒';
  }

  async function refreshNodeTasks() {
    const member = getAdvTargetMemberObj();
    const grant = advancedUnlockToken;
    if (!nodeTasksList || !grant || member?.role !== 'parent') return;
    const version = ++nodeTasksVersion;
    nodeTasksMember = member.member_id;
    const current = () => version === nodeTasksVersion && grant === advancedUnlockToken &&
      nodeTasksMember === getAdvTargetMemberObj()?.member_id;
    nodeTasksList.classList.remove("hidden");
    nodeTasksList.textContent = "正在读取电脑端节点任务…";
    const card = (tag, text) => {
      const row = document.createElement('div'), badge = document.createElement('span');
      row.className = 'node-task-card'; badge.className = 'node-task-badge';
      badge.textContent = tag;
      row.append(badge, text);
      nodeTasksList.append(row);
    };
    try {
      const resp = await privateFetch(`/api/parent/node_tasks?member_id=${encodeURIComponent(member.member_id)}&limit=8`, {cache:'no-store'});
      if (!current()) return;
      if (resp.status === 401 || resp.status === 403) {
        nodeTasksList.textContent = '当前家长授权不足或已过期';
        return;
      }
      const d = resp.ok ? await resp.json().catch(() => null) : null;
      if (!current()) return;
      if (!resp.ok || d?.ok === false) {
        nodeTasksList.textContent = '任务来源暂不可用，无法确认状态';
        return;
      }
      const {active_sessions: active, online_presence: presence, recent_plans: plans} = d || {};
      if (d?.ok !== true || ![active, presence, plans].every(rows => Array.isArray(rows) &&
          rows.every(row => row && typeof row === 'object' && !Array.isArray(row)))) {
        nodeTasksList.textContent = '任务摘要不完整，无法确认状态';
        return;
      }
      nodeTasksList.replaceChildren();
      const hidePlans = d.plans_available === false;
      const empty = !active.length && !presence.length && (hidePlans || !plans.length);
      const summary = empty ? '本页暂无记录' : `未结束会话 ${active.length} · 心跳记录 ${presence.length}`;
      card('本页摘要', summary + (hidePlans ? ' · 计划归属未核实，不展示' : ` · 近期计划 ${plans.length}`));
      const ages = presence.map(p => heartbeatAge(d.checked_at, p.last_heartbeat_at));
      if (ages.length) {
        const counts = ['60 秒内', '超过 60 秒', '时间未确认'].map(label =>
          `${label} ${ages.filter(age => age === label).length} 条`);
        card('刷新时', counts.join(' · ') + '。心跳不代表在线或任务完成。');
      }
      active.slice(0, 4).forEach(s => card('未结束', s.project || `${s.runtime_id || 'agent'} · ${s.cwd || ''}`));
      presence.slice(0, 4).forEach((p, i) => card(ages[i], `${p.name || p.role || ''} ${p.project || p.cwd || ''}`));
      if (hidePlans) return;
      plans.slice(0, 4).forEach(pl => {
        const prog = pl.total_steps > 0 ? `${pl.done_steps}/${pl.total_steps}` : '无步骤';
        const doing = pl.in_progress?.length ? ` · 进行中：${pl.in_progress.join(' / ')}` : '';
        card(`计划 ${prog}`, `${pl.title || pl.plan_id}${doing}`);
      });
    } catch (_) {
      if (current()) nodeTasksList.textContent = '网络异常，无法读取电脑端节点任务';
    }
  }

  async function saveAgentPolicy() {
    const member = getAdvTargetMemberObj();
    if (!member || member.role !== "parent" || agentPolicySaving) return;
    const mid = agentPolicyEditorMember;
    if (!advancedUnlockToken || !mid || mid !== member.member_id || !agentPolicyCache[mid]?.policy) {
      if (agentPolicyStatusLine) agentPolicyStatusLine.textContent = "白名单尚未读取成功，未保存。请先重新读取成员配置。";
      return;
    }
    const name = member.display_name || mid;
    const token = advancedUnlockToken;
    const cache = agentPolicyCache;
    const readPaths = (policyReadPathsInput ? policyReadPathsInput.value : "")
      .split("\n").map((s) => s.trim()).filter(Boolean);
    const writePaths = (policyWritePathsInput ? policyWritePathsInput.value : "")
      .split("\n").map((s) => s.trim()).filter(Boolean);
    const allowNodeTasks = policyAllowNodeTasksCheck ? policyAllowNodeTasksCheck.checked : true;
    agentPolicySaving = mid;
    setAgentPolicyEditable(false);
    if (agentPolicyStatusLine) agentPolicyStatusLine.textContent = `正在保存「${name}」的目录白名单…`;
    let error = "";
    try {
      const resp = await privateFetch(`/api/household/members/${encodeURIComponent(mid)}/agent_policy`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Advanced-Token": token },
        body: JSON.stringify({
          read_paths: readPaths,
          write_paths: writePaths,
          allow_node_tasks: allowNodeTasks,
        }),
      });
      const d = await resp.json();
      if (token !== advancedUnlockToken || cache !== agentPolicyCache) return;
      if (!resp.ok || !d.ok || !d.agent_policy) {
        throw new Error(d.error || "请先解锁 6 位管理员密码");
      }
      // Invalidate any older read that could overwrite the saved value.
      delete agentPolicyRequests[mid];
      agentPolicyCache[mid] = { policy: d.agent_policy };
      if (agentPolicyEditorMember === mid) {
        agentPolicyDirty = false;
        agentPolicyEditorMember = "";
      }
      metaLine.textContent = `已保存「${name}」的 Agent 目录白名单`;
    } catch (err) {
      error = err.message || "网络错误";
      metaLine.textContent = `保存「${name}」的权限失败：${error}`;
    } finally {
      if (token === advancedUnlockToken && cache === agentPolicyCache) {
        agentPolicySaving = "";
        renderParentWorkspacePanel();
        const current = getAdvTargetMemberObj();
        if (current && current.member_id === mid && agentPolicyStatusLine) {
          agentPolicyStatusLine.textContent = error
            ? `保存「${name}」失败：${error}`
            : `已保存。${agentPolicyStatusLine.textContent}`;
        }
      }
    }
  }

  function updateResourceSiteChipStates() {
    if (!prefResourceSitesGrid) return;
    const allowCn = prefCnResourcesCheck ? prefCnResourcesCheck.checked : true;
    const allowOverseas = prefOverseasResourcesCheck ? prefOverseasResourcesCheck.checked : false;
    const childSafe = prefChildSafeCheck ? prefChildSafeCheck.checked : false;
    prefResourceSitesGrid.querySelectorAll(".site-chip").forEach((chip) => {
      const region = chip.dataset.region || "cn";
      const isChildSafe = chip.dataset.childSafe === "1";
      const cb = chip.querySelector("input.site-site-check");
      const regionBlocked = (region === "cn" && !allowCn) || (region === "overseas" && !allowOverseas);
      const childBlocked = childSafe && !isChildSafe;
      const locked = regionBlocked || childBlocked;
      chip.classList.toggle("is-locked", locked);
      chip.classList.toggle("is-child-blocked", childBlocked);
      chip.classList.toggle("is-checked", Boolean(cb && cb.checked && !locked));
      if (cb) {
        cb.disabled = locked;
      }
    });
    if (prefSitesPolicyHint) {
      if (childSafe) {
        prefSitesPolicyHint.textContent = "儿童安全限制已开启：仅保留 B站科普 / 央视网 / 科普中国 / 百度百科 等少儿友好来源";
      } else if (allowOverseas) {
        prefSitesPolicyHint.textContent = "已解锁国外站点（YouTube / 维基百科 / X），Pad 打开国外链接需确保已开启网络工具";
      } else if (!allowCn) {
        prefSitesPolicyHint.textContent = "已关闭国内与国外资源：回答将仅使用模型自身知识，不附带外部链接";
      } else {
        prefSitesPolicyHint.textContent = "国内站点 Pad 直连可用；国外站点需开启上方开关并具备网络工具";
      }
    }
  }

  function isAdminMemberObj(m) {
    if (!m) return false;
    if (String(m.role || "").toLowerCase() !== "parent") return false;
    const mid = String(m.member_id || "").trim().toLowerCase();
    const nm = String(m.display_name || m.name || "").trim().toLowerCase();
    return mid === "dad" || mid === "m_170ab32" || nm === "cedric" || nm === "爸爸";
  }

  const skillResources = document.getElementById("skillResources");
  const skillSummary = document.getElementById("skillSummary");
  const pedagogySummary = document.getElementById("pedagogySummary");
  const skillCatalog = document.getElementById("skillCatalog");
  async function loadSkills() {
    const grant = advancedUnlockToken;
    if (!grant) return;
    try {
      const response = await privateFetch("/api/household/skills");
      if (!response.ok) throw Error("unavailable");
      const {catalog, member, public: visitors, pedagogy} = await response.json();
      if (grant !== advancedUnlockToken) return;
      const rate = n => n === null ? "暂无样本" : Math.round(n * 1000) / 10 + "%";
      skillSummary.textContent = [
        "共享目录 · " + catalog.filter(s => s.state === "ready").length + " / " + catalog.length + " 项可用",
        "近 " + member.days + " 天成员任务 " + member.attempts + " 次，独立完成 " + rate(member.independent_rate),
        "求助 " + member.asks + " 次，重复求助 " + rate(member.repeat_rate),
        "公开模式另计 " + visitors.attempts + " 次"
      ].join("\n");
      if (pedagogySummary && pedagogy) {
        const trendLabel = {normal: "正常", watch: "观察", attention_suggested: "建议家长关注"}[pedagogy.trend_level] || pedagogy.trend_level;
        pedagogySummary.textContent =
          "儿童反代劳护栏（近 " + pedagogy.days + " 天）· 趋势：" + trendLabel +
          " · 对话 " + pedagogy.turns + " 轮 · 自主尝试 " + pedagogy.autonomous_attempts +
          " · 直接要答案 " + pedagogy.direct_answer_requests + " · 情感边界提醒 " +
          (pedagogy.affective_input_flags + pedagogy.affective_output_flags);
      }
      const state = {ready:"可用",blocked:"停用",missing:"未学习",invalid:"未通过校验",expired:"已到期"};
      const labels = {guide:"指导",knowledge:"知识",experience:"经验",practice:"练习",capability:"计算",conversion:"换算"};
      skillResources.textContent = catalog.filter(s => !s.measured)
        .map(s => s.name + " · " + labels[s.kind] + " · " + (state[s.state] || "不可用")).join("\n");
      skillCatalog.textContent = catalog.filter(s => s.measured).map(s => {
        const counts = member.by_skill[s.key];
        return s.name + " · " + (state[s.state] || "不可用") + " · 独立完成 " +
          (counts ? counts.independent + "/" + counts.attempts : "暂无样本") + "\n试问「" + s.example + "」";
      }).join("\n");
    } catch (_) {
      if (grant === advancedUnlockToken) {
        skillCatalog.textContent = "";
        skillResources.textContent = "";
        skillSummary.textContent = "暂时无法读取技能统计";
      }
    }
  }
  document.getElementById("refreshSkillCatalog").onclick = loadSkills;

  // Register once, not once per advanced unlock. The studio emits only on fallback.
  document.getElementById("experienceStudioRoot")?.addEventListener("xiaoshu:experience-speak", (ev) => {
    if (!advancedUnlockToken || !experienceStudio) return;
    const text = String(ev.detail?.segment?.text || "").trim();
    if (text && ev.detail?.mode === "speak_and_card") {
      sendJson({ type: "replay_tts", text, emotion: "happy" });
    }
  });

  function syncExperienceStudio() {
    const root = document.getElementById("experienceStudioRoot");
    if (!root) return;
    if (!advancedUnlockToken) {
      if (experienceStudio && typeof experienceStudio.destroy === "function") {
        experienceStudio.destroy();
      }
      experienceStudio = null;
      root.replaceChildren();
      return;
    }
    if (typeof mountExperienceUI !== "function") return;
    if (!experienceStudio) {
      experienceStudio = mountExperienceUI(root, {
        getAdvancedToken: () => advancedUnlockToken,
        getMemberId: () => activeMemberId,
        role: "parent",
        scene: "public_chat",
      });
    } else if (typeof experienceStudio.refresh === "function") {
      experienceStudio.refresh();
    }
  }

  function lockAdvancedConfig(notifyServer = false, reason = "manual_or_unspecified") {
    closeOperations?.();
    resetDeviceDirectory();
    broadcasts?.reset();
    window.xiaoshuRoleWorkflows?.clear();
    clearAgentPolicyCache();
    memberAdvancedPoliciesCache = {};
    setMemberPolicyStatus("");
    skillSummary.textContent = "";
    if (pedagogySummary) pedagogySummary.textContent = "";
    skillCatalog.textContent = "";
    skillResources.textContent = "";
    if (historyList) historyList.replaceChildren();
    relay?.cancel();
    clearStatusReply();
    const prevTok = advancedUnlockToken;
    advancedUnlockToken = "";
    clearNodeTasks();
    if (advancedUnlockTimer) {
      clearTimeout(advancedUnlockTimer);
      advancedUnlockTimer = null;
    }
    if (advancedConfigPanel) advancedConfigPanel.classList.add("hidden");
    syncExperienceStudio();
    if (advancedLockNowBtn) advancedLockNowBtn.classList.add("hidden");
    if (advancedConfigToggleBtn) advancedConfigToggleBtn.textContent = "🔐 解锁高级配置";
    if (notifyServer && prevTok) {
      privateFetch("/api/parent/advanced/lock", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Advanced-Token": prevTok },
        body: JSON.stringify({ advanced_token: prevTok, reason }),
      }).catch(() => {});
    }
  }

  const advancedCategories = document.getElementById("advancedCategories");

  function selectAdvancedCategory(key) {
    for (const button of advancedCategories.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.dataset.select === key));
    }
    for (const section of advancedConfigPanel.querySelectorAll("[data-category]")) {
      section.hidden = section.dataset.category !== key;
    }
  }
  advancedCategories?.addEventListener("click", event => {
    const key = event.target.closest("button")?.dataset.select;
    if (key && advancedUnlockToken) selectAdvancedCategory(key);
  });

  function unlockAdvancedConfigUI(token, ttlS, viaLabel) {
    clearStatusReply();
    clearNodeTasks();
    advancedUnlockToken = token || "";
    loadSkills();
    if (advancedUnlockTimer) clearTimeout(advancedUnlockTimer);
    advancedUnlockTimer = setTimeout(() => {
      lockAdvancedConfig(false);
      if (metaLine) metaLine.textContent = "高级配置已超时自动重锁";
    }, Math.max(60, Number(ttlS || 900)) * 1000);
    if (advancedConfigPanel) advancedConfigPanel.classList.remove("hidden");
    syncExperienceStudio();
    if (typeof activateDrawerTab === "function") activateDrawerTab("advanced");
    if (advancedLockNowBtn) advancedLockNowBtn.classList.remove("hidden");
    if (advancedConfigToggleBtn) advancedConfigToggleBtn.textContent = "🔓 已解锁高级配置";
    if (advancedUnlockStatusLine) {
      advancedUnlockStatusLine.textContent = viaLabel || "已通过验证";
    }
    if (advancedUnlockModal) advancedUnlockModal.classList.add("hidden");
    loadMemberAdvancedPolicies();
    renderParentWorkspacePanel();
    refreshVoiceprintStatus();
    window.xiaoshuRoleWorkflows?.load(privateFetch);
    selectAdvancedCategory("devices");
    advancedCategories.scrollIntoView({block: "start"});
    if (pendingVoiceprintOpen) {
      pendingVoiceprintOpen = false;
      showVoiceprintSection();
    }
  }

  window.addEventListener("xiaoshu-role-workflows-saved", () => {
    if (advancedUnlockToken) loadMemberAdvancedPolicies();
  });

  function selectAdvTargetMember(memberId) {
    if (!memberId) return;
    advSelectedMemberId = memberId;
    setMemberPolicyStatus("");
    if (advTargetMemberSelect) advTargetMemberSelect.value = memberId;
    if (advMemberPills) {
      advMemberPills.querySelectorAll(".config-member-pill").forEach((el) => {
        el.classList.toggle("is-selected", el.dataset.memberId === memberId);
      });
    }
    renderSelectedMemberAdvancedPolicy();
    renderParentWorkspacePanel();
  }

  function populateAdvMemberSelector() {
    if (!advTargetMemberSelect && !advMemberPills) return;
    const prev = advSelectedMemberId || activeMemberId;
    const exists = membersCache.some((m) => m.member_id === prev);
    advSelectedMemberId = exists ? prev : (membersCache[0] ? membersCache[0].member_id : activeMemberId);
    if (advTargetMemberSelect) {
      advTargetMemberSelect.innerHTML = "";
      membersCache.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.member_id;
        const roleLabel = isAdminMemberObj(m) ? "管理员" : (m.role === "parent" ? "家长" : (m.role === "child" ? "儿童" : "访客"));
        opt.textContent = `${m.display_name || m.member_id}（${roleLabel}）`;
        advTargetMemberSelect.appendChild(opt);
      });
      if (advSelectedMemberId) advTargetMemberSelect.value = advSelectedMemberId;
    }
    if (advMemberPills) {
      advMemberPills.innerHTML = "";
      membersCache.forEach((m) => {
        const btn = document.createElement("button");
        btn.type = "button";
        const roleLabel = isAdminMemberObj(m) ? "管理员" : (m.role === "parent" ? "家长" : (m.role === "child" ? "儿童" : "访客"));
        btn.className = `config-member-pill${m.member_id === advSelectedMemberId ? " is-selected" : ""}`;
        btn.dataset.memberId = m.member_id;
        btn.textContent = `${m.avatar_emoji || "👤"} ${m.display_name} · ${roleLabel}`;
        btn.addEventListener("click", () => selectAdvTargetMember(m.member_id));
        advMemberPills.appendChild(btn);
      });
    }
    renderParentWorkspacePanel();
  }

  function renderSelectedMemberAdvancedPolicy() {
    const mid = advSelectedMemberId || (advTargetMemberSelect ? advTargetMemberSelect.value : activeMemberId);
    const p = memberAdvancedPoliciesCache[mid];
    const memberObj = membersCache.find((m) => m.member_id === mid) || null;
    const canDesktop = p ? Boolean(p.desktop_agent_enabled) : isAdminMemberObj(memberObj);
    if (!p) return;

    if (advMemberDesktopAgentCheck) advMemberDesktopAgentCheck.checked = canDesktop;
    if (advMemberBackendSelect) {
      Array.from(advMemberBackendSelect.options).forEach((o) => {
        if (o.dataset && o.dataset.adminOnly === "1") {
          o.disabled = !canDesktop;
        }
      });
      const hasOpt = Array.from(advMemberBackendSelect.options).some((o) => o.value === p.cloud_backend && !o.disabled);
      advMemberBackendSelect.value = p.cloud_backend_override === false
        ? "inherit"
        : (hasOpt ? p.cloud_backend : (canDesktop ? "auto" : "local_qwen4"));
    }
    if (advMemberTtsSelect) {
      const hasTts = Array.from(advMemberTtsSelect.options).some((o) => o.value === p.tts_engine_mode);
      advMemberTtsSelect.value = hasTts ? p.tts_engine_mode : "auto";
    }
    if (advMemberBudgetInput) advMemberBudgetInput.value = String(p.cloud_turn_budget ?? 40);
    if (advMemberVisionCheck) advMemberVisionCheck.checked = Boolean(p.vision_cloud_consent);
    if (advPublicSkillCheck) advPublicSkillCheck.checked = p.public_skill_enabled === true;
    if (advPublicMethodCheck) advPublicMethodCheck.checked = p.public_method_enabled === true;
    if (advPublicCoachCheck) advPublicCoachCheck.checked = p.public_coach_enabled === true;
    if (advMemberLookupCheck) advMemberLookupCheck.checked = Boolean(p.cloud_lookup_enabled);

    if (advDesktopCliSection) {
      advDesktopCliSection.classList.toggle("is-locked-non-admin", !canDesktop);
      [codexSandboxSelect, cursorExecModeSelect, agentWorkspaceSelect, codexTrustMcpCheck, cursorApproveMcpsCheck].forEach((el) => {
        if (el) el.disabled = !canDesktop;
      });
    }
    if (advDesktopCliNote) {
      advDesktopCliNote.textContent = canDesktop
        ? `已为【${memberObj ? memberObj.display_name : mid}】开放电脑端编程 Agent，可独立配置沙箱、MCP 与工作目录`
        : `【${memberObj ? memberObj.display_name : mid}】当前未开放编程 Agent（勾选上方「允许该成员使用电脑端编程 Agent」即可按需开放）`;
    }
    if (canDesktop) {
      if (codexSandboxSelect && p.codex_sandbox_mode) codexSandboxSelect.value = p.codex_sandbox_mode;
      if (codexTrustMcpCheck) codexTrustMcpCheck.checked = Boolean(p.codex_trust_mcp);
      if (cursorExecModeSelect && p.cursor_exec_mode) cursorExecModeSelect.value = p.cursor_exec_mode;
      if (cursorApproveMcpsCheck) cursorApproveMcpsCheck.checked = Boolean(p.cursor_approve_mcps);
      if (agentWorkspaceSelect && p.agent_workspace_dir) {
        const hasWs = Array.from(agentWorkspaceSelect.options).some((o) => o.value === p.agent_workspace_dir);
        if (hasWs) agentWorkspaceSelect.value = p.agent_workspace_dir;
      }
    }
    if (advMemberPolicyHint) {
      const mName = memberObj ? memberObj.display_name : mid;
      advMemberPolicyHint.textContent = `当前正在编辑【${mName}】的独立策略 · 实际生效后端=${p.resolved_cloud_backend} · 实际 TTS=${p.resolved_tts_engine_mode}`;
    }
  }

  var memberPolicyLoadSeq = 0;
  var memberPolicySaveQueue = Promise.resolve();
  var memberPolicyPending = 0;

  function setMemberPolicyStatus(text) {
    const el = document.getElementById("advMemberSaveStatus");
    if (el) el.textContent = text;
  }

  async function loadMemberAdvancedPolicies() {
    populateAdvMemberSelector();
    const token = advancedUnlockToken;
    if (!token) return;
    const seq = ++memberPolicyLoadSeq;
    try {
      if (memberPolicyPending) await memberPolicySaveQueue;
      const resp = await privateFetch("/api/parent/advanced/member_policies", { cache: "no-store" });
      const data = await resp.json();
      if (token !== advancedUnlockToken || seq !== memberPolicyLoadSeq) return;
      if (!resp.ok || !data || !data.ok || !data.policies) {
        throw new Error((data && data.error) || `HTTP ${resp.status}`);
      }
      memberAdvancedPoliciesCache = data.policies;
      renderSelectedMemberAdvancedPolicy();
    } catch (err) {
      if (token === advancedUnlockToken && seq === memberPolicyLoadSeq) {
        setMemberPolicyStatus(`读取成员配置失败：${err.message || "网络错误"}。请点击“重新读取成员配置”。`);
      }
    }
  }

  async function reloadSelectedMemberSettings() {
    if (!advancedUnlockToken) return;
    setMemberPolicyStatus("正在读取成员配置…");
    const member = getAdvTargetMemberObj();
    if (member && member.role === "parent" && !agentPolicySaving) {
      if (agentPolicyEditorMember === member.member_id) {
        agentPolicyDirty = false;
        agentPolicyEditorMember = "";
      }
      delete agentPolicyCache[member.member_id];
      loadAgentPolicy(member.member_id, true);
      renderParentWorkspacePanel();
    }
    await loadMemberAdvancedPolicies();
    const el = document.getElementById("advMemberSaveStatus");
    if (el && el.textContent === "正在读取成员配置…") el.textContent = "已读取已保存的成员配置。";
  }

  function memberPolicyFieldValue(field) {
    const el = field.el;
    if (field.kind === "check") return Boolean(el.checked);
    if (field.kind === "number") return Number(el.value || 0);
    return el.value;
  }

  function saveSelectedMemberAdvancedPolicy(event) {
    const mid = advSelectedMemberId || (advTargetMemberSelect ? advTargetMemberSelect.value : "");
    const token = advancedUnlockToken;
    if (!mid || !token) return;
    const target = event && (event.currentTarget || event.target);
    const field = memberPolicyFields.concat(memberCliPolicyFields).find((f) => f.el && f.el === target);
    if (!field) return;
    const memberObj = membersCache.find((m) => m.member_id === mid) || null;
    const name = memberObj ? memberObj.display_name : mid;
    if (!memberAdvancedPoliciesCache[mid]) {
      setMemberPolicyStatus(`「${name}」的配置尚未读取，未保存。请重新读取成员配置。`);
      loadMemberAdvancedPolicies();
      return;
    }
    if (field.cli && !memberAdvancedPoliciesCache[mid].desktop_agent_enabled) return;
    const body = { [field.key]: memberPolicyFieldValue(field) };
    memberPolicyLoadSeq++;
    memberPolicyPending++;
    setMemberPolicyStatus(`正在保存「${name}」的配置…`);
    memberPolicySaveQueue = memberPolicySaveQueue.then(async () => {
      try {
        if (token !== advancedUnlockToken) throw new Error("高级解锁已失效");
        const resp = await privateFetch(`/api/parent/advanced/member_policies/${encodeURIComponent(mid)}`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Advanced-Token": token },
          body: JSON.stringify(body),
        });
        const data = await resp.json();
        if (token !== advancedUnlockToken) return;
        if (resp.status === 403) {
          lockAdvancedConfig(false);
          if (metaLine) metaLine.textContent = "高级配置锁已过期，请重新解锁";
          return;
        }
        if (!resp.ok || !data || !data.ok || !data.policy) {
          throw new Error((data && data.error) || `HTTP ${resp.status}`);
        }
        memberAdvancedPoliciesCache[mid] = data.policy;
        if (memberPolicyPending === 1) renderSelectedMemberAdvancedPolicy();
        setMemberPolicyStatus(`已保存「${name}」的配置`);
        if (metaLine) metaLine.textContent = `已保存【${name}】的独立高级配置`;
      } catch (err) {
        if (token === advancedUnlockToken) {
          if (memberPolicyPending === 1) renderSelectedMemberAdvancedPolicy();
          setMemberPolicyStatus(`保存「${name}」失败：${err.message || "网络错误"}。请重新读取配置确认当前状态。`);
        }
      } finally {
        memberPolicyPending--;
      }
    });
    return memberPolicySaveQueue;
  }

  const memberPolicyFields = [
    { el: advMemberBackendSelect, key: "cloud_backend" },
    { el: advMemberTtsSelect, key: "tts_engine_mode" },
    { el: advMemberBudgetInput, key: "cloud_turn_budget", kind: "number" },
    { el: advMemberVisionCheck, key: "vision_cloud_consent", kind: "check" },
    { el: advMemberLookupCheck, key: "cloud_lookup_enabled", kind: "check" },
    { el: advPublicCoachCheck, key: "public_coach_enabled", kind: "check" },
    { el: advPublicMethodCheck, key: "public_method_enabled", kind: "check" },
    { el: advPublicSkillCheck, key: "public_skill_enabled", kind: "check" },
    { el: advMemberDesktopAgentCheck, key: "desktop_agent_enabled", kind: "check" },
  ];

  const memberCliPolicyFields = [
    { el: codexSandboxSelect, key: "codex_sandbox_mode", cli: true },
    { el: codexTrustMcpCheck, key: "codex_trust_mcp", kind: "check", cli: true },
    { el: cursorExecModeSelect, key: "cursor_exec_mode", cli: true },
    { el: cursorApproveMcpsCheck, key: "cursor_approve_mcps", cli: true },
    { el: agentWorkspaceSelect, key: "agent_workspace_dir", cli: true },
  ];

  if (advTargetMemberSelect) {
    advTargetMemberSelect.addEventListener("change", () => {
      selectAdvTargetMember(advTargetMemberSelect.value);
    });
  }
  memberPolicyFields.forEach((field) => {
    if (field.el) field.el.addEventListener("change", saveSelectedMemberAdvancedPolicy);
  });
  const advMemberReloadBtn = document.getElementById("advMemberReloadBtn");
  if (advMemberReloadBtn) advMemberReloadBtn.addEventListener("click", reloadSelectedMemberSettings);

  function syncAdvancedGateVisibility() {
    const active = membersCache.find((m) => m.member_id === activeMemberId) || null;
    const isAdmin = isAdminMemberObj(active);
    if (advancedGateBar) {
      advancedGateBar.classList.toggle("hidden", !isAdmin);
    }
    const advancedTabBtn = document.getElementById("advancedTabBtn");
    if (advancedTabBtn) {
      advancedTabBtn.classList.toggle("hidden", !isAdmin);
      if (!isAdmin && advancedTabBtn.classList.contains("is-active")) {
        activateDrawerTab("daily");
      }
    }
    if (!isAdmin) {
      lockAdvancedConfig(Boolean(advancedUnlockToken), "non_admin_member");
      if (advancedUnlockModal) advancedUnlockModal.classList.add("hidden");
    }
  }

  function renderConfigMemberBar() {
    syncAdvancedGateVisibility();
    if (!configMemberBar || !configMemberPills) return;
    const active = getActiveMemberObj();
    const isParent = active && active.role === "parent";
    if (!isParent || membersCache.length <= 1) {
      configMemberBar.classList.add("hidden");
      configTargetMemberId = activeMemberId;
      return;
    }
    configMemberBar.classList.remove("hidden");
    if (!configTargetMemberId || !membersCache.some((m) => m.member_id === configTargetMemberId)) {
      configTargetMemberId = activeMemberId;
    }
    configMemberPills.innerHTML = "";
    membersCache.forEach((m) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `config-member-pill${m.member_id === configTargetMemberId ? " is-selected" : ""}`;
      btn.dataset.memberId = m.member_id;
      btn.textContent = `${m.avatar_emoji || "👤"} ${m.display_name}`;
      btn.addEventListener("click", () => {
        configTargetMemberId = m.member_id;
        renderConfigMemberBar();
        applyMemberAiPrefs(m.ai_prefs || {}, m.display_name, m.member_id);
        if (memberUiProfileSelect && m.ui_profile) {
          memberUiProfileSelect.value = m.ui_profile;
        }
      });
      configMemberPills.appendChild(btn);
    });
  }

  function applyMemberAiPrefs(prefs, memberName = "", targetMemberId = "") {
    const p = prefs || {};
    const effTargetId = targetMemberId || configTargetMemberId || activeMemberId;
    const isForActiveChat = effTargetId === activeMemberId;
    const maxRecS = Math.max(15, Math.min(90, Number(p.max_record_s) || 20));
    const maxInChars = Math.max(120, Math.min(1500, Number(p.max_input_chars) || 240));
    const depth = DEPTH_SLIDER_VALUES.includes(p.reasoning_depth) ? p.reasoning_depth : "balanced";
    const depthIdx = DEPTH_SLIDER_VALUES.indexOf(depth);
    const outLen = OUTPUT_LENGTH_VALUES.includes(p.output_length_mode) ? p.output_length_mode : "auto";
    const outLenIdx = OUTPUT_LENGTH_VALUES.indexOf(outLen);
    if (isForActiveChat) {
      currentMaxRecordMs = maxRecS * 1000;
      if (textInput) textInput.maxLength = maxInChars;
      if (quickKeyboardInput) quickKeyboardInput.maxLength = maxInChars;
    }
    if (aiPrefsHeading && memberName) {
      const activeObj = getActiveMemberObj();
      const suffix = !isForActiveChat && activeObj ? `（当前对话仍为「${activeObj.display_name}」）` : "";
      aiPrefsHeading.textContent = `🧠 正在配置「${memberName}」推理与资源偏好${suffix}`;
    }
    if (prefMemoryMode) prefMemoryMode.value = p.memory_mode || "explicit";
    if (prefToneStyle && p.tone_style) prefToneStyle.value = p.tone_style;
    if (prefCustomToneNote) prefCustomToneNote.value = p.custom_tone_note || "";
    if (prefMaxRecordSlider) prefMaxRecordSlider.value = String(maxRecS);
    if (prefMaxRecordVal) prefMaxRecordVal.textContent = `${maxRecS} 秒`;
    if (prefMaxInputSlider) prefMaxInputSlider.value = String(maxInChars);
    if (prefMaxInputVal) prefMaxInputVal.textContent = `${maxInChars} 字`;
    if (prefReasoningDepthSlider) prefReasoningDepthSlider.value = String(depthIdx);
    if (prefReasoningDepthVal) prefReasoningDepthVal.textContent = DEPTH_SLIDER_LABELS[depth] || depth;
    if (prefOutputLengthSlider) prefOutputLengthSlider.value = String(outLenIdx);
    if (prefOutputLengthVal) prefOutputLengthVal.textContent = OUTPUT_LENGTH_LABELS[outLen] || outLen;
    if (prefWebSearchCheck) prefWebSearchCheck.checked = Boolean(p.web_search_enabled);
    if (prefRecommendLinksCheck) prefRecommendLinksCheck.checked = Boolean(p.recommend_links_enabled);
    if (prefCnResourcesCheck) prefCnResourcesCheck.checked = p.cn_resources_enabled !== false;
    if (prefOverseasResourcesCheck) prefOverseasResourcesCheck.checked = Boolean(p.overseas_resources_enabled);
    if (prefChildSafeCheck) prefChildSafeCheck.checked = Boolean(p.child_safe_filter_enabled);

    if (prefResourceSitesGrid) {
      const selectedSites = new Set(
        Array.isArray(p.resource_sites)
          ? p.resource_sites
          : Array.isArray(p.cn_video_sites)
          ? p.cn_video_sites
          : ["bilibili", "cctv", "kepuchina", "baike"]
      );
      prefResourceSitesGrid.querySelectorAll("input.site-site-check").forEach((cb) => {
        cb.checked = selectedSites.has(cb.value);
      });
      updateResourceSiteChipStates();
    }
  }

  async function saveCurrentMemberAiPrefs() {
    const maxRecS = prefMaxRecordSlider ? Number(prefMaxRecordSlider.value) : 20;
    const maxInChars = prefMaxInputSlider ? Number(prefMaxInputSlider.value) : 240;
    const depthIdx = prefReasoningDepthSlider ? Number(prefReasoningDepthSlider.value) : 1;
    const depth = DEPTH_SLIDER_VALUES[depthIdx] || "balanced";
    const outLenIdx = prefOutputLengthSlider ? Number(prefOutputLengthSlider.value) : 0;
    const outLen = OUTPUT_LENGTH_VALUES[outLenIdx] || "auto";
    const webSearch = prefWebSearchCheck ? prefWebSearchCheck.checked : false;
    const recLinks = prefRecommendLinksCheck ? prefRecommendLinksCheck.checked : false;
    const cnRes = prefCnResourcesCheck ? prefCnResourcesCheck.checked : true;
    const overseasRes = prefOverseasResourcesCheck ? prefOverseasResourcesCheck.checked : false;
    const childSafe = prefChildSafeCheck ? prefChildSafeCheck.checked : false;
    const sites = [];
    if (prefResourceSitesGrid) {
      prefResourceSitesGrid.querySelectorAll("input.site-site-check").forEach((cb) => {
        if (cb.checked) sites.push(cb.value);
      });
    }
    const patch = {
      max_record_s: maxRecS,
      max_input_chars: maxInChars,
      memory_mode: prefMemoryMode?.value || "explicit",
      tone_style: prefToneStyle?.value || "",
      custom_tone_note: (prefCustomToneNote?.value || "").trim().slice(0, 120),
      reasoning_depth: depth,
      output_length_mode: outLen,
      web_search_enabled: webSearch,
      recommend_links_enabled: recLinks,
      cn_resources_enabled: cnRes,
      overseas_resources_enabled: overseasRes,
      child_safe_filter_enabled: childSafe,
      resource_sites: sites,
    };
    const targetId = configTargetMemberId || activeMemberId;
    const targetObj = membersCache.find((m) => m.member_id === targetId) || getActiveMemberObj();
    applyMemberAiPrefs(patch, targetObj ? targetObj.display_name : "", targetId);
    try {
      const resp = await privateFetch(`/api/household/members/${encodeURIComponent(targetId)}/ai_prefs`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      if (resp.status === 403) {
        const lockHint = "🔒 请先点击锁图标或解锁管理员口令后再保存成员配置";
        if (metaLine) metaLine.textContent = lockHint;
        const saveHint = document.getElementById("aiPrefsSaveHint");
        if (saveHint) saveHint.textContent = lockHint;
        return;
      }
      const d = await resp.json();
      if (resp.ok && d.ok && Array.isArray(d.members)) {
        applyMembers(d.members, targetId === activeMemberId ? (d.member || null) : null);
        renderConfigMemberBar();
        if (metaLine) {
          metaLine.textContent = `已保存「${targetObj ? targetObj.display_name : targetId}」配置（${DEPTH_SLIDER_LABELS[depth]} / 输出${OUTPUT_LENGTH_LABELS[outLen]} / ${sites.length}个站点）`;
        }
      }
    } catch (_) {}
    sendJson({ type: "set_ai_prefs", member_id: targetId, ai_prefs: patch });
  }

  const MEMBER_THEMES_STORAGE_KEY = "xiaoshu_member_themes_v1";
  const VALID_THEMES = ["storybook", "sanctuary", "aurora", "warmtea"];
  const THEME_META_COLORS = {
    storybook: "#e7f8ef",
    sanctuary: "#f3efe9",
    aurora: "#0c1222",
    warmtea: "#f5eedd",
  };

  function loadMemberThemePrefs() {
    try {
      const raw = localStorage.getItem(MEMBER_THEMES_STORAGE_KEY);
      const parsed = raw ? JSON.parse(raw) : {};
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch (_) {
      return {};
    }
  }

  function saveMemberThemePref(memberId, pref) {
    if (!memberId) return;
    try {
      const map = loadMemberThemePrefs();
      if (!pref || pref === "auto") {
        delete map[memberId];
      } else if (VALID_THEMES.includes(pref)) {
        map[memberId] = pref;
      }
      localStorage.setItem(MEMBER_THEMES_STORAGE_KEY, JSON.stringify(map));
    } catch (_) {}
  }

  function resolveAutoThemeForMember(member, uiProfile) {
    const id = String((member && member.member_id) || "").toLowerCase();
    const name = String((member && member.display_name) || "");
    const role = String((member && member.role) || "").toLowerCase();
    const prof = uiProfile || (member && member.ui_profile) || currentUiProfile || "parent_pro";
    if (role === "child" || prof === "child_easy") return "storybook";
    if (role === "guest" || /[爷奶公婆老]|长辈|访客/.test(name)) return "warmtea";
    if (id === "mom" || name.includes("妈") || prof === "hold_to_talk") return "sanctuary";
    return "aurora";
  }

  function applyMemberTheme(member, uiProfile, explicitPref) {
    const m = member || getActiveMemberObj();
    const mId = (m && m.member_id) || activeMemberId || "";
    const savedMap = loadMemberThemePrefs();
    const pref = explicitPref !== undefined ? explicitPref : (savedMap[mId] || "auto");
    const resolved = VALID_THEMES.includes(pref) ? pref : resolveAutoThemeForMember(m, uiProfile);
    document.body.dataset.theme = resolved;
    if (memberThemeSelect) {
      memberThemeSelect.value = VALID_THEMES.includes(pref) ? pref : "auto";
    }
    const metaTheme = document.querySelector('meta[name="theme-color"]');
    if (metaTheme && THEME_META_COLORS[resolved]) {
      metaTheme.setAttribute("content", THEME_META_COLORS[resolved]);
    }
  }

  // Apply the active member's saved TTS voice + embodied avatar + UI profile + personal AI prefs.
  function applyMemberPrefs(msg) {
    const member = (msg && msg.active_member) || getActiveMemberObj();
    const voice = (msg && (msg.tts_voice || msg.voice)) || (member && (member.tts_voice || member.voice_pref)) || "";
    const avatar = (msg && msg.avatar_id) || (member && member.avatar_id) || "xiaoshu";
    const uiProfile = (msg && msg.ui_profile) || (member && member.ui_profile) || "parent_pro";
    const aiPrefs = (msg && msg.ai_prefs) || (member && member.ai_prefs) || null;
    configTargetMemberId = activeMemberId;
    if (voice) syncVoiceSelect(voice);
    applyAvatar(avatar);
    applyUiProfile(uiProfile);
    applyMemberTheme(member, uiProfile);
    renderConfigMemberBar();
    if (aiPrefs) applyMemberAiPrefs(aiPrefs, member ? member.display_name : "", activeMemberId);
    renderParentWorkspacePanel();
    if (memberPrefHint && member && member.display_name) {
      memberPrefHint.textContent = "音色、形象、视觉主题与界面模式会自动保存到「" + member.display_name + "」";
    }
  }

  function applyMembers(members, activeMember) {
    if (Array.isArray(members)) {
      membersCache = members;
    }
    if (activeMember && activeMember.member_id) {
      activeMemberId = activeMember.member_id;
      selectedVoiceprintMemberId = activeMemberId;
      try { localStorage.setItem("xiaoshu_member_id", activeMemberId); } catch (_) {}
    }
    if (memberSelect) {
      memberSelect.innerHTML = "";
      membersCache.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.member_id;
        opt.textContent = `${m.avatar_emoji || "🌱"} ${m.display_name}`;
        if (m.member_id === activeMemberId) opt.selected = true;
        memberSelect.appendChild(opt);
      });
    }
    if (voiceprintMemberSelect) {
      const keepId = membersCache.some((m) => m.member_id === selectedVoiceprintMemberId)
        ? selectedVoiceprintMemberId
        : activeMemberId;
      selectedVoiceprintMemberId = keepId;
      voiceprintMemberSelect.innerHTML = "";
      membersCache.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.member_id;
        opt.textContent = `${m.avatar_emoji || "🌱"} ${m.display_name} (${m.role === "parent" ? "家长" : m.role === "child" ? "儿童" : "访客"})`;
        if (m.member_id === keepId) opt.selected = true;
        voiceprintMemberSelect.appendChild(opt);
      });
      updateVoiceprintButtonLabels();
    }
    renderParentWorkspacePanel();
  }


  const SATELLITE_KINDS = new Set(["pad", "phone", "desktop"]);

  function detectSatelliteKind() {
    const params = new URLSearchParams(location.search);
    const forced = String(params.get("kind") || "").trim().toLowerCase();
    if (SATELLITE_KINDS.has(forced)) return forced;
    const ua = navigator.userAgent || "";
    const shortSide = Math.min(screen.width || 0, screen.height || 0);
    const androidTablet = /Android/i.test(ua) && !/Mobile/i.test(ua);
    const namedPad = /iPad|Tablet|Pad|ROD-W09|HNROD/i.test(ua);
    const mobile = /Android|iPhone|iPad|Mobile|Tablet/i.test(ua);
    if (namedPad || androidTablet || (mobile && shortSide >= 600)) return "pad";
    if (mobile) return "phone";
    return "desktop";
  }

  function loadSatelliteBodyId(kind) {
    const key = "xiaoshu_body_id";
    const prefix = `${kind}-`;
    try {
      const existing = String(localStorage.getItem(key) || "").trim();
      if (/^[a-z0-9._-]{4,64}$/i.test(existing) && existing.toLowerCase().startsWith(prefix)) return existing;
      const generated = `${kind}-${Math.random().toString(16).slice(2, 10)}`;
      localStorage.setItem(key, generated);
      return generated;
    } catch (_) {
      return `${kind}-local`;
    }
  }

  function loadSatelliteRoom(kind) {
    const params = new URLSearchParams(location.search);
    const forced = String(params.get("room") || "").trim().slice(0, 40);
    if (forced) {
      try { localStorage.setItem("xiaoshu_room", forced); } catch (_) {}
      return forced;
    }
    try {
      const saved = String(localStorage.getItem("xiaoshu_room") || "").trim().slice(0, 40);
      if (saved) return saved;
    } catch (_) {}
    return kind === "desktop" ? "study" : "living_room";
  }

  const satelliteKind = detectSatelliteKind();
  const satelliteBodyId = loadSatelliteBodyId(satelliteKind);
  const satelliteRoom = loadSatelliteRoom(satelliteKind);

  relay = window.setupStatusRelay?.({
    token: () => advancedUnlockToken, send: sendJson, unlock: unlockPlaybackAudio,
    busy: () => recording || startingRecording || enrollVoiceprintBtn?.disabled || isPlaybackActive(),
  });
  broadcasts = window.setupBroadcast?.({
    getToken: () => advancedUnlockToken,
    send: sendJson,
    busy: () => recording || startingRecording || enrollVoiceprintBtn?.disabled || isPlaybackActive(),
  });
  const locationLabel = document.getElementById("broadcastLocation");
  if (locationLabel) locationLabel.textContent = `房间：${satelliteRoom}`;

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
        playback_receipts: 1,
        broadcast_muted: broadcasts?.muted(),
        body_id: satelliteBodyId,
        satellite_kind: satelliteKind,
        kind: satelliteKind,
        room: satelliteRoom,
      }));
    };

    ws.onclose = () => {
      lockAdvancedConfig(true, "websocket_disconnected");
      clearPersonalAccess();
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
        case "status_relay":
          relay?.receive(msg);
          break;
        case "household_broadcast":
          broadcasts?.receive(msg);
          break;
        case "satellite_registered":
          if (msg.satellite && msg.satellite.kind) {
            connText.textContent = `已连接小树 · ${msg.satellite.kind}`;
          }
          break;
        case "identity_result":
          if (msg.member_id === activeMemberId) {
            if (idDialog.open) idResult.textContent = msg.text;
            metaLine.textContent = msg.text;
            showVoiceprintToast(msg.text);
          }
          break;
        case "portrait_result":
          if (personalKey && msg.member_id === activeMemberId && portraitDialog.open) {
            portraitResult.textContent = msg.text;
          }
          break;
        case "memory_draft_result":
          if (personalKey) metaLine.textContent = msg.text;
          break;
        case "privacy_changed":
          if (msg.member_id === activeMemberId) {
            privacyLocked = Boolean(msg.privacy_locked);
            updatePublicModeBanner();
          }
          break;
        case "personal_access": {
          if (msg.member_id && msg.member_id !== activeMemberId) break;
          if (typeof msg.privacy_locked === "boolean") privacyLocked = msg.privacy_locked;
          if (!msg.enabled) {
            lockAdvancedConfig(true, msg.identity_lock ? "identity_lock" : "manual_or_unspecified");
            stopPlayback();
          }
          clearPersonalAccess();
          if (msg.enabled && msg.history_token && msg.member_id === activeMemberId) {
            personalKey = msg.history_token;
            if (msg.memory_draft && msg.draft_ms > 0 && !document.hidden) {
              draftGrant = personalKey;
              draftMember = activeMemberId;
              draftText.textContent = `${getActiveMemberObj()?.display_name || activeMemberId}：${msg.memory_draft}`;
              draftDialog.showModal();
              draftTimer = setTimeout(() => closeDraft(), msg.draft_ms);
            }
            portraitOpen.hidden = false;
            personalLock.textContent = "🔓";
            personalLock.title = "结束个人对话";
            personalLock.setAttribute("aria-label", personalLock.title);
            updatePublicModeBanner();
            const mins = Math.max(1, Math.round((msg.expires_in_s || 7200) / 60));
            metaLine.textContent = `个人对话已开启 · ${mins} 分钟有效`;
            botBubble.textContent = "可以继续刚才的话题，也可以问我记得什么。";
            hydrateChatHistoryForMember(activeMemberId);
            personalTimer = setTimeout(() => {
              stopPlayback();
              clearPersonalAccess();
              sendJson({ type: "lock_member", end_only: true });
            }, msg.expires_in_s * 1000);
          } else {
            metaLine.textContent = privacyLocked ? "安全锁已开启 · 当前仅公开聊天" : "个人授权已结束";
          }
          break;
        }
        case "ready": {
          privacyLocked = Boolean(msg.privacy_locked);
          publicOnly = Boolean(msg.public_only);
          clearPersonalAccess();
          connText.textContent = msg.fast_llm_ok ? "小树在线（MI50 就绪）" : "小树在线（本地模型未就绪）";
          voiceSelect.innerHTML = "";
          (msg.voices || []).forEach((v) => {
            const opt = document.createElement("option");
            opt.value = v;
            opt.textContent = v;
            if (v === msg.voice) opt.selected = true;
            voiceSelect.appendChild(opt);
          });
          if (msg.tts_speed) currentTtsSpeed = msg.tts_speed;
          syncCodexModelOptions(msg.cloud_backends, msg.controls && msg.controls.codex_model);
          const freehandHint = document.getElementById("freehandSetupHint");
          const freehand = msg.cloud_backends?.freehand_cli;
          if (freehandHint && freehand) {
            freehandHint.hidden = freehand.ready;
            freehandHint.textContent = !freehand.installed
              ? "未找到 Freehand，请检查服务端的 XIAOSHU_FREEHAND_BIN。"
              : !freehand.ready
                ? "未检测到凭据。请在电脑端用服务账号运行 freehand login（ChatGPT）或 freehand login openai（API 密钥），完成后刷新页面。"
                : "";
          }
          applyControls(msg.controls);
          // The server binds its default member before our hello restores this Pad's stored member,
          // so keep the stored member id here; hello's member_updated / member_prefs syncs prefs next.
          applyMembers(msg.members, null);
          if (Array.isArray(msg.avatars) && msg.avatars.length > 0) {
            avatarPresets = msg.avatars;
          }
          renderAvatarPicker();
          if (msg.active_member && msg.active_member.member_id === activeMemberId) {
            applyMemberPrefs(msg);
          }
          hydrateChatHistoryForMember(activeMemberId);
          renderMeter(msg.meter);
          if (!isPlaybackActive() && !recording) {
            setVisualState("idle", "happy");
          }
          break;
        }
        case "member_prefs": {
          if (!msg.active_member || msg.active_member.member_id === activeMemberId) {
            applyMembers(msg.members, msg.active_member || null);
            applyMemberPrefs(msg);
          }
          break;
        }
        case "voice_updated": {
          if (!msg.member_id || msg.member_id === activeMemberId) {
            syncVoiceSelect(msg.tts_voice || msg.voice);
          }
          if (Array.isArray(msg.members)) membersCache = msg.members;
          break;
        }
        case "avatar_updated": {
          if (!msg.member_id || msg.member_id === activeMemberId) {
            applyAvatar(msg.avatar_id);
            const prefHint = document.getElementById("memberPrefHint");
            const matched = avatarPresets.find((p) => p.id === msg.avatar_id);
            if (prefHint && matched) {
              prefHint.textContent = `已自动保存「${matched.label}」形象到当前成员`;
            }
          }
          if (Array.isArray(msg.members)) membersCache = msg.members;
          break;
        }
        case "ui_profile_updated": {
          if (Array.isArray(msg.members)) applyMembers(msg.members, null);
          if (!msg.member_id || msg.member_id === activeMemberId) {
            applyUiProfile(msg.ui_profile);
          }
          break;
        }
        case "ai_prefs_updated": {
          if (Array.isArray(msg.members)) applyMembers(msg.members, null);
          if (!msg.member_id || msg.member_id === activeMemberId) {
            const cur = getActiveMemberObj();
            applyMemberAiPrefs(msg.ai_prefs, cur ? cur.display_name : "");
          }
          break;
        }
        case "member_updated": {
          privacyLocked = Boolean(msg.privacy_locked);
          publicOnly = Boolean(msg.public_only);
          lockAdvancedConfig(true, "member_switch");
          stopPlayback();
          clearPersonalAccess();
          applyMembers(msg.members, msg.active_member);
          updatePublicModeBanner();
          applyMemberPrefs(msg);
          if (memberPill) memberPill.classList.remove("needs-confirm");
          const name = msg.active_member ? msg.active_member.display_name : activeMemberId;
          const turns = msg.context_turns || 0;
          if (msg.via === "voiceprint") {
            const profLabel = UI_PROFILE_LABELS[currentUiProfile] || currentUiProfile;
            metaLine.textContent = `当前说话人可能是 ${name}，已切换为${profLabel}，个人记忆已锁定。`;
            showVoiceprintToast(`当前可能是 ${name} · 公开模式`);
          } else {
            metaLine.textContent = `已切换成员：${name}（已载入近期 ${turns} 轮上下文）`;
            userBubble.classList.add("hidden");
            botBubble.textContent = `你好呀 ${name}！现在由小树陪你聊，你想聊什么都可以哦。`;
            renderCard(null);
            liveTurnArchived = true;
            hydrateChatHistoryForMember(activeMemberId);
          }
          if (!parentDrawer.classList.contains("hidden")) {
            refreshHouseholdStatus();
            refreshVoiceprintStatus();
          }
          break;
        }
        case "speaker_uncertain": {
          if (msg.retained_unlock) {
            metaLine.textContent = "这一句未能确认说话人，本轮仅提供日常对话和本地只读查询；原有解锁已保留。";
            break;
          }
          if (memberPill) memberPill.classList.add("needs-confirm");
          metaLine.textContent = familyDailyModeEnabled && ["parent", "child"].includes(getActiveMemberObj()?.role)
            ? "无法确认当前说话人，已回到家庭日常模式。"
            : "无法确认当前说话人，已切回公开模式。";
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
        case "advanced_lock_required": {
          lockAdvancedConfig(false);
          if (msg.controls) applyControls(msg.controls);
          metaLine.textContent = msg.message || "请先输入 6 位高级密码解锁高级配置";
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
          if (msg.state === "listening" && !recording) {
            break;
          }
          if (!recording) {
            const stageOpts = {
              stage: msg.stage || "",
              stageLabel: msg.stage_label || "",
              backend: msg.backend || "",
            };
            if (isPlaybackActive() && (msg.state === "thinking" || msg.state === "idle")) {
              deferredState = { state: msg.state, emotion: emo, ...stageOpts };
            } else {
              deferredState = null;
              setVisualState(msg.state, emo, stageOpts);
            }
          }
          break;
        }
        case "partial_transcript": {
          partialAsrInFlight = false;
          if (recording && msg.text) {
            if (!liveTurnArchived) {
              archiveCurrentTurnToHistory();
            }
            userBubble.textContent = `我：${msg.text}…`;
            userBubble.classList.remove("hidden");
            scrollFeedToBottom(true);
          }
          break;
        }
        case "transcript": {
          partialAsrInFlight = false;
          if (msg.text) {
            beginNewUserTurn(msg.text);
            metaLine.textContent = `ASR ${msg.elapsed_ms}ms (${msg.duration_s}s)`;
          } else {
            metaLine.textContent = "没有听清声音，可以靠近一点再说哦";
          }
          break;
        }
        case "assistant_delta": {
          const deltaTurnId = msg.turn_id || activeTurnId;
          if (deltaTurnId < activeTurnId) break;
          activeTurnId = Math.max(activeTurnId, deltaTurnId);
          const piece = String(msg.text || "");
          if (!piece) break;
          if (!currentReply || currentReply.turnId !== activeTurnId || !currentReply.isStreaming) {
            currentReply = {
              turnId: activeTurnId,
              fullText: piece,
              emotion: "happy",
              chunksShown: [piece],
              receivedAudio: false,
              fallbackTimer: null,
              isStreaming: true,
            };
          } else {
            currentReply.fullText += piece;
            currentReply.chunksShown.push(piece);
          }
          botBubble.textContent = currentReply.fullText;
          liveTurnMeta.botText = currentReply.fullText;
          liveTurnArchived = false;
          scrollFeedToBottom(false);
          break;
        }
        case "assistant_text": {
          const compute = msg.decision === 'compute_center' && msg.card?.kind === 'compute_status';
          const focusNotice = msg.decision === 'freehand_sessions' && msg.focus_notice === true;
          const statusCard = compute || focusNotice || (msg.decision === 'freehand_sessions' && msg.card?.kind === 'task_focus');
          if (statusCard && (!advancedUnlockToken || msg.turn_id < activeTurnId)) break;
          if (msg.decision === "status_relay") {
            relay?.reset();
            beginNewUserTurn("跨端接力 · 状态摘要");
          }
          activeTurnId = Math.max(activeTurnId, msg.turn_id || 0);
          clearReplyFallbackTimer();
          currentReply = {
            turnId: msg.turn_id || activeTurnId,
            statusCard,
            fullText: msg.text || "",
            emotion: msg.emotion || "happy",
            chunksShown: [],
            receivedAudio: false,
            fallbackTimer: null,
            isStreaming: false,
          };
          // Immediately show full reply text in the scrollable feed so pausing/interrupting voice NEVER loses text.
          if (currentReply.fullText) {
            botBubble.textContent = currentReply.fullText;
            if (msg.vision_lens_badge) {
              const lensDiv = document.createElement("div");
              lensDiv.className = "vision-lens-badge";
              lensDiv.textContent = `🔍 佩戴：${msg.vision_lens_badge}`;
              botBubble.appendChild(lensDiv);
            }
            if (msg.exec_audit) {
              const auditDiv = document.createElement("div");
              auditDiv.className = "exec-audit-badge";
              auditDiv.textContent = msg.exec_audit;
              botBubble.appendChild(auditDiv);
            }
            if (msg.card && Array.isArray(msg.card.links) && msg.card.links.length > 0) {
              const validInline = msg.card.links.filter(
                (lk) => lk && typeof lk.url === "string" && (lk.url.startsWith("https://") || lk.url.startsWith("http://"))
              );
              if (validInline.length > 0) {
                const inlineBox = document.createElement("div");
                inlineBox.className = "bubble-inline-links";
                validInline.forEach((lk) => inlineBox.appendChild(buildResourceLinkItem(lk)));
                botBubble.appendChild(inlineBox);
              }
            }
            liveTurnMeta.botText = currentReply.fullText;
            liveTurnMeta.rating = 0;
            if (liveLikeBtn) liveLikeBtn.classList.remove("is-active");
            if (liveDislikeBtn) liveDislikeBtn.classList.remove("is-active-warn");
            if (liveBotActions && msg.phase !== "bridge") {
              liveBotActions.classList.remove("hidden");
            }
            // A live observation is not a reusable answer or a historical task result.
            liveTurnArchived = statusCard;
            if (statusCard) liveBotActions?.classList.add('hidden');
            scrollFeedToBottom(false);
          }

          renderCard(msg.card, statusCard);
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
          metaLine.textContent = compute ? (msg.card.scope === 'action' ? '能力说明' : '本次查询 · 不自动刷新')
            : focusNotice ? '跨端关注 · 本机提示' : statusCard ? '可接着问“那现在呢？”' : `路由=${msg.route}/${msg.phase} · 模型=${msg.elapsed_ms}ms`;
          break;
        }
        case "audio_chunk": {
          broadcasts?.dismiss();
          enqueueAudioChunk(msg);
          break;
        }
        case "playback_stop": {
          const targetPid = typeof msg.playback_id === "string" ? msg.playback_id : "";
          if (!targetPid || hasPlaybackId(targetPid)) {
            stopPlayback({ sendAbort: false });
          }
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
          if (msg.db_turn_id) {
            liveTurnMeta.dbTurnId = Number(msg.db_turn_id) || 0;
          }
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
      if (advancedUnlockToken && (obj.type === "text_turn" || obj.type === "audio_turn")) {
        obj.advanced_token = advancedUnlockToken;
      }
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

  let partialAsrTimer = null;
  let partialAsrInFlight = false;
  let lastPartialChunks = 0;

  function stopPartialAsrLoop() {
    if (partialAsrTimer) {
      clearInterval(partialAsrTimer);
      partialAsrTimer = null;
    }
    partialAsrInFlight = false;
    lastPartialChunks = 0;
  }

  function startPartialAsrLoop(epoch) {
    stopPartialAsrLoop();
    partialAsrTimer = setInterval(() => {
      if (epoch !== micCaptureEpoch || !recording || !speechDetected || partialAsrInFlight) return;
      if (pcmChunks.length <= lastPartialChunks || pcmChunks.length < 4) return;
      if (!ws || ws.readyState !== WebSocket.OPEN) return;
      lastPartialChunks = pcmChunks.length;
      let totalLen = 0;
      pcmChunks.forEach((c) => { totalLen += c.length; });
      const merged = new Float32Array(totalLen);
      let off = 0;
      pcmChunks.forEach((c) => { merged.set(c, off); off += c.length; });
      const wavBytes = encodeWav16k(downsampleTo16k(merged, inputSampleRate));
      if (wavBytes.length > 900000) return;
      partialAsrInFlight = true;
      sendJson({
        type: "audio_partial",
        audio_b64: uint8ToBase64(wavBytes),
        mime_type: "audio/wav",
      });
    }, 1200);
  }

  async function startRecording(opts = {}) {
    if (recording || startingRecording) return;
    const epoch = ++micCaptureEpoch;
    startingRecording = true;
    const holdMode = Boolean(opts && opts.holdMode);
    recordingHoldMode = holdMode;
    unlockPlaybackAudio();
    stopPlayback();

    let stream = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });
    } catch (err) {
      if (epoch !== micCaptureEpoch) return;
      stopRecording(false);
      setVisualState("idle", "gentle");
      botBubble.textContent = "请允许使用麦克风，或者点右上角齿轮用文字测试哦。";
      if (metaLine) metaLine.textContent = `麦克风启动失败：${(err && err.message) || err || "未知错误"}`;
      return;
    }

    if (epoch !== micCaptureEpoch) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    try {
      mediaStream = stream;
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      if (audioCtx.state === "suspended") {
        await audioCtx.resume();
      }
      if (epoch !== micCaptureEpoch) return;
      inputSampleRate = audioCtx.sampleRate;
      sourceNode = audioCtx.createMediaStreamSource(mediaStream);
      procNode = audioCtx.createScriptProcessor(4096, 1, 1);
    } catch (err) {
      if (epoch !== micCaptureEpoch) return;
      stopRecording(false);
      setVisualState("idle", "gentle");
      if (metaLine) metaLine.textContent = `录音初始化失败：${(err && err.message) || err || "未知错误"}`;
      return;
    }

    pcmChunks = [];
    speechDetected = false;
    silenceMs = 0;
    recordMs = 0;
    recording = true;
    startingRecording = false;
    sendJson({ type: "interrupt" });

    // Stage 2: on-demand speech-start frame capture when camera is actively open
    speechStartFrame = null;
    speechStartThumbPixels = null;
    if (cameraActive && pendingVisionFrames.length === 0) {
      const cap = captureVideoFrame("speech_start");
      if (cap) {
        speechStartFrame = cap.frame;
        speechStartThumbPixels = cap.gray;
      }
    }

    talkBtn.classList.add("recording");
    const recSvg = '<svg class="ui-svg-icon is-recording" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><circle cx="12" cy="12" r="6"/></svg>';
    talkIcon.innerHTML = recSvg;
    talkText.textContent = "说完点我发送";
    if (holdTalkBtn) {
      holdTalkBtn.classList.add("recording");
      if (holdTalkIcon) holdTalkIcon.innerHTML = recSvg;
      if (holdTalkText) holdTalkText.textContent = "正在听… 松开发送";
    }
    setVisualState("listening", "curious");

    procNode.onaudioprocess = (ev) => {
      if (epoch !== micCaptureEpoch || !recording) return;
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

      if ((!recordingHoldMode && autoStopVad.checked && speechDetected && silenceMs >= SILENCE_LIMIT_MS) || recordMs >= currentMaxRecordMs) {
        stopRecording(true);
      }
    };

    sourceNode.connect(procNode);
    procNode.connect(audioCtx.destination);
    startPartialAsrLoop(epoch);
  }

  function stopRecording(sendAudio) {
    ++micCaptureEpoch; // Revoke before closing devices or handling a later start.
    const wasRecording = recording;
    recording = false;
    startingRecording = false;
    recordingHoldMode = false;
    holdPointerId = null;
    stopPartialAsrLoop();
    try { procNode && procNode.disconnect(); } catch (_) {}
    try { sourceNode && sourceNode.disconnect(); } catch (_) {}
    try { mediaStream && mediaStream.getTracks().forEach((t) => t.stop()); } catch (_) {}
    try { audioCtx && audioCtx.close(); } catch (_) {}
    procNode = null;
    sourceNode = null;
    mediaStream = null;
    audioCtx = null;

    if (!sendAudio || !wasRecording) {
      pcmChunks = [];
      speechStartFrame = null;
      speechStartThumbPixels = null;
    }
    if (!wasRecording) return;
    vuFill.style.width = "0%";
    talkBtn.classList.remove("recording");
    const micSvg = '<svg class="ui-svg-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="2" width="6" height="12" rx="3"/><path d="M5 10a7 7 0 0 0 14 0M12 19v3"/></svg>';
    talkIcon.innerHTML = micSvg;
    talkText.textContent = currentUiProfile === "child_easy" ? "按一下说话" : "点击说话";
    if (holdTalkBtn) {
      holdTalkBtn.classList.remove("recording");
      if (holdTalkIcon) holdTalkIcon.innerHTML = micSvg;
      if (holdTalkText) holdTalkText.textContent = "按住说话，松开发送";
    }

    if (!sendAudio || pcmChunks.length === 0) {
      setVisualState("idle", "happy");
      if (sendAudio && pcmChunks.length === 0) {
        stateLabel.textContent = currentUiProfile === "hold_to_talk"
          ? "时间太短啦，请按住多说一句再松手哦"
          : "没有录到声音，再试一次吧！";
      }
      return;
    }

    let totalLen = 0;
    pcmChunks.forEach((c) => { totalLen += c.length; });
    const merged = new Float32Array(totalLen);
    let offset = 0;
    pcmChunks.forEach((c) => {
      merged.set(c, offset);
      offset += c.length;
    });
    pcmChunks = [];
    const pcm16k = downsampleTo16k(merged, inputSampleRate);
    const wavBytes = encodeWav16k(pcm16k);

    // Collect up to 2 on-demand frames: manual pending frames OR speech-start + change-gated speech-end
    let turnImages = [];
    if (pendingVisionFrames.length > 0) {
      turnImages = pendingVisionFrames.slice(0, 2);
      clearPendingPhotos();
    } else if (cameraActive && speechStartFrame) {
      turnImages.push(speechStartFrame);
      const endCap = captureVideoFrame("speech_end");
      if (endCap && frameMeanAbsDiff(speechStartThumbPixels, endCap.gray) >= 14) {
        turnImages.push(endCap.frame);
      }
    }
    speechStartFrame = null;
    speechStartThumbPixels = null;

    setVisualState("thinking", "curious");
    const payload = {
      type: "audio_turn",
      mime_type: "audio/wav",
      audio_b64: uint8ToBase64(wavBytes),
    };
    if (turnImages.length > 0) {
      payload.images = turnImages;
    }
    sendJson(payload);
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
    // Safe tap on avatar: ONLY pause voice playback while preserving full reply text & cards.
    // Never abort in-flight deep thinking or accidentally start mic recording on a stray touch.
    if (isPlaybackActive()) {
      stopPlayback();
      sendJson({ type: "interrupt" });
      setVisualState("idle", currentReply.emotion || "gentle");
      if (stateLabel) {
        stateLabel.textContent = "语音已暂停，完整回复已保留在下方（可滚动回看）";
      }
    }
  });

  async function refreshOnkyoStatus() {
    if (!onkyoLine) return;
    try {
      const resp = await fetch("/api/home/onkyo");
      if (!resp.ok) throw new Error("No receiver status");
      const d = await resp.json();
      const zoneSummary = (d.zones || [])
        .map((z) => {
          let state = z.wired ? "电源未确认" : "待接线";
          if (z.wired && d.tcp_responding === true) {
            if (z.power === "on") state = `开机${z.volume != null ? ` Vol:${z.volume}` : ""}`;
            if (z.power === "standby") state = "待机";
          }
          return `${z.room_name}(${state})`;
        })
        .join(" · ");
      const modeTag = d.control_enabled ? "L1已授权" : "L0只读";
      onkyoLine.textContent = `功放 ${d.model} [${d.reachable ? "局域网在线" : "暂未响应"}·${modeTag}]：${zoneSummary}`;
    } catch (_) {
      onkyoLine.textContent = "功放状态未确认，请稍后刷新";
    }
  }

  async function refreshHouseholdStatus() {
    if (!historyStatsLine) return;
    try {
      const resp = await privateFetch("/api/household/members");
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
    const grant = personalKey, admin = advancedUnlockToken, target = activeMemberId;
    try {
      const resp = await privateFetch(`/api/household/history?member_id=${encodeURIComponent(activeMemberId)}&limit=15`);
      if (!resp.ok) return;
      const d = await resp.json();
      if (grant !== personalKey || admin !== advancedUnlockToken || target !== activeMemberId) return;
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
      const resp = await privateFetch(`/api/household/memories?member_id=${encodeURIComponent(activeMemberId)}&limit=20`);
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
      const resp = await privateFetch("/api/household/proposals?status=pending");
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
          const r = await privateFetch(`/api/household/proposals/${p.id}/approve`, { method: "POST" });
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
          await privateFetch(`/api/household/proposals/${p.id}/reject`, { method: "POST" });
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

  if (runNightlyConsolidateBtn) {
    runNightlyConsolidateBtn.onclick = async () => {
      runNightlyConsolidateBtn.disabled = true;
      if (nightlyConsolidateStatus) nightlyConsolidateStatus.textContent = "正在本机整理提案…";
      try {
        const resp = await privateFetch("/api/parent/memory/nightly_consolidate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ use_local_qwen4: true, enqueue_pending: true }),
        });
        if (!resp.ok) {
          if (nightlyConsolidateStatus) nightlyConsolidateStatus.textContent = "需要家长解锁后才可运行整理";
          return;
        }
        const d = await resp.json();
        const enq = (d.enqueued && d.enqueued.enqueued_count) || 0;
        const skipped = (d.enqueued && d.enqueued.skipped_duplicates) || 0;
        if (nightlyConsolidateStatus) {
          nightlyConsolidateStatus.textContent = `新增 ${enq} 条待审批（去重跳过 ${skipped} 条 · 0 自动写入）`;
        }
        await refreshProposals();
      } catch (_) {
        if (nightlyConsolidateStatus) nightlyConsolidateStatus.textContent = "整理请求失败，请稍后重试";
      } finally {
        runNightlyConsolidateBtn.disabled = false;
      }
    };
  }

  async function refreshVoiceprintStatus() {
    if (!voiceprintStatusLine) return;
    try {
      const resp = await privateFetch("/api/household/voiceprints");
      if (!resp.ok) {
        voiceprintStatusLine.textContent = resp.status === 403
          ? "解锁高级配置后可查看和录制家庭成员声纹。"
          : "无法读取声纹状态，请重试。";
        return;
      }
      const d = await resp.json();
      const target = getSelectedVoiceprintMember();
      const targetId = target ? target.member_id : activeMemberId;
      const targetName = target ? target.display_name : targetId;
      const cnt = (d.counts && d.counts[targetId]) || 0;
      const summaryParts = membersCache
        .map((m) => {
          const n = (d.counts && d.counts[m.member_id]) || 0;
          return n > 0 ? `${m.display_name}:${n}` : "";
        })
        .filter(Boolean);
      const stateTag = !d.model_ready ? "模型未就绪" : d.voiceprint_enabled ? "已开启" : "未开启";
      const enrolledSummary = summaryParts.length > 0 ? ` · 全家已录(${summaryParts.join(" / ")})` : "";
      voiceprintStatusLine.textContent = `本地声纹[${stateTag}]：「${targetName}」已录 ${cnt} 条样本（建议 2-3 条）${enrolledSummary}`;
      updateVoiceprintButtonLabels();
    } catch (_) {}
  }

  let pendingVoiceprintOpen = false;

  function showVoiceprintSection() {
    activateDrawerTab("advanced");
    selectAdvancedCategory("identity");
    const section = document.getElementById("voiceprintSection");
    if (section) section.scrollIntoView({ behavior: "auto", block: "start" });
    refreshVoiceprintStatus();
  }

  async function openVoiceprintEntry() {
    const hint = document.getElementById("voiceprintEntryHint");
    if (advancedUnlockToken) {
      showVoiceprintSection();
      return;
    }
    const active = getActiveMemberObj();
    if (!active || !isAdminMemberObj(active)) {
      if (hint) hint.textContent = "请先把当前成员切换为 Cedric 或爸爸，再点这里解锁并录制家庭成员声纹。";
      return;
    }
    pendingVoiceprintOpen = true;
    if (hint) hint.textContent = "输入高级密码解锁后，即可录制家庭成员声纹。";
    await openAdvancedUnlockDialog();
  }

  async function recordAndEnrollVoiceprint() {
    if (!enrollVoiceprintBtn || enrollVoiceprintBtn.disabled) return;
    const report = (text) => {
      if (voiceprintStatusLine) voiceprintStatusLine.textContent = text;
      if (metaLine) metaLine.textContent = text;
    };
    if (!advancedUnlockToken) {
      report("请先解锁高级配置，再录制声纹。");
      return;
    }
    if (voiceprintCheck && !voiceprintCheck.checked) {
      report("请先在下方勾选“启用本地声纹识别”，再录制样本。");
      return;
    }
    const target = getSelectedVoiceprintMember();
    const targetId = target ? target.member_id : activeMemberId;
    const targetName = target ? target.display_name : targetId;
    if (target && target.role === "guest") {
      report("访客不录制声纹，请选择家长或儿童成员。");
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      report("当前页面无法使用麦克风，请通过 HTTPS 打开小舒。");
      return;
    }
    const token = advancedUnlockToken;
    broadcasts?.dismiss();
    enrollVoiceprintBtn.disabled = true;
    enrollVoiceprintBtn.textContent = `请「${targetName}」说话 3 秒…`;
    let ctx = null, stream = null, src = null, proc = null, sink = null;
    let stage = "microphone";
    try {
      // iOS only allows starting audio during the user's click.
      const Ctx = window.AudioContext || window.webkitAudioContext;
      ctx = new Ctx();
      const resumed = ctx.state === "suspended" ? ctx.resume() : Promise.resolve();
      if (resumed && typeof resumed.catch === "function") resumed.catch(() => {});
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      });
      stage = "recording";
      if (ctx.state === "suspended") await ctx.resume();
      if (ctx.state !== "running") throw new Error("手机音频未能启动，请再点一次录制。");
      src = ctx.createMediaStreamSource(stream);
      proc = ctx.createScriptProcessor(4096, 1, 1);
      const chunks = [];
      proc.onaudioprocess = (ev) => {
        chunks.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
      };
      src.connect(proc);
      // Keep the processor running without playing the microphone back to the speaker.
      sink = ctx.createGain();
      sink.gain.value = 0;
      proc.connect(sink);
      sink.connect(ctx.destination);
      report(`正在录制「${targetName}」的声纹，请连续说话 3 秒。`);
      await new Promise((r) => setTimeout(r, 3000));
      const sr = ctx.sampleRate;
      try { proc.disconnect(); } catch (_) {}
      try { src.disconnect(); } catch (_) {}
      try { stream.getTracks().forEach((t) => t.stop()); } catch (_) {}
      stream = null;

      let totalLen = 0;
      chunks.forEach((c) => { totalLen += c.length; });
      if (!totalLen) throw new Error("没有录到声音，请再点一次录制。");
      const merged = new Float32Array(totalLen);
      let off = 0;
      chunks.forEach((c) => { merged.set(c, off); off += c.length; });
      const wavBytes = encodeWav16k(downsampleTo16k(merged, sr));
      if (token !== advancedUnlockToken) throw new Error("高级解锁已失效，本次录音未保存。");
      stage = "upload";
      report("正在保存声纹样本…");
      const resp = await privateFetch("/api/household/voiceprints/enroll", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          member_id: targetId,
          mime_type: "audio/wav",
          audio_b64: uint8ToBase64(wavBytes),
          consent: true,
        }),
      });
      const d = await resp.json();
      if (resp.ok && d.ok) {
        await refreshVoiceprintStatus();
        const status = voiceprintStatusLine ? voiceprintStatusLine.textContent : "";
        const text = `已为「${targetName}」录入本地声纹样本（${d.duration_s}s）。`;
        if (voiceprintStatusLine) voiceprintStatusLine.textContent = text + status;
        if (metaLine) metaLine.textContent = text;
      } else {
        report(`声纹录入失败：${d.error || "请重试"}`);
      }
    } catch (err) {
      if (stage === "microphone") {
        report("无法访问麦克风，请允许麦克风权限后再录声纹。");
      } else {
        report(`声纹录入失败：${(err && err.message) || "请重试"}`);
      }
    } finally {
      if (proc) { proc.onaudioprocess = null; try { proc.disconnect(); } catch (_) {} }
      if (src) { try { src.disconnect(); } catch (_) {} }
      if (sink) { try { sink.disconnect(); } catch (_) {} }
      if (stream) { try { stream.getTracks().forEach((t) => t.stop()); } catch (_) {} }
      if (ctx && ctx.state !== "closed") { try { await ctx.close(); } catch (_) {} }
      enrollVoiceprintBtn.disabled = false;
      updateVoiceprintButtonLabels();
    }
  }

  const deviceRefresh = document.getElementById('deviceRefresh');
  const nodeRefresh = document.getElementById('nodeRefresh');
  const deviceSearch = document.getElementById('deviceSearch');
  const deviceNote = document.getElementById('deviceNote');
  const deviceList = document.getElementById('deviceList');
  let deviceSnapshot = null;
  let deviceRequest = 0;

  function resetDeviceDirectory() {
    deviceRequest++;
    deviceSnapshot = null;
    deviceRefresh.disabled = nodeRefresh.disabled = false;
    deviceSearch.hidden = true;
    deviceSearch.value = '';
    deviceList.replaceChildren();
    deviceNote.textContent = '只读 · 终端按房间和类型分组，服务不计为设备。';
  }

  function renderDeviceDirectory() {
    if (!deviceSnapshot) return;
    const term = deviceSearch.value.trim().toLowerCase();
    const clock = ts => new Date(ts * 1000).toLocaleTimeString('zh-CN');
    const matches = deviceSnapshot.entries.filter(item =>
      [item.name, ...item.aliases, ...item.rooms, ...(item.addresses || []), item.management_ip || ''].some(label => label.toLowerCase().includes(term)));
    const nodesOnly = deviceSnapshot.scope === 'nodes';
    const summary = `${clock(deviceSnapshot.generated_at)} · ${nodesOnly ? '仅节点' : '全部目录'} · ${matches.length} 条匹配`;
    const registry = `节点：${deviceSnapshot.node_registry || '未配置'}`;
    deviceNote.textContent = `${summary} · ${registry}` + (nodesOnly ? '' :
      ` · HA 实体只读：${deviceSnapshot.ha_readonly || "未接入"} · 影音登记快照：${deviceSnapshot.media_snapshot || "未导入"}`);
    deviceList.replaceChildren();
    deviceList.scrollTop = 0;
    const groups = [
      ['node', '家庭计算节点'], ['satellite', '移动卫星档案'], ['terminal', '在线终端'],
      ['internet_router', '网络基础设施'], ['onkyo', '家庭影音'], ['media', '影音登记（非实时）'],
      ['device', '智能家电'], ['service', '接入服务'],
    ];
    const group = item => ['internet_router', 'onkyo'].includes(item.key) ? item.key : item.kind;
    for (const [kind, heading] of groups) {
      const rows = matches.filter(item => group(item) === kind);
      if (!rows.length) continue;
      const title = document.createElement('h4');
      title.textContent = heading;
      deviceList.append(title);
      for (const item of rows) {
        const row = document.createElement('div');
        const name = document.createElement('strong');
        const count = item.count > 1 ? ` × ${item.count}` : '';
        name.textContent = [...item.rooms, item.name + count].join(' · ');
        const detail = document.createElement('div');
        detail.className = 'meta-line';
        const age = item.checked_at ? ` (${clock(item.checked_at)})` : '';
        detail.textContent = `${item.source}${age} · ${item.capabilities.join('、')} · ${item.access}`;
        row.append(name, `　${item.status}`, detail);
        if (item.addresses && item.addresses.length) {
          const routes = document.createElement('div');
          routes.className = 'meta-line';
          routes.textContent = '登记地址 · ' + item.addresses.join(' / ');
          row.append(routes);
        }
        if (item.management_ip) {
          const management = document.createElement('div');
          management.className = 'meta-line';
          management.textContent = `独立管理口 · ${item.management_ip}（仅登记，不代表系统在线）`;
          row.append(management);
        }
        deviceList.append(row);
      }
    }
  }

  deviceSearch.addEventListener('input', renderDeviceDirectory);
  async function readDirectory(nodesOnly) {
    if (!advancedUnlockToken) return;
    resetDeviceDirectory();
    const request = deviceRequest, grant = advancedUnlockToken;
    deviceRefresh.disabled = nodeRefresh.disabled = true;
    deviceNote.textContent = nodesOnly ? '正在读取节点档案和健康状态…' : '正在读取节点、网关和在线终端…';
    try {
      const response = await privateFetch('/api/parent/device-directory' + (nodesOnly ? '?scope=nodes' : ''), {cache:'no-store'});
      if (!response.ok) throw new Error('unavailable');
      const data = await response.json();
      if (request !== deviceRequest || grant !== advancedUnlockToken) return;
      deviceSnapshot = data;
      deviceSearch.hidden = false;
      renderDeviceDirectory();
    } catch (_) {
      if (request === deviceRequest && grant === advancedUnlockToken) {
        resetDeviceDirectory();
        deviceNote.textContent = '目录不可用，请检查高级授权及家庭只读权限。';
      }
    } finally {
      if (request === deviceRequest) deviceRefresh.disabled = nodeRefresh.disabled = false;
    }
  }
  deviceRefresh.addEventListener('click', () => readDirectory(false));
  nodeRefresh.addEventListener('click', () => readDirectory(true));

  async function refreshGatewayStatus() {
    if (!gatewayLine) return;
    try {
      const resp = await fetch("/api/home/devices");
      if (!resp.ok) return;
      const d = await resp.json();
      const ha = (d.adapters && d.adapters.home_assistant) || {};
      const mqtt = (d.adapters && d.adapters.mqtt) || {};
      const haTag = ha.configured ? (ha.reachable ? `HA在线(${ha.entities_count})` : "HA离线") : "HA未配置";
      const mqttTag = mqtt.configured ? "MQTT已配置" : "MQTT预留";
      const l1Tag = d.policies && d.policies.home_l1_enabled ? "L1已开" : "L0只读";
      const router = d.adapters?.internet_router;
      const routerTag = !router?.configured ? "路由器未配置" : router.reachable
        ? `路由器可达（运行 ${Math.floor(router.uptime_s / 3600)} 小时，IPv4 默认路由${router.default_route ? "已配置" : "未检测到"}）`
        : "路由器状态未确认";
      document.getElementById("routerReboot").hidden = !router?.reboot_requires_confirmation;
      document.getElementById("routerRehearsal").hidden = !router?.rehearsal_available || !!router?.reboot_requires_confirmation;
      gatewayLine.textContent = `家庭网关[${l1Tag}]：${haTag} · ${mqttTag} · ${routerTag}`;
    } catch (_) {}
  }

  // 家长抽屉分区切换（日常 / 大脑与语音 / 高级配置 / 状态与记录）
  function activateDrawerTab(name) {
    if (!parentDrawer) return;
    parentDrawer.querySelectorAll(".drawer-tab").forEach((btn) => {
      const on = btn.dataset.tab === name;
      btn.classList.toggle("is-active", on);
      btn.setAttribute("aria-selected", on ? "true" : "false");
    });
    parentDrawer.querySelectorAll(".drawer-tab-panel").forEach((panel) => {
      panel.classList.toggle("hidden", panel.dataset.tab !== name);
    });
    parentDrawer.scrollTop = 0;
    if (name === "advanced" && advancedUnlockToken) {
      loadMemberAdvancedPolicies();
      renderParentWorkspacePanel();
    }
  }
  if (parentDrawer) {
    parentDrawer.querySelectorAll(".drawer-tab").forEach((btn) => {
      btn.addEventListener("click", () => activateDrawerTab(btn.dataset.tab));
    });
    const closeBtn = document.getElementById("parentDrawerCloseBtn");
    if (closeBtn) {
      closeBtn.addEventListener("click", () => parentDrawer.classList.add("hidden"));
    }
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && !parentDrawer.classList.contains("hidden")) {
        if (!advancedUnlockModal || advancedUnlockModal.classList.contains("hidden")) {
          parentDrawer.classList.add("hidden");
        }
      }
    });
  }

  const VISION_SCENE_LABELS = {
    homework_ocr: "📝 作业与算式",
    doc_scan: "📐 斜拍文档与阴影纸面",
    chart_table: "📊 图表与数据",
    tiny_detail: "🔎 小字与密集细节",
    two_frame_delta: "🎞️ 双帧变化对比",
    ui_verify: "🖥️ 界面断言核验",
    general_scene: "🌈 常规空间画面",
  };

  async function refreshVisionLensStats() {
    const grid = document.getElementById("visionLensGrid");
    if (!grid) return;
    try {
      const resp = await fetch("/api/vision/lenses", { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      const policy = data.active_policy || {};
      const stats = Array.isArray(data.stats) ? data.stats : [];
      const statsByKey = new Map();
      stats.forEach((row) => {
        statsByKey.set(`${row.scene_type}::${row.lens_combo}`, row);
      });
      grid.innerHTML = "";
      Object.entries(VISION_SCENE_LABELS).forEach(([sceneKey, sceneTitle]) => {
        const entry = policy[sceneKey] || {};
        const item = document.createElement("div");
        item.className = "vision-rsi-item";
        const scDiv = document.createElement("div");
        scDiv.className = "rsi-scene";
        scDiv.textContent = sceneTitle;
        const badgeDiv = document.createElement("div");
        badgeDiv.className = "rsi-badge";
        badgeDiv.textContent = entry.badge || "👁️ 原配裸眼";
        const metaDiv = document.createElement("div");
        metaDiv.className = "rsi-meta";
        const st = statsByKey.get(`${sceneKey}::${entry.combo_key || ""}`);
        const srcText = entry.source === "rsi_evidence" ? "RSI 客观胜出" : "默认先验";
        if (st && (st.success_count + st.fail_count) > 0) {
          const total = st.success_count + st.fail_count;
          const pct = Math.round((st.success_count / total) * 100);
          const avgS = ((st.avg_elapsed_ms || 0) / 1000).toFixed(1);
          metaDiv.textContent = `${srcText} · 客观 ${pct}% (${st.success_count}/${total}) · ${avgS}s`;
        } else {
          metaDiv.textContent = `${srcText} · 积累客观反馈后自动优化`;
        }
        item.appendChild(scDiv);
        item.appendChild(badgeDiv);
        item.appendChild(metaDiv);
        grid.appendChild(item);
      });
    } catch (_) {
      grid.innerHTML = '<span class="meta-line">暂时无法读取视觉眼镜统计。</span>';
    }
  }

  const visionLensRefreshBtn = document.getElementById("visionLensRefreshBtn");
  if (visionLensRefreshBtn) {
    visionLensRefreshBtn.addEventListener("click", () => {
      refreshVisionLensStats();
    });
  }

  parentToggle.addEventListener("click", () => {
    parentDrawer.classList.toggle("hidden");
    if (!parentDrawer.classList.contains("hidden")) {
      refreshOnkyoStatus();
      refreshGatewayStatus();
      refreshHouseholdStatus();
      refreshProposals();
      refreshVoiceprintStatus();
      refreshVisionLensStats();
      if (advancedUnlockToken) loadMemberAdvancedPolicies();
      renderParentWorkspacePanel();
    }
  });

  if (memberSelect) {
    memberSelect.addEventListener("change", () => {
      const nextId = memberSelect.value;
      if (!nextId) return;
      lockAdvancedConfig(true, "member_switch");
      clearPersonalAccess();
      activeMemberId = nextId;
      selectedVoiceprintMemberId = nextId;
      try { localStorage.setItem("xiaoshu_member_id", nextId); } catch (_) {}
      stopPlayback();
      const target = getActiveMemberObj();
      if (target) {
        applyMemberPrefs({ active_member: target });
      }
      if (voiceprintMemberSelect) {
        voiceprintMemberSelect.value = nextId;
        updateVoiceprintButtonLabels();
      }
      sendJson({ type: "set_member", member_id: nextId });
    });
  }

  if (viewHistoryBtn) {
    viewHistoryBtn.addEventListener("click", loadMemberHistory);
  }

  if (clearMemberHistoryBtn) {
    clearMemberHistoryBtn.addEventListener("click", async () => {
      if (!confirm("确定清空当前成员的本地 30 天会话历史吗？")) return;
      const resp = await privateFetch(`/api/household/history?member_id=${encodeURIComponent(activeMemberId)}`, { method: "DELETE" });
      if (!resp.ok) { metaLine.textContent = "未清空历史，请先解锁高级配置"; return; }
      historyList && historyList.classList.add("hidden");
      refreshHouseholdStatus();
      metaLine.textContent = "已清空当前成员的本地会话历史";
    });
  }

  if (clearAllHistoryBtn) {
    clearAllHistoryBtn.addEventListener("click", async () => {
      if (!confirm("确定清空全部家庭成员的本地 30 天会话历史吗？")) return;
      const resp = await privateFetch("/api/household/history", { method: "DELETE" });
      if (!resp.ok) { metaLine.textContent = "未清空历史，请先解锁高级配置"; return; }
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
      const resp = await privateFetch("/api/household/members", {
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
    sendJson({ type: "set_controls", cloud_mode: cloudModeSelect.value, advanced_token: advancedUnlockToken });
  });

  if (cloudBackendSelect) {
    cloudBackendSelect.addEventListener("change", () => {
      sendJson({ type: "set_controls", cloud_backend: cloudBackendSelect.value, advanced_token: advancedUnlockToken });
    });
  }
  if (codexModelSelect) {
    codexModelSelect.addEventListener("change", () => {
      sendJson({ type: "set_controls", codex_model: codexModelSelect.value });
    });
  }

  const homeLocationForm = document.getElementById("homeLocationForm");
  const homeCityInput = document.getElementById("homeCityInput");
  const homeCityStatus = document.getElementById("homeCityStatus");
  async function refreshHomeLocation() {
    if (!homeCityStatus) return;
    try {
      const res = await privateFetch("/api/parent/location");
      const data = await res.json();
      if (data.configured && data.city) {
        homeCityStatus.textContent = `天气城市：${data.city}（已就绪）`;
        if (homeCityInput && !homeCityInput.value) homeCityInput.value = data.city;
      } else {
        homeCityStatus.textContent = "天气城市：未设置";
      }
    } catch (_) {}
  }
  if (homeLocationForm && homeCityInput && homeCityStatus) {
    refreshHomeLocation();
    homeLocationForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const city = homeCityInput.value.trim();
      if (!city) return;
      homeCityStatus.textContent = "正在解析城市…";
      try {
        const res = await privateFetch("/api/parent/location", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ city }),
        });
        const data = await res.json();
        if (res.ok && data.ok && data.location) {
          homeCityStatus.textContent = `天气城市：${data.location.city}（已就绪）`;
        } else {
          homeCityStatus.textContent = data.error || "保存失败";
        }
      } catch (_) {
        homeCityStatus.textContent = "网络错误";
      }
    });
  }

  const viewAgentOpsBtn = document.getElementById("viewAgentOpsBtn");
  const agentOpsList = document.getElementById("agentOpsList");
  if (viewAgentOpsBtn && agentOpsList) {
    viewAgentOpsBtn.addEventListener("click", async () => {
      const showing = !agentOpsList.classList.contains("hidden");
      if (showing) {
        agentOpsList.classList.add("hidden");
        return;
      }
      agentOpsList.classList.remove("hidden");
      agentOpsList.textContent = "正在加载云端 Agent 操作记录…";
      try {
        const res = await privateFetch("/api/household/agent_ops?limit=20");
        const data = await res.json();
        const ops = data.ops || [];
        if (!ops.length) {
          agentOpsList.textContent = "暂无云端 Agent 操作记录";
          return;
        }
        agentOpsList.innerHTML = "";
        for (const op of ops) {
          const row = document.createElement("div");
          row.className = "history-item";
          const syncTag = op.ab_synced ? "已回传AB" : "仅本地";
          row.textContent = `[${op.backend}${op.model ? "/" + op.model : ""}] ${op.tool_name} (${op.status}, ${op.elapsed_ms}ms, ${syncTag}) · ${op.result_summary}`;
          agentOpsList.appendChild(row);
        }
      } catch (err) {
        agentOpsList.textContent = "加载操作记录失败";
      }
    });
  }

  const viewRoutingLogsBtn = document.getElementById("viewRoutingLogsBtn");
  const routingLogsList = document.getElementById("routingLogsList");
  const FEEDBACK_CHOICES = [
    ["good", "👍好"],
    ["too_slow", "🐢太慢"],
    ["wrong_tier", "🔀路由错"],
    ["bad_reply", "👎答偏"],
  ];

  async function renderRoutingLogs() {
    if (!routingLogsList) return;
    routingLogsList.textContent = "正在加载路由决策与反馈日志…";
    try {
      const res = await privateFetch("/api/household/routing_logs?limit=20");
      const data = await res.json();
      const logs = data.logs || [];
      if (!logs.length) {
        routingLogsList.textContent = "暂无路由日志（多聊几轮后这里会出现每次分档记录，家长可一键标注）";
        return;
      }
      routingLogsList.innerHTML = "";
      const status = document.createElement("div");
      status.className = "meta-line";
      status.textContent = `XACR 影子对比：${data.shadow_enabled ? "记录中（不改变模型选择）" : "已关闭（保留历史对比）"}`;
      routingLogsList.appendChild(status);
      for (const item of logs) {
        const row = document.createElement("div");
        row.className = "history-item";
        const head = document.createElement("div");
        const intTag = item.interrupted ? " · ⚠中途打断" : "";
        const grTag = item.guardrail_reason ? ` · 护栏:${item.guardrail_reason}` : "";
        const totalMs = (item.fast_elapsed_ms || 0) + (item.deep_elapsed_ms || 0);
        const guardReply = item.resolved_backend === "fast_2b" && item.guardrail_reason;
        const target = guardReply ? "主机保护回复" : item.resolved_backend + (item.resolved_model ? "/" + item.resolved_model : "");
        head.textContent = `[${item.proposed_tier}→${target}] ${totalMs}ms${intTag}${grTag} ${item.user_text || ""}`;
        row.appendChild(head);
        if (item.shadow) {
          const s = item.shadow;
          const comparison = {
            match: "路由及请求参数一致", same_route: "路由一致，深度不可比", route_diff: "路由不同",
            effort_diff: "思考参数不同", abstain: "无适配候选", fallback: "实际回退，未比较",
          };
          const line = document.createElement("div");
          line.className = "meta-line";
          const slot = s.tier === "manual" ? "沿用锁定配置" : s.model || s.tier;
          const candidate = s.backend ? `${s.backend} / ${slot} / ${s.effort}` : "放弃建议";
          line.textContent = `XACR 影子（未执行）· ${s.task} / ${s.difficulty} · 偏好 ${s.depth} · 实际请求 ${s.requested_effort} · 建议 ${candidate} · ${comparison[s.comparison] || "未比较"} (${s.reason})`;
          row.appendChild(line);
        }
        if (item.handoff_brief) {
          const brief = document.createElement("div");
          brief.className = "meta-line";
          brief.textContent = `摘要：${item.handoff_brief}`;
          row.appendChild(brief);
        }
        const actions = document.createElement("div");
        actions.className = "drawer-row";
        for (const [code, label] of FEEDBACK_CHOICES) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "mini-btn" + (item.feedback_label === code ? " active" : "");
          btn.textContent = item.feedback_label === code ? `${label} ✓` : label;
          btn.addEventListener("click", async () => {
            const nextLabel = item.feedback_label === code ? "" : code;
            try {
              const resp = await privateFetch(`/api/household/routing_logs/${item.id}/feedback`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ label: nextLabel }),
              });
              if (resp.ok) {
                item.feedback_label = nextLabel;
                renderRoutingLogs();
              }
            } catch (_) {}
          });
          actions.appendChild(btn);
        }
        row.appendChild(actions);
        routingLogsList.appendChild(row);
      }
    } catch (err) {
      routingLogsList.textContent = "加载路由日志失败";
    }
  }

  if (viewRoutingLogsBtn && routingLogsList) {
    viewRoutingLogsBtn.addEventListener("click", async () => {
      const showing = !routingLogsList.classList.contains("hidden");
      if (showing) {
        routingLogsList.classList.add("hidden");
        return;
      }
      routingLogsList.classList.remove("hidden");
      await renderRoutingLogs();
    });
  }

  visionConsentCheck.addEventListener("change", () => {
    sendJson({ type: "set_controls", vision_cloud_consent: visionConsentCheck.checked, advanced_token: advancedUnlockToken });
  });

  if (onkyoL1Check) {
    onkyoL1Check.addEventListener("change", () => {
      sendJson({ type: "set_controls", onkyo_l1_enabled: onkyoL1Check.checked, advanced_token: advancedUnlockToken });
      setTimeout(refreshOnkyoStatus, 150);
    });
  }

  if (homeL1Check) {
    homeL1Check.addEventListener("change", () => {
      sendJson({ type: "set_controls", home_l1_enabled: homeL1Check.checked, advanced_token: advancedUnlockToken });
      setTimeout(refreshGatewayStatus, 150);
    });
  }

  if (cloudLookupCheck) {
    cloudLookupCheck.addEventListener("change", () => {
      sendJson({ type: "set_controls", cloud_lookup_enabled: cloudLookupCheck.checked, advanced_token: advancedUnlockToken });
    });
  }

  if (voiceprintCheck) {
    voiceprintCheck.addEventListener("change", () => {
      sendJson({ type: "set_controls", voiceprint_enabled: voiceprintCheck.checked, advanced_token: advancedUnlockToken });
      setTimeout(refreshVoiceprintStatus, 150);
    });
  }
  if (familyDailyModeCheck) {
    familyDailyModeCheck.addEventListener("change", () => {
      sendJson({ type: "set_controls", family_daily_mode: familyDailyModeCheck.checked, advanced_token: advancedUnlockToken });
    });
  }

  if (voiceprintMemberSelect) {
    voiceprintMemberSelect.addEventListener("change", () => {
      selectedVoiceprintMemberId = voiceprintMemberSelect.value || activeMemberId;
      updateVoiceprintButtonLabels();
      refreshVoiceprintStatus();
    });
  }

  if (memberUiProfileSelect) {
    memberUiProfileSelect.addEventListener("change", async () => {
      const nextProfile = memberUiProfileSelect.value;
      const targetId = configTargetMemberId || activeMemberId;
      if (targetId === activeMemberId) {
        applyUiProfile(nextProfile);
        applyMemberTheme(getActiveMemberObj(), nextProfile);
      }
      try {
        const resp = await privateFetch(`/api/household/members/${encodeURIComponent(targetId)}/ui_profile`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ui_profile: nextProfile }),
        });
        const d = await resp.json();
        if (resp.ok && d.ok && Array.isArray(d.members)) {
          applyMembers(d.members, targetId === activeMemberId ? (d.member || null) : null);
          renderConfigMemberBar();
          const targetObj = membersCache.find((m) => m.member_id === targetId);
          metaLine.textContent = `已为「${targetObj ? targetObj.display_name : targetId}」保存界面模式：${UI_PROFILE_LABELS[nextProfile] || nextProfile}`;
        }
      } catch (_) {}
      if (targetId === activeMemberId) {
        sendJson({ type: "set_ui_profile", ui_profile: nextProfile });
      }
    });
  }

  if (refreshNodeTasksBtn) {
    refreshNodeTasksBtn.addEventListener("click", refreshNodeTasks);
  }

  if (saveAgentPolicyBtn) {
    saveAgentPolicyBtn.addEventListener("click", saveAgentPolicy);
  }

  if (prefMaxRecordSlider) {
    prefMaxRecordSlider.addEventListener("input", () => {
      if (prefMaxRecordVal) prefMaxRecordVal.textContent = `${prefMaxRecordSlider.value} 秒`;
    });
    prefMaxRecordSlider.addEventListener("change", saveCurrentMemberAiPrefs);
  }
  if (prefMaxInputSlider) {
    prefMaxInputSlider.addEventListener("input", () => {
      if (prefMaxInputVal) prefMaxInputVal.textContent = `${prefMaxInputSlider.value} 字`;
    });
    prefMaxInputSlider.addEventListener("change", saveCurrentMemberAiPrefs);
  }
  prefMemoryMode?.addEventListener("change", saveCurrentMemberAiPrefs);
  prefToneStyle?.addEventListener("change", saveCurrentMemberAiPrefs);
  prefCustomToneNote?.addEventListener("change", saveCurrentMemberAiPrefs);
  if (prefReasoningDepthSlider) {
    prefReasoningDepthSlider.addEventListener("input", () => {
      const d = DEPTH_SLIDER_VALUES[Number(prefReasoningDepthSlider.value)] || "balanced";
      if (prefReasoningDepthVal) prefReasoningDepthVal.textContent = DEPTH_SLIDER_LABELS[d] || d;
    });
    prefReasoningDepthSlider.addEventListener("change", saveCurrentMemberAiPrefs);
  }
  if (prefOutputLengthSlider) {
    prefOutputLengthSlider.addEventListener("input", () => {
      const m = OUTPUT_LENGTH_VALUES[Number(prefOutputLengthSlider.value)] || "auto";
      if (prefOutputLengthVal) prefOutputLengthVal.textContent = OUTPUT_LENGTH_LABELS[m] || m;
    });
    prefOutputLengthSlider.addEventListener("change", saveCurrentMemberAiPrefs);
  }
  if (prefWebSearchCheck) {
    prefWebSearchCheck.addEventListener("change", saveCurrentMemberAiPrefs);
  }
  if (prefRecommendLinksCheck) {
    prefRecommendLinksCheck.addEventListener("change", saveCurrentMemberAiPrefs);
  }
  if (prefCnResourcesCheck) {
    prefCnResourcesCheck.addEventListener("change", () => {
      updateResourceSiteChipStates();
      saveCurrentMemberAiPrefs();
    });
  }
  if (prefOverseasResourcesCheck) {
    prefOverseasResourcesCheck.addEventListener("change", () => {
      updateResourceSiteChipStates();
      saveCurrentMemberAiPrefs();
    });
  }
  if (prefChildSafeCheck) {
    prefChildSafeCheck.addEventListener("change", () => {
      updateResourceSiteChipStates();
      saveCurrentMemberAiPrefs();
    });
  }
  if (prefResourceSitesGrid) {
    prefResourceSitesGrid.addEventListener("change", (ev) => {
      if (ev.target && ev.target.classList && ev.target.classList.contains("site-site-check")) {
        updateResourceSiteChipStates();
        saveCurrentMemberAiPrefs();
      }
    });
  }

  if (holdTalkBtn) {
    holdTalkBtn.addEventListener("contextmenu", (ev) => ev.preventDefault());
    holdTalkBtn.addEventListener("pointerdown", (ev) => {
      if ((ev.button && ev.button !== 0) || recording || startingRecording) return;
      ev.preventDefault();
      holdPointerId = ev.pointerId;
      try { holdTalkBtn.setPointerCapture(ev.pointerId); } catch (_) {}
      unlockPlaybackAudio();
      startRecording({ holdMode: true });
    });
    const releaseHold = (ev) => {
      if (holdPointerId === null || (ev.pointerId !== undefined && ev.pointerId !== holdPointerId)) return;
      const pointerId = holdPointerId;
      holdPointerId = null;
      if (recordingHoldMode) stopRecording(ev.type === "pointerup" && recording);
      try { holdTalkBtn.releasePointerCapture(pointerId); } catch (_) {}
    };
    holdTalkBtn.addEventListener("pointerup", releaseHold);
    holdTalkBtn.addEventListener("pointercancel", releaseHold);
    holdTalkBtn.addEventListener("lostpointercapture", releaseHold);
    window.addEventListener("pointerup", releaseHold);
    window.addEventListener("pointercancel", releaseHold);
    window.addEventListener("blur", releaseHold);
  }

  if (quickPhotoBtn && quickPhotoInput) {
    quickPhotoBtn.addEventListener("click", () => {
      unlockPlaybackAudio();
      if (photoChoiceSheet) {
        photoChoiceSheet.classList.toggle("hidden");
      } else {
        quickPhotoInput.click();
      }
    });
    if (photoChoiceCameraBtn) {
      photoChoiceCameraBtn.addEventListener("click", () => {
        if (photoChoiceSheet) photoChoiceSheet.classList.add("hidden");
        quickPhotoInput.click();
      });
    }
    if (photoChoiceAlbumBtn && quickAlbumInput) {
      photoChoiceAlbumBtn.addEventListener("click", () => {
        if (photoChoiceSheet) photoChoiceSheet.classList.add("hidden");
        quickAlbumInput.click();
      });
      quickAlbumInput.addEventListener("change", () => {
        const f = quickAlbumInput.files && quickAlbumInput.files[0];
        if (f) {
          const prompt = currentUiProfile === "child_easy"
            ? "请看看我选的这张图，用小朋友听得懂的话告诉我你看到了什么！"
            : "请看看这张图，简洁告诉我里面是什么或帮我读一下主要内容。";
          loadPhotoFile(f, prompt);
        }
        quickAlbumInput.value = "";
      });
    }
    if (photoChoiceBackBtn && photoChoiceSheet) {
      photoChoiceBackBtn.addEventListener("click", () => {
        photoChoiceSheet.classList.add("hidden");
      });
    }
    quickPhotoInput.addEventListener("change", () => {
      if (photoChoiceSheet) photoChoiceSheet.classList.add("hidden");
      const f = quickPhotoInput.files && quickPhotoInput.files[0];
      if (f) {
        const prompt = currentUiProfile === "child_easy"
          ? "请看看我拍的这张图，用小朋友听得懂的话告诉我你看到了什么！"
          : "请看看这张图，简洁告诉我里面是什么或帮我读一下主要内容。";
        loadPhotoFile(f, prompt);
      }
      quickPhotoInput.value = "";
    });
  }

  // Live turn user & bot action buttons
  if (liveEditQBtn) {
    liveEditQBtn.addEventListener("click", () => {
      const q = liveTurnMeta.userText || (userBubble ? userBubble.textContent.replace(/^我：/, "").trim() : "");
      if (q) openQuickKeyboardWithText(q);
    });
  }
  if (liveRecallQBtn) {
    liveRecallQBtn.addEventListener("click", () => recallTurn(liveTurnMeta.dbTurnId, null, true));
  }
  if (liveReplayBtn) {
    liveReplayBtn.addEventListener("click", () => {
      const txt = liveTurnMeta.botText || (botBubble ? botBubble.textContent.trim() : "");
      if (txt) replayAnswerVoice(txt, currentReply.emotion || "happy");
    });
  }
  if (liveLikeBtn) {
    liveLikeBtn.addEventListener("click", () => {
      liveTurnMeta.rating = liveTurnMeta.rating === 1 ? 0 : 1;
      rateTurnById(liveTurnMeta.dbTurnId, liveTurnMeta.rating, liveLikeBtn, liveDislikeBtn);
    });
  }
  if (liveDislikeBtn) {
    liveDislikeBtn.addEventListener("click", () => {
      liveTurnMeta.rating = liveTurnMeta.rating === -1 ? 0 : -1;
      rateTurnById(liveTurnMeta.dbTurnId, liveTurnMeta.rating, liveLikeBtn, liveDislikeBtn);
    });
  }
  if (liveRegenBtn) {
    liveRegenBtn.addEventListener("click", () => {
      const q = liveTurnMeta.userText || (userBubble ? userBubble.textContent.replace(/^我：/, "").trim() : "");
      const modelVal = liveRegenModelSelect ? liveRegenModelSelect.value : "";
      if (q) triggerQuestionTurn(q, { overrideBackend: modelVal });
    });
  }
  if (liveDeepBtn) {
    liveDeepBtn.addEventListener("click", () => {
      const q = liveTurnMeta.userText || (userBubble ? userBubble.textContent.replace(/^我：/, "").trim() : "");
      if (q) triggerQuestionTurn(q, { deepMode: true });
    });
  }
  if (liveCopyBtn) {
    liveCopyBtn.addEventListener("click", () => {
      const txt = liveTurnMeta.botText || (botBubble ? botBubble.textContent.trim() : "");
      if (txt) copyTextToClipboard(txt, liveCopyBtn);
    });
  }

  // Compact keyboard toggle button & inline composer bar
  if (keyboardToggleBtn && quickKeyboardBar) {
    keyboardToggleBtn.addEventListener("click", () => {
      const willOpen = quickKeyboardBar.classList.contains("hidden");
      quickKeyboardBar.classList.toggle("hidden", !willOpen);
      if (willOpen && quickKeyboardInput) {
        requestAnimationFrame(() => quickKeyboardInput.focus());
      }
    });
  }
  if (quickKeyboardCloseBtn && quickKeyboardBar) {
    quickKeyboardCloseBtn.addEventListener("click", () => {
      quickKeyboardBar.classList.add("hidden");
    });
  }
  if (quickKeyboardBar && quickKeyboardInput) {
    quickKeyboardBar.addEventListener("submit", (ev) => {
      ev.preventDefault();
      const val = quickKeyboardInput.value.trim();
      if (!val) return;
      quickKeyboardInput.value = "";
      triggerQuestionTurn(val);
    });
  }

  // Freehand settings are independent of Codex/Cursor desktop permissions.
  [freehandModelInput, freehandEffortSelect, freehandTimeoutInput].forEach((el) => {
    if (!el) return;
    el.addEventListener("change", () => {
      sendJson({
        type: "set_controls",
        advanced_token: advancedUnlockToken,
        freehand_model: freehandModelInput.value.trim() || "auto",
        freehand_effort: freehandEffortSelect.value,
        freehand_timeout_s: Number(freehandTimeoutInput.value || 60),
      });
    });
  });

  // Codex Exec / Cursor CLI runtime parameter switches
  function sendCliParamControls() {
    sendJson({
      type: "set_controls",
      codex_reasoning_effort: codexEffortSelect ? codexEffortSelect.value : "low",
      codex_timeout_s: codexTimeoutSelect ? Number(codexTimeoutSelect.value) : 60,
      codex_ephemeral: codexEphemeralCheck ? codexEphemeralCheck.checked : true,
      cursor_cli_model: cursorModelSelect ? cursorModelSelect.value : "auto",
      cursor_cli_mode: cursorModeSelect ? cursorModeSelect.value : "ask",
      cursor_cli_timeout_s: cursorTimeoutSelect ? Number(cursorTimeoutSelect.value) : 60,
    });
  }
  [codexEffortSelect, codexTimeoutSelect, codexEphemeralCheck, cursorModelSelect, cursorModeSelect, cursorTimeoutSelect].forEach((el) => {
    if (el) el.addEventListener("change", sendCliParamControls);
  });

  // Advanced-gated desktop Agent execution & MCP switches (Cedric / 爸爸 only)
  function sendAdvancedCliControls(event) {
    sendJson({
      type: "set_controls",
      advanced_token: advancedUnlockToken,
      codex_sandbox_mode: codexSandboxSelect ? codexSandboxSelect.value : "read-only",
      codex_trust_mcp: codexTrustMcpCheck ? codexTrustMcpCheck.checked : false,
      cursor_exec_mode: cursorExecModeSelect ? cursorExecModeSelect.value : "ask",
      cursor_approve_mcps: cursorApproveMcpsCheck ? cursorApproveMcpsCheck.checked : false,
      agent_workspace_dir: agentWorkspaceSelect ? agentWorkspaceSelect.value : "",
      tts_engine_mode: ttsEngineModeSelect ? ttsEngineModeSelect.value : "kokoro",
    });
    saveSelectedMemberAdvancedPolicy(event);
  }
  [codexSandboxSelect, codexTrustMcpCheck, cursorExecModeSelect, cursorApproveMcpsCheck, agentWorkspaceSelect, ttsEngineModeSelect].forEach((el) => {
    if (el) el.addEventListener("change", sendAdvancedCliControls);
  });

  async function openAdvancedUnlockDialog() {
    if (!advancedUnlockModal) return;
    if (advancedUnlockToken && advancedConfigPanel && !advancedConfigPanel.classList.contains("hidden")) {
      // Already unlocked: scroll into view
      advancedConfigPanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
      return;
    }
    if (advancedModalMsg) advancedModalMsg.textContent = "";
    if (advancedPasscodeInput) advancedPasscodeInput.value = "";
    if (advancedSetupCode1) advancedSetupCode1.value = "";
    if (advancedSetupCode2) advancedSetupCode2.value = "";
    try {
      const resp = await privateFetch(`/api/parent/advanced/status?member_id=${encodeURIComponent(activeMemberId)}`);
      const st = await resp.json();
      if (!st.is_admin) {
        if (metaLine) metaLine.textContent = "高级配置仅限 Cedric / 爸爸角色使用";
        return;
      }
      if (st.passcode_configured) {
        if (advancedSetupForm) advancedSetupForm.classList.add("hidden");
        if (advancedUnlockMethods) advancedUnlockMethods.classList.remove("hidden");
        advancedUnlockModal.classList.remove("hidden");
        setTimeout(() => { if (advancedPasscodeInput) advancedPasscodeInput.focus(); }, 60);
      } else {
        if (advancedSetupForm) advancedSetupForm.classList.remove("hidden");
        if (advancedUnlockMethods) advancedUnlockMethods.classList.add("hidden");
        advancedUnlockModal.classList.remove("hidden");
        setTimeout(() => { if (advancedSetupCode1) advancedSetupCode1.focus(); }, 60);
      }
    } catch (_) {
      if (metaLine) metaLine.textContent = "无法读取高级配置状态，请重试";
    }
  }

  if (advancedConfigToggleBtn) {
    advancedConfigToggleBtn.addEventListener("click", openAdvancedUnlockDialog);
  }
  if (advancedLockNowBtn) {
    advancedLockNowBtn.addEventListener("click", () => {
      lockAdvancedConfig(true, "manual");
      if (metaLine) metaLine.textContent = "高级配置已立即锁定";
    });
  }
  if (advancedModalCloseBtn) {
    advancedModalCloseBtn.addEventListener("click", () => {
      if (advancedUnlockModal) advancedUnlockModal.classList.add("hidden");
    });
  }
  if (advancedUnlockModal) {
    advancedUnlockModal.addEventListener("click", (ev) => {
      if (ev.target === advancedUnlockModal) advancedUnlockModal.classList.add("hidden");
    });
  }
  if (advancedSetupForm) {
    advancedSetupForm.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const c1 = (advancedSetupCode1 ? advancedSetupCode1.value : "").trim();
      const c2 = (advancedSetupCode2 ? advancedSetupCode2.value : "").trim();
      if (!/^\d{6}$/.test(c1)) {
        if (advancedModalMsg) advancedModalMsg.textContent = "请输入 6 位纯数字密码";
        return;
      }
      if (c1 !== c2) {
        if (advancedModalMsg) advancedModalMsg.textContent = "两次输入的 6 位密码不一致";
        return;
      }
      try {
        const resp = await privateFetch("/api/parent/advanced/setup_passcode", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ member_id: activeMemberId, passcode: c1 }),
        });
        const d = await resp.json();
        if (resp.ok && d.ok) {
          unlockAdvancedConfigUI(d.advanced_token, d.expires_in_s, "已设置 6 位高级密码并解锁");
          if (metaLine) metaLine.textContent = "6 位高级密码已设置并解锁高级配置";
        } else {
          if (advancedModalMsg) advancedModalMsg.textContent = `设置失败：${d.error || "请重试"}`;
        }
      } catch (_) {
        if (advancedModalMsg) advancedModalMsg.textContent = "网络请求失败，请重试";
      }
    });
  }
  if (advancedPasscodeForm) {
    advancedPasscodeForm.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const code = (advancedPasscodeInput ? advancedPasscodeInput.value : "").trim();
      if (!/^\d{6}$/.test(code)) {
        if (advancedModalMsg) advancedModalMsg.textContent = "请输入 6 位数字密码";
        return;
      }
      try {
        const resp = await privateFetch("/api/parent/advanced/unlock", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ member_id: activeMemberId, method: "passcode", passcode: code }),
        });
        const d = await resp.json();
        if (resp.ok && d.ok) {
          unlockAdvancedConfigUI(d.advanced_token, d.expires_in_s, "已通过 6 位高级密码验证");
          if (metaLine) metaLine.textContent = "高级配置已通过 6 位密码解锁";
        } else {
          if (advancedModalMsg) advancedModalMsg.textContent = "6 位密码不正确，请重试";
          if (advancedPasscodeInput) { advancedPasscodeInput.value = ""; advancedPasscodeInput.focus(); }
        }
      } catch (_) {
        if (advancedModalMsg) advancedModalMsg.textContent = "验证请求失败，请重试";
      }
    });
  }
  if (changePasscodeForm) {
    changePasscodeForm.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const code = (newAdvancedPasscodeInput ? newAdvancedPasscodeInput.value : "").trim();
      if (!/^\d{6}$/.test(code)) {
        if (changePasscodeStatusLine) changePasscodeStatusLine.textContent = "请输入 6 位纯数字";
        return;
      }
      try {
        const resp = await privateFetch("/api/parent/advanced/setup_passcode", {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Advanced-Token": advancedUnlockToken },
          body: JSON.stringify({ member_id: activeMemberId, passcode: code, advanced_token: advancedUnlockToken }),
        });
        const d = await resp.json();
        if (resp.ok && d.ok) {
          advancedUnlockToken = d.advanced_token || advancedUnlockToken;
          if (newAdvancedPasscodeInput) newAdvancedPasscodeInput.value = "";
          if (changePasscodeStatusLine) changePasscodeStatusLine.textContent = "✅ 6 位高级密码已更新";
        } else {
          if (changePasscodeStatusLine) changePasscodeStatusLine.textContent = `更新失败：${d.error || "请先解锁"}`;
        }
      } catch (_) {
        if (changePasscodeStatusLine) changePasscodeStatusLine.textContent = "请求失败，请重试";
      }
    });
  }

  if (childQuickChips) {
    childQuickChips.addEventListener("click", (ev) => {
      const btn = ev.target && ev.target.closest ? ev.target.closest(".quick-chip") : null;
      if (!btn) return;
      const prompt = (btn.dataset.prompt || "").trim();
      if (!prompt) return;
      unlockPlaybackAudio();
      stopPlayback();
      beginNewUserTurn(btn.textContent.trim());
      setVisualState("thinking", "curious");
      sendJson({ type: "text_turn", text: prompt });
    });
  }

  const openVoiceprintBtn = document.getElementById("openVoiceprintBtn");
  if (openVoiceprintBtn) openVoiceprintBtn.addEventListener("click", openVoiceprintEntry);
  if (enrollVoiceprintBtn) {
    enrollVoiceprintBtn.addEventListener("click", recordAndEnrollVoiceprint);
  }

  if (clearMemberVpBtn) {
    clearMemberVpBtn.addEventListener("click", async () => {
      const target = getSelectedVoiceprintMember();
      const targetId = target ? target.member_id : activeMemberId;
      const targetName = target ? target.display_name : targetId;
      if (!confirm(`确定删除「${targetName}」的本地声纹样本吗？`)) return;
      await privateFetch(`/api/household/voiceprints?member_id=${encodeURIComponent(targetId)}`, { method: "DELETE" });
      refreshVoiceprintStatus();
      metaLine.textContent = `已清空「${targetName}」的本地声纹样本`;
    });
  }

  if (clearAllVpBtn) {
    clearAllVpBtn.addEventListener("click", async () => {
      if (!confirm("确定清空全部成员的本地声纹样本吗？")) return;
      await privateFetch("/api/household/voiceprints", { method: "DELETE" });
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
      const resp = await privateFetch("/api/household/memories", {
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
    const turnImages = pendingVisionFrames.slice(0, 2);
    if (!val && turnImages.length === 0) return;
    textInput.value = "";
    stopPlayback();
    clearPendingPhotos();
    beginNewUserTurn(turnImages.length > 0 ? `[📷×${turnImages.length}] ${val || "看看这张图"}` : val);
    setVisualState("thinking", "curious");
    const payload = { type: "text_turn", text: val };
    if (turnImages.length > 0) payload.images = turnImages;
    sendJson(payload);
  });

  if (visionToggleBtn) {
    visionToggleBtn.addEventListener("click", () => {
      if (visionPanel && !visionPanel.classList.contains("hidden")) {
        closeCamera();
      } else {
        openCamera();
      }
    });
  }

  if (closeCameraBtn) {
    closeCameraBtn.addEventListener("click", closeCamera);
  }

  if (snapFrameBtn) {
    snapFrameBtn.addEventListener("click", () => {
      const cap = captureVideoFrame("snap");
      if (cap) {
        appendPendingVisionFrame(cap.frame);
        metaLine.textContent = pendingVisionFrames.length >= 2
          ? "已拍下前后 2 张对比画面，点“对比两张图”或说话让小树找变化吧"
          : "已拍下第 1 张画面，可直接问小树，或再拍 1 张做前后对比";
      }
    });
  }

  if (photoFileInput) {
    photoFileInput.addEventListener("change", () => {
      const f = photoFileInput.files && photoFileInput.files[0];
      if (f) loadPhotoFile(f);
      photoFileInput.value = "";
    });
  }

  if (clearPhotoBtn) {
    clearPhotoBtn.addEventListener("click", clearPendingPhotos);
  }

  if (askPhotoNowBtn) {
    askPhotoNowBtn.addEventListener("click", () => {
      if (pendingVisionFrames.length === 0) return;
      unlockPlaybackAudio();
      stopPlayback();
      const imgs = pendingVisionFrames.slice(0, 2);
      clearPendingPhotos();
      const isCompare = imgs.length >= 2;
      beginNewUserTurn(isCompare ? "[📷×2 前后对比] 请帮我看看这两张画面发生了什么变化！" : "[📷×1] 请帮我看看这张图！");
      setVisualState("thinking", "curious");
      sendJson({
        type: "text_turn",
        text: isCompare
          ? "请仔细对比这两张按顺序拍下的画面，告诉我哪些物体位置、数字或状态发生了变化，并用清晰易懂的话总结出来！"
          : "请看看这张画面，用小朋友听得懂的话告诉我你看到了什么！",
        images: imgs,
      });
    });
  }

  if (thinkingMotionSelect) {
    let savedMotion = "vivid";
    try {
      savedMotion = localStorage.getItem(THINKING_MOTION_KEY) || "vivid";
    } catch (_e) {}
    applyThinkingMotionPreset(savedMotion, false);
    thinkingMotionSelect.addEventListener("change", () => {
      applyThinkingMotionPreset(thinkingMotionSelect.value, true);
      updateStageMetaDisplay();
    });
  } else {
    applyThinkingMotionPreset("vivid", false);
  }

  if (memberThemeSelect) {
    memberThemeSelect.addEventListener("change", () => {
      const nextPref = memberThemeSelect.value || "auto";
      const targetId = activeMemberId || configTargetMemberId || "default";
      saveMemberThemePref(targetId, nextPref);
      applyMemberTheme(getActiveMemberObj(), currentUiProfile, nextPref);
      const themeNames = {
        auto: "按角色自动匹配",
        storybook: "晨曦绘本森林",
        sanctuary: "莫兰迪丝绒沙龙",
        aurora: "极光磨砂中枢",
        warmtea: "温润茶韵大字版",
      };
      if (metaLine) {
        metaLine.textContent = `已切换视觉主题：${themeNames[nextPref] || nextPref}`;
      }
    });
  }
  applyMemberTheme(getActiveMemberObj(), currentUiProfile);

  connectWs();
})();
