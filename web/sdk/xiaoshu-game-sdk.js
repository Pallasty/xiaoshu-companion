/**
 * Xiaoshu Game Companion SDK v1.0
 *
 * Zero-dependency browser SDK + optional floating playmate widget for HTML5/Canvas/Godot/Web games.
 *
 * Quick start:
 *   const companion = await XiaoshuCompanion.create({
 *     gameId: "star_maze",
 *     gameName: "小树星光寻宝",
 *     widget: true,
 *   });
 *   await companion.reportEvent("level_clear", "第1关收集了全部3颗星星！");
 *   await companion.ask("我现在该往哪走？", { canvas: document.getElementById("gameCanvas") });
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.XiaoshuCompanion = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const EMOTION_EMOJI = {
    happy: "🌱",
    excited: "✨",
    proud: "🌟",
    curious: "🔍",
    thinking: "🧠",
    gentle: "💚",
    calm: "🍃",
  };

  function captureCanvasFrame(canvas, maxLongEdge = 768, quality = 0.84) {
    if (!canvas || typeof canvas.toDataURL !== "function") return null;
    const w = canvas.width || 0;
    const h = canvas.height || 0;
    if (!w || !h) return null;
    let src = canvas;
    const longEdge = Math.max(w, h);
    if (longEdge > maxLongEdge) {
      const scale = maxLongEdge / longEdge;
      const off = document.createElement("canvas");
      off.width = Math.max(1, Math.round(w * scale));
      off.height = Math.max(1, Math.round(h * scale));
      const ctx = off.getContext("2d");
      if (ctx) {
        ctx.drawImage(canvas, 0, 0, off.width, off.height);
        src = off;
      }
    }
    try {
      const dataUrl = src.toDataURL("image/jpeg", quality);
      const idx = dataUrl.indexOf(";base64,");
      return idx >= 0
        ? { b64: dataUrl.slice(idx + 8), mime_type: "image/jpeg", tag: "game_canvas" }
        : null;
    } catch (_) {
      return null;
    }
  }

  class FloatingWidget {
    constructor(client, opts) {
      this.client = client;
      this.opts = opts || {};
      this.muted = false;
      this.collapsed = false;
      this._canvasProvider = typeof this.opts.getCanvas === "function" ? this.opts.getCanvas : null;
      this._contextProvider = typeof this.opts.getGameContext === "function" ? this.opts.getGameContext : null;
      this._mount();
    }

    _mount() {
      if (typeof document === "undefined") return;
      if (!document.getElementById("xsc-widget-style")) {
        const st = document.createElement("style");
        st.id = "xsc-widget-style";
        st.textContent = `
          .xsc-dock {
            position: fixed; right: 18px; bottom: 18px; z-index: 99999;
            width: 300px; max-width: calc(100vw - 24px);
            font-family: -apple-system, BlinkMacSystemFont, "Noto Sans CJK SC", sans-serif;
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(12px);
            border: 1.5px solid rgba(16, 185, 129, 0.35);
            border-radius: 18px;
            box-shadow: 0 12px 32px rgba(15, 23, 42, 0.16);
            color: #0f172a;
            overflow: hidden;
            transition: transform 0.2s ease, opacity 0.2s ease;
          }
          .xsc-dock.is-collapsed { width: auto; border-radius: 999px; }
          .xsc-head {
            display: flex; align-items: center; justify-content: space-between;
            padding: 8px 12px; gap: 8px;
            background: linear-gradient(135deg, #ecfdf5 0%, #e0f2fe 100%);
            cursor: move; user-select: none;
          }
          .xsc-title { display: flex; align-items: center; gap: 6px; font-weight: 700; font-size: 13px; color: #065f46; }
          .xsc-avatar { font-size: 18px; line-height: 1; }
          .xsc-tools { display: flex; gap: 4px; }
          .xsc-btn {
            border: none; background: rgba(255,255,255,0.85); color: #0f172a;
            border-radius: 8px; padding: 3px 7px; font-size: 12px; cursor: pointer;
          }
          .xsc-btn:hover { background: #ffffff; }
          .xsc-body { padding: 10px 12px; display: flex; flex-direction: column; gap: 8px; }
          .xsc-dock.is-collapsed .xsc-body { display: none; }
          .xsc-bubble {
            font-size: 13px; line-height: 1.5; min-height: 36px; max-height: 130px; overflow-y: auto;
            background: #f8fafc; border-radius: 12px; padding: 8px 10px;
            border: 1px solid rgba(148, 163, 184, 0.25);
          }
          .xsc-lens {
            margin-top: 4px; display: inline-block; font-size: 11px; color: #0369a1;
            background: #e0f2fe; border-radius: 999px; padding: 1px 8px;
          }
          .xsc-form { display: flex; gap: 6px; }
          .xsc-input {
            flex: 1; border: 1px solid #cbd5e1; border-radius: 10px; padding: 6px 8px;
            font-size: 12px; outline: none;
          }
          .xsc-input:focus { border-color: #10b981; }
          .xsc-send {
            border: none; border-radius: 10px; padding: 6px 10px; font-size: 12px; font-weight: 700;
            background: #10b981; color: #ffffff; cursor: pointer;
          }
          .xsc-send:disabled { opacity: 0.55; cursor: wait; }
        `;
        document.head.appendChild(st);
      }

      const dock = document.createElement("div");
      dock.className = "xsc-dock";
      dock.innerHTML = `
        <div class="xsc-head">
          <div class="xsc-title">
            <span class="xsc-avatar" data-xsc-avatar>🌱</span>
            <span>小树游戏伴侣</span>
          </div>
          <div class="xsc-tools">
            <button class="xsc-btn" type="button" data-xsc-canvas title="截屏请小树看局势">👀</button>
            <button class="xsc-btn" type="button" data-xsc-mute title="静音/开声">🔊</button>
            <button class="xsc-btn" type="button" data-xsc-toggle title="折叠/展开">–</button>
          </div>
        </div>
        <div class="xsc-body">
          <div class="xsc-bubble" data-xsc-bubble>小树已就位！随时陪你闯关哦～</div>
          <form class="xsc-form" data-xsc-form>
            <input class="xsc-input" data-xsc-input type="text" placeholder="问小树怎么过关…" />
            <button class="xsc-send" data-xsc-send type="submit">问小树</button>
          </form>
        </div>
      `;
      document.body.appendChild(dock);
      this.el = dock;
      this.avatarEl = dock.querySelector("[data-xsc-avatar]");
      this.bubbleEl = dock.querySelector("[data-xsc-bubble]");
      this.inputEl = dock.querySelector("[data-xsc-input]");
      this.sendEl = dock.querySelector("[data-xsc-send]");
      this.muteBtn = dock.querySelector("[data-xsc-mute]");
      this.toggleBtn = dock.querySelector("[data-xsc-toggle]");
      this.canvasBtn = dock.querySelector("[data-xsc-canvas]");

      this.muteBtn.addEventListener("click", () => {
        this.muted = !this.muted;
        this.muteBtn.textContent = this.muted ? "🔇" : "🔊";
        if (this.muted) this.client.stopAudio();
      });
      this.toggleBtn.addEventListener("click", () => {
        this.collapsed = !this.collapsed;
        this.el.classList.toggle("is-collapsed", this.collapsed);
        this.toggleBtn.textContent = this.collapsed ? "+" : "–";
      });
      this.canvasBtn.addEventListener("click", async () => {
        const canvas = this._canvasProvider ? this._canvasProvider() : document.querySelector("canvas");
        const ctx = this._contextProvider ? this._contextProvider() : undefined;
        await this._handleAsk("请看看当前画面，用一句话告诉我下一步怎么走最好！", canvas, ctx);
      });
      dock.querySelector("[data-xsc-form]").addEventListener("submit", async (e) => {
        e.preventDefault();
        const text = (this.inputEl.value || "").trim();
        if (!text) return;
        this.inputEl.value = "";
        const canvas = this._canvasProvider ? this._canvasProvider() : null;
        const ctx = this._contextProvider ? this._contextProvider() : undefined;
        await this._handleAsk(text, canvas, ctx);
      });

      this._enableDrag(dock.querySelector(".xsc-head"));
    }

    _enableDrag(handle) {
      if (!handle || !this.el) return;
      let dragging = false;
      let ox = 0;
      let oy = 0;
      handle.addEventListener("pointerdown", (ev) => {
        if (ev.target && ev.target.closest("button")) return;
        dragging = true;
        const rect = this.el.getBoundingClientRect();
        ox = ev.clientX - rect.left;
        oy = ev.clientY - rect.top;
        handle.setPointerCapture(ev.pointerId);
      });
      handle.addEventListener("pointermove", (ev) => {
        if (!dragging) return;
        const x = Math.max(8, Math.min(window.innerWidth - this.el.offsetWidth - 8, ev.clientX - ox));
        const y = Math.max(8, Math.min(window.innerHeight - this.el.offsetHeight - 8, ev.clientY - oy));
        this.el.style.left = `${x}px`;
        this.el.style.top = `${y}px`;
        this.el.style.right = "auto";
        this.el.style.bottom = "auto";
      });
      handle.addEventListener("pointerup", () => {
        dragging = false;
      });
    }

    async _handleAsk(text, canvas, gameContext) {
      this.setBubble("小树正在看画面想办法…", "thinking");
      this.sendEl.disabled = true;
      try {
        await this.client.ask(text, {
          canvas,
          gameContext,
          wantAudio: !this.muted,
        });
      } catch (err) {
        this.setBubble(`请求小树失败：${err.message || err}`, "gentle");
      } finally {
        this.sendEl.disabled = false;
      }
    }

    setBubble(text, emotion = "happy", lensBadge = "") {
      if (!this.bubbleEl) return;
      this.avatarEl.textContent = EMOTION_EMOJI[emotion] || "🌱";
      this.bubbleEl.textContent = text || "";
      if (lensBadge) {
        const badge = document.createElement("div");
        badge.className = "xsc-lens";
        badge.textContent = `🔍 ${lensBadge}`;
        this.bubbleEl.appendChild(badge);
      }
    }

    destroy() {
      if (this.el && this.el.parentNode) {
        this.el.parentNode.removeChild(this.el);
      }
    }
  }

  class XiaoshuGameClient {
    constructor(options) {
      this.baseUrl = String(options.baseUrl || (typeof location !== "undefined" ? location.origin : "")).replace(/\/+$/, "");
      this.gameId = options.gameId;
      this.gameName = options.gameName || options.gameId;
      this.memberId = options.memberId || "";
      this.sessionId = "";
      this.sessionToken = "";
      this.sandbox = null;
      this._currentAudio = null;
      this.widget = null;
      this._opts = options || {};
    }

    _headers() {
      const h = { "Content-Type": "application/json" };
      if (this.sessionToken) {
        h["X-Companion-Token"] = this.sessionToken;
      }
      return h;
    }

    async connect() {
      const resp = await fetch(`${this.baseUrl}/api/v1/companion/sessions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          game_id: this.gameId,
          game_name: this.gameName,
          member_id: this.memberId || undefined,
          event_cooldown_s: this._opts.eventCooldownS,
          game_context: this._opts.initialContext,
        }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        throw new Error(data.error || `HTTP ${resp.status}`);
      }
      this.sessionId = data.session_id;
      this.sessionToken = data.session_token;
      this.memberId = data.member_id;
      this.sandbox = data.sandbox || null;
      if (this._opts.widget) {
        this.widget = new FloatingWidget(this, this._opts);
      }
      return data;
    }

    stopAudio() {
      if (this._currentAudio) {
        try {
          this._currentAudio.pause();
          this._currentAudio.src = "";
        } catch (_) {}
        this._currentAudio = null;
      }
    }

    playBase64Wav(b64) {
      if (!b64 || typeof Audio === "undefined") return;
      if (this.widget && this.widget.muted) return;
      // Preempt stale commentary so game speech always reflects the latest moment.
      this.stopAudio();
      const audio = new Audio(`data:audio/wav;base64,${b64}`);
      this._currentAudio = audio;
      audio.play().catch(() => {});
    }

    async ask(text, opts = {}) {
      const frames = Array.isArray(opts.frames) ? opts.frames.slice(0, 2) : [];
      if (opts.canvas) {
        const snap = captureCanvasFrame(opts.canvas);
        if (snap) frames.push(snap);
      }
      const resp = await fetch(`${this.baseUrl}/api/v1/companion/turn`, {
        method: "POST",
        headers: this._headers(),
        body: JSON.stringify({
          session_id: this.sessionId || undefined,
          game_id: this.gameId,
          text: text || "",
          frames,
          game_context: opts.gameContext,
          want_audio: opts.wantAudio !== false,
          output_length_mode: opts.outputLengthMode || "short",
        }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        throw new Error(data.error || `HTTP ${resp.status}`);
      }
      if (this.widget && data.reply) {
        this.widget.setBubble(data.reply, data.emotion, data.vision_lens_badge);
      }
      if (data.audio_wav_b64) {
        this.playBase64Wav(data.audio_wav_b64);
      }
      return data;
    }

    async reportEvent(eventType, summary, opts = {}) {
      const frames = Array.isArray(opts.frames) ? opts.frames.slice(0, 2) : [];
      if (opts.canvas) {
        const snap = captureCanvasFrame(opts.canvas);
        if (snap) frames.push(snap);
      }
      const resp = await fetch(`${this.baseUrl}/api/v1/companion/event`, {
        method: "POST",
        headers: this._headers(),
        body: JSON.stringify({
          session_id: this.sessionId || undefined,
          game_id: this.gameId,
          event_type: eventType,
          summary,
          priority: opts.priority,
          force_speak: Boolean(opts.forceSpeak),
          want_audio: opts.wantAudio !== false && !(this.widget && this.widget.muted),
          game_context: opts.gameContext,
          frames,
        }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        throw new Error(data.error || `HTTP ${resp.status}`);
      }
      if (data.spoken && data.reply) {
        if (this.widget) {
          this.widget.setBubble(data.reply, data.emotion, data.vision_lens_badge);
        }
        if (data.audio_wav_b64) {
          this.playBase64Wav(data.audio_wav_b64);
        }
      }
      return data;
    }

    async loadMemories(limit = 20) {
      const qs = new URLSearchParams({ limit: String(limit) });
      if (this.memberId) qs.set("member_id", this.memberId);
      const resp = await fetch(`${this.baseUrl}/api/v1/companion/memory/${encodeURIComponent(this.gameId)}?${qs}`);
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      return data.memories || [];
    }

    async saveMemory(memKey, content, category = "note") {
      const resp = await fetch(`${this.baseUrl}/api/v1/companion/memory/${encodeURIComponent(this.gameId)}`, {
        method: "POST",
        headers: this._headers(),
        body: JSON.stringify({
          member_id: this.memberId || undefined,
          mem_key: memKey,
          content,
          category,
        }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      return data.memory;
    }

    async close() {
      this.stopAudio();
      if (this.widget) {
        this.widget.destroy();
        this.widget = null;
      }
      if (!this.sessionId) return;
      await fetch(`${this.baseUrl}/api/v1/companion/sessions/${encodeURIComponent(this.sessionId)}`, {
        method: "DELETE",
        headers: this._headers(),
      }).catch(() => {});
      this.sessionId = "";
      this.sessionToken = "";
    }
  }

  return {
    version: "1.0.0",
    captureCanvasFrame,
    async create(options) {
      const client = new XiaoshuGameClient(options || {});
      await client.connect();
      return client;
    },
  };
});
