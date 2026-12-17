(function () {
  "use strict";

  const ROOM = "MAIN";
  const FALLBACK_AVATAR =
    "data:image/svg+xml;utf8," +
    encodeURIComponent(
      '<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256">' +
      '<rect width="256" height="256" fill="#28283f"/>' +
      '<circle cx="128" cy="96" r="44" fill="#9a9ab0"/>' +
      '<ellipse cx="128" cy="200" rx="72" ry="52" fill="#9a9ab0"/></svg>'
    );

  const els = {
    joinUrl: document.getElementById("join-url"),
    playerGrid: document.getElementById("player-grid"),
    playerCount: document.getElementById("player-count"),
    castRow: document.getElementById("cast-avatars"),
    startBtn: document.getElementById("start-game-btn"),
    resetLobbyBtn: document.getElementById("reset-lobby-btn"),
    startHint: document.getElementById("start-hint"),
    ttsSpeaker: document.getElementById("tts-speaker"),
    ttsStatus: document.getElementById("tts-status"),
    ttsEnable: document.getElementById("tts-enable"),
  };

  let ws = null;
  let config = null;

  // ---------- Audio autoplay unlock ----------
  // Browsers block programmatic audio until the user interacts with the page.
  // Resume an AudioContext on the first gesture; if playback is still refused,
  // show a manual "Enable Sound" button.
  let audioCtx = null;
  function unlockAudio() {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return;
    if (!audioCtx) audioCtx = new Ctx();
    if (audioCtx.state === "suspended") audioCtx.resume();
  }
  window.addEventListener("pointerdown", unlockAudio);
  window.addEventListener("keydown", unlockAudio);

  // Join URL — show the full URL using the host's LAN IP (detected via WebRTC STUN)
  // so phones on the same network can open it directly.
  function setJoinUrl(url) {
    els.joinUrl.textContent = url + "/play";
  }

  setJoinUrl(window.location.origin);

  (function detectLanIp() {
    if (!window.RTCPeerConnection) return;
    const rtc = new RTCPeerConnection({ iceServers: [{ urls: "stun:stun.l.google.com:19302" }] });
    const timer = setTimeout(() => rtc.close(), 3500);
    rtc.createDataChannel("");
    rtc.onicecandidate = (evt) => {
      if (!evt.candidate) return;
      const m = evt.candidate.candidate.match(/(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})/);
      if (!m) return;
      const ip = m[1];
      const parts = ip.split(".").map(Number);
      const isLan =
        parts[0] === 10 ||
        (parts[0] === 192 && parts[1] === 168) ||
        (parts[0] === 172 && parts[1] >= 16 && parts[1] <= 31);
      if (isLan) {
        setJoinUrl(`${window.location.protocol}//${ip}:${window.location.port}`);
        clearTimeout(timer);
        rtc.close();
      }
    };
    rtc.onconnectionstatechange = () => {
      if (rtc.connectionState === "closed") clearTimeout(timer);
    };
  })();

  // ---------- TTS queue state (strict non-overlapping) ----------
  // At most ONE normal Kokoro clip plays at a time. The single exception is a
  // judge-argument: a speak message carrying interrupt:true starts a second
  // clip on top so two judges can talk over each other while arguing.
  const audioQueue = [];
  let isPlayingAudio = false;   // a normal clip is in the drain pipeline
  let activeAudios = [];        // Audio elements actually producing sound now
  let currentAudio = null;      // the Audio owned by the main drain loop
  let currentResolve = null;    // resolve() of the pending playBlob promise

  // ---------- WebSocket ----------
  function connect() {
    const wsProtocol = window.location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${wsProtocol}://${window.location.host}/ws/lobby/${ROOM}`);

    ws.onopen = () => {
      els.ttsStatus.textContent = "Connected ✓";
    };

    ws.onmessage = (evt) => {
      let msg;
      try { msg = JSON.parse(evt.data); } catch (e) { return; }
      handleMessage(msg);
    };

    ws.onclose = () => {
      els.ttsStatus.textContent = "Disconnected — retrying…";
      setTimeout(connect, 2000);
    };

    ws.onerror = () => ws.close();
  }

  function handleMessage(msg) {
    if (msg.type === "room_update") {
      renderPlayers(msg.players || []);
      if (msg.cast && Array.isArray(msg.cast)) renderCast(msg.cast);
      const connectedCount = (msg.players || []).filter((p) => p.connected).length;
      els.startBtn.disabled = connectedCount < 2 || msg.game_started;
      els.startHint.textContent = msg.game_started
        ? "Game already in progress!"
        : connectedCount >= 2 ? "All systems go — hit start!" : "Need at least 2 connected players to start.";
    } else if (msg.type === "speak" || msg.type === "speak_batch") {
      handleSpeak(msg);
    } else if (msg.type === "game_started") {
      els.startBtn.disabled = true;
      els.startHint.textContent = "Game started! 🚀";
    } else if (msg.type === "lobby_reset") {
      clearAudioQueue();
      els.startHint.textContent = "Lobby reset — new game ready!";
    } else if (msg.type === "error") {
      els.ttsStatus.textContent = "Server: " + msg.detail;
    }
  }

  // ---------- Rendering ----------
  function renderPlayers(players) {
    els.playerCount.textContent = players.length;
    els.playerGrid.innerHTML = "";
    if (players.length === 0) {
      els.playerGrid.innerHTML = '<p class="empty-hint">No one here yet… share the URL above!</p>';
      return;
    }
    players.forEach((p) => {
      const card = document.createElement("div");
      card.className = "portrait-card" + (p.connected ? "" : " away");

      const img = document.createElement("img");
      img.className = "portrait-img";
      img.alt = p.nickname ? p.nickname + "'s portrait" : "Player portrait";
      img.src = p.avatar || FALLBACK_AVATAR;
      img.onerror = () => { img.onerror = null; img.src = FALLBACK_AVATAR; };
      card.appendChild(img);

      const nick = document.createElement("div");
      nick.className = "portrait-nick";
      nick.textContent = p.nickname || "Player";
      card.appendChild(nick);

      if (!p.connected) {
        const badge = document.createElement("div");
        badge.className = "reconnect-badge";
        badge.textContent = "Reconnecting…";
        card.appendChild(badge);

        const kick = document.createElement("button");
        kick.className = "btn btn-secondary btn-small kick-btn";
        kick.textContent = "✕ Remove from Lobby";
        kick.title = "Stop waiting for this player — their seat will be freed";
        kick.addEventListener("click", () => {
          if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: "kick", data: { player_id: p.player_id } }));
          }
        });
        card.appendChild(kick);
      }

      els.playerGrid.appendChild(card);
    });
  }

  function renderCast(cast) {
    cast.forEach((card, i) => {
      const el = document.getElementById("cast-name-" + i);
      if (el && card.name) el.textContent = card.name;
    });
  }

  function highlightSpeaker(role) {
    els.castRow.querySelectorAll(".cast-avatar").forEach((a) => a.classList.remove("speaking"));
    if (!role) return;
    const el = els.castRow.querySelector(`[data-role="${role}"]`);
    if (el) el.classList.add("speaking");
  }

  // ---------- TTS audio queue ----------
  // Judge rounds are produced server-side against STANDARD_JUDGING_SCHEMA and
  // BRAWL_JUDGING_SCHEMA (see schemas.py); their judge_reviews entries arrive
  // as speak / speak_batch messages. Reviews that belong to a live argument
  // between two judges carry interrupt:true and may talk over the clip on
  // air — every other Kokoro clip plays strictly one at a time.
  function handleSpeak(msg) {
    const items = msg.type === "speak_batch" ? (msg.items || []) : [msg];
    items.forEach((item) => {
      // interrupt:true marks a judge-argument line: it may talk over the clip
      // currently on air. Everything else queues strictly behind it.
      if (item.interrupt) {
        playInterrupt(item);
      } else {
        audioQueue.push({
          role: item.role || item.speaker || null,
          speaker: item.speaker_name || item.speaker || "Announcer",
          text: item.text || "",
          voice: item.voice || null,
        });
      }
    });
    if (!isPlayingAudio) pumpQueue();
  }

  let interruptClip = null;

  async function pumpQueue() {
    if (isPlayingAudio) return;
    isPlayingAudio = true;
    try {
      while (audioQueue.length > 0) {
        const item = audioQueue.shift();
        els.ttsSpeaker.textContent = item.speaker;
        els.ttsStatus.textContent = "Speaking…";
        highlightSpeaker(item.role);
        await playItem(item);
        // Keep the single slot held while an interrupt clip still talks over it.
        while (interruptClip && audioQueue.length > 0 && !interruptClip.done) {
          await new Promise((r) => setTimeout(r, 50));
        }
      }
    } finally {
      isPlayingAudio = false;
      currentAudio = null;
      interruptClip = null;
      els.ttsSpeaker.textContent = "—";
      els.ttsStatus.textContent = "Idle";
      highlightSpeaker(null);
      // Something may have queued while we were idle/blocked: run it now.
      if (audioQueue.length > 0) pumpQueue();
    }
  }

  async function playItem(item) {
    if (!item.text) return;
    try {
      const resp = await fetch("/api/tts/speak", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: item.text, voice: item.voice, role: item.role }),
      });
      if (!resp.ok) throw new Error("TTS " + resp.status);
      const blob = await resp.blob();
      unlockAudio();
      // Resolves when the clip has actually FINISHED — this is what keeps two
      // normal Kokoro clips from ever playing at the same time.
      const played = await playBlob(blob);
      if (!played) showEnableSound();
    } catch (err) {
      els.ttsStatus.textContent = "TTS failed: " + err;
    }
  }

  // The only exception to non-overlapping playback: an interrupting judge
  // argument starts a second clip on top of the one already on air.
  async function playInterrupt(item) {
    if (!item.text) return;
    try {
      const resp = await fetch("/api/tts/speak", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: item.text, voice: item.voice, role: item.role }),
      });
      if (!resp.ok) throw new Error("TTS " + resp.status);
      const blob = await resp.blob();
      unlockAudio();
      const audio = new Audio(URL.createObjectURL(blob));
      interruptClip = { audio, done: false };
      activeAudios.push(audio);
      audio.onended = () => {
        activeAudios = activeAudios.filter((a) => a !== audio);
        if (interruptClip && interruptClip.audio === audio) interruptClip.done = true;
        URL.revokeObjectURL(audio.src);
      };
      audio.onerror = () => {
        activeAudios = activeAudios.filter((a) => a !== audio);
        if (interruptClip && interruptClip.audio === audio) interruptClip.done = true;
      };
      await audio.play();
    } catch (err) {
      // Interrupts must never stall the main queue.
      if (interruptClip) interruptClip.done = true;
      console.warn("interrupt clip failed:", err);
    }
  }

  // Skip the clip currently on air (normal or interrupting) and move on.
  function skipCurrentAudio() {
    if (interruptClip && !interruptClip.done) {
      interruptClip.audio.pause();
      interruptClip.done = true;
      activeAudios = activeAudios.filter((a) => a !== interruptClip.audio);
      interruptClip = null;
    }
    if (currentResolve) {
      const resolve = currentResolve;
      currentResolve = null;
      if (currentAudio) {
        currentAudio.pause();
        currentAudio = null;
      }
      resolve(false);
    }
    if (!isPlayingAudio && audioQueue.length > 0) pumpQueue();
  }

  // Drop every queued line and stop whatever is on air (used on reset).
  function clearAudioQueue() {
    audioQueue.length = 0;
    if (interruptClip) {
      interruptClip.audio.pause();
      activeAudios = activeAudios.filter((a) => a !== interruptClip.audio);
      interruptClip = null;
    }
    if (currentResolve) {
      const resolve = currentResolve;
      currentResolve = null;
      if (currentAudio) {
        currentAudio.pause();
        currentAudio = null;
      }
      resolve(false);
    }
  }

  function showEnableSound() {
    if (!els.ttsEnable.classList.contains("hidden")) return;
    els.ttsEnable.classList.remove("hidden");
    els.ttsStatus.textContent = "Click 🔊 Enable Sound to hear the announcer";
  }

  els.ttsEnable.addEventListener("click", () => {
    unlockAudio();
    els.ttsEnable.classList.add("hidden");
    els.ttsStatus.textContent = "Sound enabled — speaking next line";
    if (currentAudio) currentAudio.play().catch(() => {});
  });

  // playBlob resolves true when the clip finishes playing, false if it was
  // skipped or never started. Resolving on 'ended' (not on play()) is what
  // guarantees the next queued line only starts after this one is silent.
  function playBlob(blob) {
    return new Promise((resolve) => {
      const audio = new Audio(URL.createObjectURL(blob));
      let settled = false;
      const settle = (ok) => {
        if (settled) return;
        settled = true;
        if (currentAudio === audio) currentAudio = null;
        if (currentResolve === resolve) currentResolve = null;
        activeAudios = activeAudios.filter((a) => a !== audio);
        URL.revokeObjectURL(audio.src);
        resolve(ok);
      };
      currentAudio = audio;
      currentResolve = resolve;
      activeAudios.push(audio);
      audio.onended = () => settle(true);
      audio.onerror = () => settle(false);
      audio.play()
        .catch((err) => {
          if (err && err.name === "NotAllowedError") settle(false);
        });
    });
  }

  // ---------- Buttons ----------
  els.startBtn.addEventListener("click", () => {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "start_game" }));
    }
  });

  els.resetLobbyBtn.addEventListener("click", () => {
    if (!confirm("Reset the lobby? All players and game state will be cleared.")) return;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "reset" }));
    }
  });

  // ---------- Config (cast names) ----------
  async function loadConfig() {
    try {
      const resp = await fetch("/api/config");
      config = await resp.json();
      if (config.cast_cards) renderCast(config.cast_cards);
    } catch (e) {
      // Not fatal; defaults stay.
    }
  }

  loadConfig();
  connect();
})();