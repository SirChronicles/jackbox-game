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

  const audioQueue = [];
  let playing = false;
  let currentAudio = null;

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
      els.startBtn.disabled = !(msg.players && msg.players.length >= 2) || msg.game_started;
      els.startHint.textContent = msg.game_started
        ? "Game already in progress!"
        : (msg.players && msg.players.length >= 2 ? "All systems go — hit start!" : "Need at least 2 players to start.");
    } else if (msg.type === "speak" || msg.type === "speak_batch") {
      handleSpeak(msg);
    } else if (msg.type === "game_started") {
      els.startBtn.disabled = true;
      els.startHint.textContent = "Game started! 🚀";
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
      card.className = "portrait-card";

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
  function handleSpeak(msg) {
    const items = msg.type === "speak_batch" ? (msg.items || []) : [msg];
    items.forEach((item) => {
      audioQueue.push({
        role: item.role || item.speaker || null,
        speaker: item.speaker_name || item.speaker || "Announcer",
        text: item.text || "",
        voice: item.voice || null,
      });
    });
    if (!playing) drainQueue();
  }

  async function drainQueue() {
    playing = true;
    while (audioQueue.length > 0) {
      const item = audioQueue.shift();
      els.ttsSpeaker.textContent = item.speaker;
      els.ttsStatus.textContent = "Speaking…";
      highlightSpeaker(item.role);
      await playItem(item);
    }
    playing = false;
    currentAudio = null;
    els.ttsSpeaker.textContent = "—";
    els.ttsStatus.textContent = "Idle";
    highlightSpeaker(null);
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
      const played = await playBlob(blob);
      if (!played) showEnableSound();
    } catch (err) {
      els.ttsStatus.textContent = "TTS failed: " + err;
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

  // playBlob resolves true if audio actually started playing.
  function playBlob(blob) {
    return new Promise((resolve) => {
      const audio = new Audio(URL.createObjectURL(blob));
      const done = (ok) => {
        currentAudio = null;
        URL.revokeObjectURL(audio.src);
        resolve(ok);
      };
      currentAudio = audio;
      audio.onended = () => done(true);
      audio.onerror = () => done(false);
      audio.play()
        .then(() => done(true))
        .catch((err) => {
          if (err && err.name === "NotAllowedError") done(false);
          else done(true);
        });
    });
  }

  // ---------- Buttons ----------
  els.startBtn.addEventListener("click", () => {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "start_game" }));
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