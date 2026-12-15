(function () {
  "use strict";

  const CAST_FACES = {
    narrator: "🎙️",
    judge_1: "😒",
    judge_2: "🧐",
    judge_3: "🃏",
  };

  const els = {
    roomCode: document.getElementById("room-code"),
    nickname: document.getElementById("nickname"),
    avatarSelect: document.getElementById("avatar-select"),
    joinBtn: document.getElementById("join-btn"),
    playerList: document.getElementById("player-list"),
    playerCount: document.getElementById("player-count"),
    castRow: document.getElementById("cast-avatars"),
    startBtn: document.getElementById("start-game-btn"),
    startHint: document.getElementById("start-hint"),
    ttsSpeaker: document.getElementById("tts-speaker"),
    ttsStatus: document.getElementById("tts-status"),
    skipBtn: document.getElementById("skip-audio-btn"),
  };

  let ws = null;
  let joined = false;
  let config = null;

  const audioQueue = [];
  let playing = false;
  let currentAudio = null;

  // ---------- Room code ----------
  function getRoomCodeFromUrl() {
    const params = new URLSearchParams(window.location.search);
    // Server generates 4-char codes from letters AND digits; strip only invalid chars.
    let code = (params.get("room") || "").trim().toUpperCase().replace(/[^A-Z0-9]/g, "");
    return code;
  }

  function generateRoomCode() {
    const letters = "ABCDEFGHJKLMNPQRSTUVWXYZ";
    let code = "";
    for (let i = 0; i < 4; i++) {
      code += letters[Math.floor(Math.random() * letters.length)];
    }
    return code;
  }

  const roomCode = getRoomCodeFromUrl() || generateRoomCode();
  els.roomCode.textContent = roomCode;

  // ---------- WebSocket ----------
  function connect() {
    const wsProtocol = window.location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${wsProtocol}//${window.location.host}/ws/lobby/${roomCode}`);

    ws.onopen = () => {
      els.ttsStatus.textContent = "Connected ✓";
      if (joined) sendJoin();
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

  function sendJoin() {
    const nick = els.nickname.value.trim() || "Player";
    ws.send(JSON.stringify({ type: "join", nickname: nick, avatar: els.avatarSelect.value }));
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
      els.startHint.textContent = "Game started! Open /play on your phone to join in.";
    } else if (msg.type === "error") {
      els.ttsStatus.textContent = "Server: " + msg.detail;
    }
  }

  // ---------- Rendering ----------
  function renderPlayers(players) {
    els.playerCount.textContent = players.length;
    els.playerList.innerHTML = "";
    if (players.length === 0) {
      els.playerList.innerHTML = '<li class="empty-hint">No one here yet…</li>';
      return;
    }
    players.forEach((p) => {
      const li = document.createElement("li");
      li.textContent = `${p.avatar || "🙂"} ${p.nickname}`;
      els.playerList.appendChild(li);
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
    els.skipBtn.disabled = false;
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
    els.skipBtn.disabled = true;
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
      await playBlob(blob);
    } catch (err) {
      els.ttsStatus.textContent = "TTS failed: " + err;
      // Still advance the queue so one failure doesn't stall the show.
    }
  }

  function playBlob(blob) {
    return new Promise((resolve) => {
      currentAudio = new Audio(URL.createObjectURL(blob));
      const done = () => {
        currentAudio = null;
        resolve();
      };
      currentAudio.onended = done;
      currentAudio.onerror = done;
      currentAudio.play().catch(done);
    });
  }

  els.skipBtn.addEventListener("click", () => {
    audioQueue.length = 0;
    if (currentAudio) {
      currentAudio.onended = null;
      currentAudio.pause();
      currentAudio.currentTime = 0;
    }
  });

  // ---------- Buttons ----------
  els.joinBtn.addEventListener("click", () => {
    joined = true;
    if (ws && ws.readyState === WebSocket.OPEN) {
      sendJoin();
    }
    els.joinBtn.textContent = "Joined ✓";
  });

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
      // Cast names stay at defaults; not fatal.
    }
  }

  loadConfig();
  connect();
})();