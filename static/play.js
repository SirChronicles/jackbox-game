(function () {
  "use strict";

  const ROOM = "MAIN";

  const els = {
    joinPanel: document.getElementById("join-panel"),
    nickInput: document.getElementById("nick-input"),
    joinBtn: document.getElementById("join-btn"),
    joinError: document.getElementById("join-error"),
    canvas: document.getElementById("portrait-canvas"),
    swatches: document.getElementById("swatches"),
    brushRow: document.getElementById("brush-row"),
    clearBtn: document.getElementById("clear-canvas-btn"),
    waitingPanel: document.getElementById("waiting-panel"),
    waitingPortrait: document.getElementById("waiting-portrait"),
    waitingNick: document.getElementById("waiting-nick"),
    waitingPlayers: document.getElementById("waiting-players"),
    waitingCount: document.getElementById("waiting-count"),
    startedBanner: document.getElementById("game-started-banner"),
    reconnectBanner: document.getElementById("reconnect-banner"),
    resetLink: document.getElementById("reset-player-btn"),
  };

  // ---------- Portrait drawing pad ----------
  const ctx = els.canvas.getContext("2d");
  let color = "#000000";
  let brushSize = 4;
  let drawing = false;
  let last = null;

  function clearCanvas() {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, els.canvas.width, els.canvas.height);
  }

  function canvasPoint(evt) {
    const rect = els.canvas.getBoundingClientRect();
    return {
      x: ((evt.clientX - rect.left) / rect.width) * els.canvas.width,
      y: ((evt.clientY - rect.top) / rect.height) * els.canvas.height,
    };
  }

  function strokeTo(p) {
    ctx.strokeStyle = color;
    ctx.lineWidth = brushSize;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(last.x, last.y);
    ctx.lineTo(p.x, p.y);
    ctx.stroke();
    last = p;
  }

  function onDown(evt) {
    evt.preventDefault();
    drawing = true;
    els.canvas.setPointerCapture(evt.pointerId);
    last = canvasPoint(evt);
    // Dot for a tap without a drag.
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(last.x, last.y, brushSize / 2, 0, Math.PI * 2);
    ctx.fill();
  }

  function onMove(evt) {
    if (!drawing) return;
    evt.preventDefault();
    strokeTo(canvasPoint(evt));
  }

  function onUp(evt) {
    drawing = false;
    last = null;
  }

  els.canvas.addEventListener("pointerdown", onDown);
  els.canvas.addEventListener("pointermove", onMove);
  els.canvas.addEventListener("pointerup", onUp);
  els.canvas.addEventListener("pointercancel", onUp);

  els.swatches.addEventListener("click", (e) => {
    const btn = e.target.closest(".swatch");
    if (!btn) return;
    color = btn.dataset.color;
    els.swatches.querySelectorAll(".swatch").forEach((s) => s.classList.toggle("selected", s === btn));
  });

  els.brushRow.addEventListener("click", (e) => {
    const btn = e.target.closest(".brush");
    if (!btn) return;
    brushSize = parseInt(btn.dataset.size, 10);
    els.brushRow.querySelectorAll(".brush").forEach((b) => b.classList.toggle("selected", b === btn));
  });

  els.clearBtn.addEventListener("click", clearCanvas);

  clearCanvas();

  // ---------- Persistent player identity ----------
  // A UUID that survives refreshes, sleep, and network drops. The server keeps
  // the seat (name, portrait, score) after a drop and hands it back on rejoin.
  const LS_PLAYER_ID = "party_player_id";
  const LS_NICKNAME = "party_nickname";
  const LS_PORTRAIT = "party_portrait";

  function uuid() {
    if (window.crypto && crypto.randomUUID) return crypto.randomUUID();
    return "10000000-1000-4000-8000-" + Array.from(crypto.getRandomValues(new Uint8Array(11)))
      .map((b) => b.toString(16).padStart(2, "0")).join("");
  }

  function getOrCreatePlayerId() {
    let pid = localStorage.getItem(LS_PLAYER_ID);
    if (!pid) {
      pid = uuid();
      localStorage.setItem(LS_PLAYER_ID, pid);
    }
    return pid;
  }

  const playerId = getOrCreatePlayerId();
  const savedNickname = localStorage.getItem(LS_NICKNAME) || "";
  const savedPortrait = localStorage.getItem(LS_PORTRAIT) || "";

  // ---------- Join & WebSocket ----------
  let ws = null;
  let nickname = savedNickname;
  let portraitData = savedPortrait;
  let joined = false;
  let manualClose = false;
  let reconnectTimer = null;
  let pingTimer = null;

  function setJoinBtn(connecting) {
    els.joinBtn.disabled = connecting;
    els.joinBtn.textContent = connecting ? "Connecting…" : "Join Game 🎮";
  }

  function enterWaitingRoom() {
    joined = true;
    els.waitingPortrait.src = portraitData;
    els.waitingNick.textContent = nickname;
    els.joinPanel.classList.add("hidden");
    els.waitingPanel.classList.remove("hidden");
    els.reconnectBanner.classList.add("hidden");
    // Keep the Party Panic header but hide the Lobby/Join/Settings links for players.
    document.body.classList.add("player-view");
  }

  function leaveWaitingRoom(message) {
    joined = false;
    ws = null;
    stopPings();
    els.waitingPanel.classList.add("hidden");
    els.joinPanel.classList.remove("hidden");
    document.body.classList.remove("player-view");
    setJoinBtn(false);
    if (message) els.joinError.textContent = message;
  }

  // ---------- WebSocket with auto-reconnect ----------
  function wsUrl() {
    const wsProtocol = window.location.protocol === "https:" ? "wss" : "ws";
    return `${wsProtocol}://${window.location.host}/ws/lobby/${ROOM}`;
  }

  // Pre-fill the join form for returning players.
  if (savedNickname) els.nickInput.value = savedNickname;

  function openSocket() {
    manualClose = false;
    ws = new WebSocket(wsUrl());

    ws.onopen = () => {
      setJoinBtn(false);
      els.joinError.textContent = "";
      els.reconnectBanner.classList.add("hidden");
      // Join (or re-claim the seat) with the persisted identity + portrait.
      ws.send(JSON.stringify({ type: "join", data: { player_id: playerId, nickname: nickname, avatar: portraitData } }));
      startPings();
    };

    ws.onmessage = (evt) => {
      let msg;
      try { msg = JSON.parse(evt.data); } catch (err) { return; }
      if (msg.type === "room_update") {
        renderPlayers(msg.players || []);
        if (msg.game_started) els.startedBanner.classList.remove("hidden");
        // The server pushes a room_update the moment we connect; once it arrives
        // the connection is confirmed, so move the player into the waiting room.
        if (!joined) enterWaitingRoom();
      } else if (msg.type === "game_started") {
        els.startedBanner.classList.remove("hidden");
      } else if (msg.type === "kicked") {
        // The host removed us from the lobby: wipe our identity and start fresh.
        stopPings();
        manualClose = true;
        if (ws) ws.close();
        localStorage.removeItem(LS_PLAYER_ID);
        localStorage.removeItem(LS_NICKNAME);
        localStorage.removeItem(LS_PORTRAIT);
        location.reload();
      } else if (msg.type === "lobby_reset") {
        // Host reset the lobby: drop our identity and return to the join form.
        manualClose = true;
        stopPings();
        if (ws) ws.close();
        localStorage.removeItem(LS_PLAYER_ID);
        localStorage.removeItem(LS_NICKNAME);
        localStorage.removeItem(LS_PORTRAIT);
        location.reload();
      } else if (msg.type === "error") {
        els.joinError.textContent = msg.detail || "Server rejected the connection.";
      }
    };

    ws.onclose = () => {
      stopPings();
      if (manualClose) return;
      if (joined) {
        // Seat is kept server-side; just show the badge and retry the socket.
        els.reconnectBanner.classList.remove("hidden");
        scheduleReconnect();
      } else if (nickname) {
        // We had joined before (e.g. after a refresh) — retry quietly.
        els.joinError.textContent = "Connection lost — reconnecting…";
        scheduleReconnect();
      } else {
        setJoinBtn(false);
        els.joinError.textContent = "Couldn't reach the lobby. Check your connection and try again.";
      }
    };

    ws.onerror = () => {
      // The browser fires onclose right after onerror; that handler does the rest.
      try { ws.close(); } catch (e) {}
    };
  }

  function scheduleReconnect() {
    if (reconnectTimer) return;
    els.joinError.textContent = "Connection lost — reconnecting…";
    reconnectTimer = setTimeout(() => {
      reconnectTimer = null;
      openSocket();
    }, 2500);
  }

  // Keep the socket alive across phone sleep and NAT timeouts.
  function startPings() {
    stopPings();
    pingTimer = setInterval(() => {
      if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "ping" }));
    }, 20000);
  }

  function stopPings() {
    if (pingTimer) {
      clearInterval(pingTimer);
      pingTimer = null;
    }
  }

  els.joinBtn.addEventListener("click", () => {
    if (joined) return;
    els.joinError.textContent = "";
    nickname = els.nickInput.value.trim();
    if (!nickname) {
      els.joinError.textContent = "Please enter a nickname.";
      return;
    }
    portraitData = els.canvas.toDataURL("image/png");
    // Persist identity so a refresh / phone sleep keeps the same seat.
    localStorage.setItem(LS_NICKNAME, nickname);
    localStorage.setItem(LS_PORTRAIT, portraitData);
    setJoinBtn(true);
    openSocket();
  });

  // Returning player: nickname + portrait were saved from a previous join,
  // so skip the form and re-claim the seat directly.
  if (savedNickname) {
    els.joinError.textContent = "Reconnecting as " + savedNickname + "…";
    openSocket();
  }

  // "Start fresh" wipes the saved identity and returns to a blank join form.
  els.resetLink.addEventListener("click", () => {
    if (reconnectTimer) {
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
    manualClose = true;
    stopPings();
    if (ws) ws.close();
    ws = null;
    joined = false;
    localStorage.removeItem(LS_PLAYER_ID);
    localStorage.removeItem(LS_NICKNAME);
    localStorage.removeItem(LS_PORTRAIT);
    location.reload();
  });

  function renderPlayers(players) {
    els.waitingCount.textContent = players.length;
    els.waitingPlayers.innerHTML = "";
    if (players.length === 0) {
      els.waitingPlayers.innerHTML = '<li class="empty-hint">Waiting for players…</li>';
      return;
    }
    players.forEach((p) => {
      const li = document.createElement("li");
      const isMe = p.player_id === playerId;
      li.textContent = p.nickname || "Player";
      if (!p.connected) li.classList.add("away");
      if (isMe) li.classList.add("me");
      els.waitingPlayers.appendChild(li);
    });
  }
})();