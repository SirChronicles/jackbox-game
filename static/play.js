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
    roundPanel: document.getElementById("round-panel"),
    roundPhaseBadge: document.getElementById("round-phase-badge"),
    roundTitle: document.getElementById("round-title"),
    roundPrompt: document.getElementById("round-prompt"),
    roundTimer: document.getElementById("round-timer"),
    timerFill: document.getElementById("timer-fill"),
    timerSeconds: document.getElementById("timer-seconds"),
    roundAnswer: document.getElementById("round-answer"),
    roundSubmitBtn: document.getElementById("round-submit-btn"),
    roundSubmittedNote: document.getElementById("round-submitted-note"),
    roundJudgingNote: document.getElementById("round-judging-note"),
    roundLeaderboard: document.getElementById("round-leaderboard"),
    leaderboardList: document.getElementById("leaderboard-list"),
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
      } else if (msg.type === "game_state") {
        applyGameState(msg);
      } else if (msg.type === "submission_received") {
        markSubmitted();
      } else if (msg.type === "kicked") {
        // The host removed us from the lobby: wipe our identity and start fresh.
        stopPings();
        manualClose = true;
        if (ws) ws.close();
        localStorage.removeItem(LS_PLAYER_ID);
        localStorage.removeItem(LS_NICKNAME);
        localStorage.removeItem(LS_PORTRAIT);
        location.reload();
      } else if (msg.type === "play_again") {
        els.startedBanner.classList.add("hidden");
        els.roundAnswer.value = "";
        els.roundPrompt.textContent = "";
        clearDrawing();
        applyGameState({ phase: "idle" });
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

  // ---------- Text Rounds (1, 3, 5) ----------
  let roundTimerInterval = null;
  let roundTotalSeconds = 0;

  function stopRoundTimer() {
    if (roundTimerInterval) {
      clearInterval(roundTimerInterval);
      roundTimerInterval = null;
    }
  }

  function startRoundTimer(deadline, totalSeconds) {
    stopRoundTimer();
    roundTotalSeconds = totalSeconds || 60;
    els.roundTimer.classList.remove("hidden");
    const tick = () => {
      const remaining = Math.max(0, Math.ceil((deadline - Date.now()) / 1000));
      els.timerSeconds.textContent = remaining + "s";
      const pct = roundTotalSeconds > 0 ? (remaining / roundTotalSeconds) * 100 : 0;
      els.timerFill.style.width = pct + "%";
      els.timerFill.classList.toggle("timer-low", remaining <= 10);
      if (remaining <= 0) stopRoundTimer();
    };
    tick();
    roundTimerInterval = setInterval(tick, 250);
  }

  function renderLeaderboard(board) {
    if (!board || !board.rows) return;
    els.leaderboardList.innerHTML = "";
    board.rows.forEach((row) => {
      const li = document.createElement("li");
      li.className = "lb-row";
      if (row.player_id === playerId) li.classList.add("me");
      const img = document.createElement("img");
      img.className = "lb-avatar";
      img.src = row.avatar || "";
      img.alt = "";
      const name = document.createElement("span");
      name.className = "lb-name";
      name.textContent = row.nickname || "Player";
      const pts = document.createElement("span");
      pts.className = "lb-points";
      const gained = board.round_points && board.round_points[row.player_id];
      pts.textContent = row.score + (gained ? " (+" + gained + ")" : "");
      if (board.censored && board.censored[row.player_id]) {
        const buzz = document.createElement("span");
        buzz.className = "lb-buzz";
        buzz.textContent = "🔇";
        li.appendChild(buzz);
      }
      li.appendChild(img);
      li.appendChild(name);
      li.appendChild(pts);
      els.leaderboardList.appendChild(li);
    });
  }

  const pad = document.getElementById("drawing-pad");
  const canvas = document.getElementById("fighter-canvas");
  const ink = canvas.getContext("2d");
  ink.lineCap = ink.lineJoin = "round";
  const strokes = [];
  let pointer = null;
  let drawingRound = null;

  function redraw() {
    pointer = null;
    ink.fillStyle = "#ffffff";
    ink.fillRect(0, 0, 512, 512);
    for (const stroke of strokes) {
      ink.strokeStyle = stroke.color;
      ink.lineWidth = stroke.width;
      ink.stroke(stroke.path);
    }
    document.getElementById("undo-stroke").disabled = !strokes.length;
  }

  function clearDrawing() {
    strokes.length = 0;
    redraw();
  }

  function point(e) {
    const r = canvas.getBoundingClientRect();
    return [(e.clientX - r.left) * 512 / r.width, (e.clientY - r.top) * 512 / r.height];
  }

  canvas.onpointerdown = e => {
    if (pointer !== null || e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);
    pointer = e.pointerId;
    const [x, y] = point(e);
    ink.strokeStyle = pad.querySelector("input[name=paint]:checked").value;
    ink.lineWidth = Number(pad.querySelector("input[name=brush]:checked").value);
    const path = new Path2D();
    path.moveTo(x, y);
    path.lineTo(x + 0.01, y);
    ink.stroke(path);
    strokes.push({path, color: ink.strokeStyle, width: ink.lineWidth, last: [x, y]});
    document.getElementById("undo-stroke").disabled = false;
  };
  canvas.onpointermove = e => {
    if (pointer !== e.pointerId) return;
    const stroke = strokes[strokes.length - 1];
    const next = point(e);
    ink.beginPath();
    ink.moveTo(...stroke.last);
    ink.lineTo(...next);
    ink.stroke();
    stroke.path.lineTo(...next);
    stroke.last = next;
  };
  canvas.onlostpointercapture = e => {
    if (pointer === e.pointerId) pointer = null;
  };
  document.getElementById("undo-stroke").onclick = () => {
    strokes.pop();
    redraw();
  };
  document.getElementById("clear-drawing").onclick = clearDrawing;
  clearDrawing();

  function applyGameState(msg) {
    if (!joined) return;
    const phase = msg.phase || "idle";
    const active = phase === "prompt" && msg.round_mode === "drawing" && !!msg.scenario;
    if (active && drawingRound !== msg.current_round) clearDrawing();
    drawingRound = active ? msg.current_round : null;
    els.roundPanel.parentElement.classList.toggle("drawing-active", active);
    pad.classList.toggle("hidden", !active);
    els.roundAnswer.classList.toggle("hidden", active);
    els.roundPanel.classList.remove("hidden");
    els.waitingPlayers.classList.add("hidden");
    els.waitingCount.parentElement.classList.add("hidden");
    els.roundSubmittedNote.classList.add("hidden");
    els.roundJudgingNote.classList.add("hidden");
    els.roundLeaderboard.classList.add("hidden");

    if (phase === "prompt" && msg.scenario) {
      const hint = msg.current_round === 4 ? " · Secret · No words" : msg.current_round === 6 ? " · 2× points" : "";
      els.roundPhaseBadge.textContent = "Round " + msg.current_round + hint;
      els.roundTitle.textContent = msg.scenario.round_title || "";
      els.roundPrompt.textContent = msg.secret_concept || msg.scenario.phone_prompt || msg.scenario.narrator_setup || "";
      if (msg.my_submission || msg.submitted_ids?.includes(playerId)) {
        markSubmitted();
      } else {
        els.roundAnswer.value = "";
        els.roundAnswer.disabled = false;
        els.roundSubmitBtn.classList.remove("hidden");
        if (!drawingRound) els.roundAnswer.focus();
      }
      if (msg.timer_deadline) {
        startRoundTimer(msg.timer_deadline, msg.round_timer_seconds);
      } else {
        stopRoundTimer();
        els.roundTimer.classList.add("hidden");
      }
    } else if (phase === "judging") {
      stopRoundTimer();
      els.roundTimer.classList.add("hidden");
      els.roundPhaseBadge.textContent = "Judging…";
      els.roundTitle.textContent = "The Judges Are Deliberating";
      els.roundPrompt.textContent = "Watch the TV — the panel is about to tear this round apart.";
      els.roundAnswer.disabled = true;
      els.roundSubmitBtn.classList.add("hidden");
      els.roundJudgingNote.classList.remove("hidden");
    } else if (phase === "leaderboard") {
      stopRoundTimer();
      els.roundTimer.classList.add("hidden");
      els.roundPhaseBadge.textContent = msg.leaderboard && msg.leaderboard.round ? "Round " + msg.leaderboard.round + " results" : "Results";
      els.roundTitle.textContent = "Scoreboard";
      els.roundPrompt.textContent = "";
      els.roundAnswer.disabled = true;
      els.roundSubmitBtn.classList.add("hidden");
      els.roundLeaderboard.classList.remove("hidden");
      renderLeaderboard(msg.leaderboard);
    } else if (phase === "finished") {
      stopRoundTimer();
      els.roundTimer.classList.add("hidden");
      els.roundPhaseBadge.textContent = "Final";
      els.roundTitle.textContent = "🏆 Grand Finale";
      els.roundPrompt.textContent = "That's a wrap! The host can start a new game from the TV.";
      els.roundAnswer.disabled = true;
      els.roundSubmitBtn.classList.add("hidden");
      els.roundLeaderboard.classList.remove("hidden");
      renderLeaderboard(msg.leaderboard);
    } else {
      // idle: back to the waiting room.
      stopRoundTimer();
      els.roundPanel.classList.add("hidden");
      els.waitingPlayers.classList.remove("hidden");
      els.waitingCount.parentElement.classList.remove("hidden");
    }
  }

  function markSubmitted() {
    pad.classList.add("hidden");
    els.roundAnswer.disabled = true;
    els.roundSubmitBtn.classList.add("hidden");
    els.roundSubmittedNote.classList.remove("hidden");
  }

  els.roundSubmitBtn.addEventListener("click", () => {
    if (drawingRound) {
      if (ws?.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({type: "submit_drawing", data: {image: canvas.toDataURL("image/png")}}));
      }
      return;
    }
    const text = els.roundAnswer.value.trim();
    if (!text || !ws || ws.readyState !== WebSocket.OPEN) return;
    ws.send(JSON.stringify({ type: "submit", data: { text } }));
    // Optimistic lock-in; the server confirms with submission_received.
    markSubmitted();
  });
})();