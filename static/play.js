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

  // ---------- Join & WebSocket ----------
  let ws = null;
  let nickname = "";
  let portraitData = "";
  let joined = false;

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
    // Keep the Party Panic header but hide the Lobby/Join/Settings links for players.
    document.body.classList.add("player-view");
  }

  function leaveWaitingRoom(message) {
    joined = false;
    els.waitingPanel.classList.add("hidden");
    els.joinPanel.classList.remove("hidden");
    document.body.classList.remove("player-view");
    setJoinBtn(false);
    if (message) els.joinError.textContent = message;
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

    const wsProtocol = window.location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${wsProtocol}://${window.location.host}/ws/lobby/${ROOM}`);
    setJoinBtn(true);

    ws.onopen = () => {
      ws.send(JSON.stringify({ type: "join", data: { nickname: nickname, avatar: portraitData } }));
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
      } else if (msg.type === "error") {
        els.joinError.textContent = msg.detail || "Server rejected the connection.";
      }
    };

    ws.onclose = () => {
      if (joined) {
        leaveWaitingRoom("Lost connection to the lobby. Try again.");
      } else {
        setJoinBtn(false);
        els.joinError.textContent = "Couldn't reach the lobby. Check your connection and try again.";
      }
    };

    ws.onerror = () => {
      // The browser fires onclose right after onerror; that handler restores the UI.
      ws.close();
    };
  });

  function renderPlayers(players) {
    els.waitingCount.textContent = players.length;
    els.waitingPlayers.innerHTML = "";
    if (players.length === 0) {
      els.waitingPlayers.innerHTML = '<li class="empty-hint">Connecting…</li>';
      return;
    }
    players.forEach((p) => {
      const li = document.createElement("li");
      li.textContent = p.nickname || "Player";
      els.waitingPlayers.appendChild(li);
    });
  }
})();