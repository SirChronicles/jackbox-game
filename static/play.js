(function () {
  "use strict";

  const els = {
    joinPanel: document.getElementById("join-panel"),
    joinForm: document.getElementById("join-form"),
    roomInput: document.getElementById("room-input"),
    nickInput: document.getElementById("nick-input"),
    avatarInput: document.getElementById("avatar-input"),
    joinError: document.getElementById("join-error"),
    waitingPanel: document.getElementById("waiting-panel"),
    waitingAvatar: document.getElementById("waiting-avatar"),
    waitingRoom: document.getElementById("waiting-room"),
    waitingPlayers: document.getElementById("waiting-players"),
    waitingCount: document.getElementById("waiting-count"),
    startedBanner: document.getElementById("game-started-banner"),
  };

  // Pre-fill room code from ?room= query param.
  const params = new URLSearchParams(window.location.search);
  // Keep digits too: server codes may contain them, and the server only accepts alnum codes.
  const presetRoom = (params.get("room") || "").trim().toUpperCase().replace(/[^A-Z0-9]/g, "");
  if (presetRoom) els.roomInput.value = presetRoom.slice(0, 4);

  let ws = null;

  els.joinForm.addEventListener("submit", (e) => {
    e.preventDefault();
    els.joinError.textContent = "";

    const room = els.roomInput.value.trim().toUpperCase();
    const nick = els.nickInput.value.trim();
    if (room.length !== 4 || !/^[A-Z0-9]{4}$/.test(room)) {
      els.joinError.textContent = "Room code must be exactly 4 letters/digits.";
      return;
    }
    if (!nick) {
      els.joinError.textContent = "Please enter a nickname.";
      return;
    }

    const wsProtocol = window.location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${wsProtocol}//${window.location.host}/ws/lobby/${room}`);

    ws.onopen = () => {
      ws.send(JSON.stringify({
        type: "join",
        nickname: nick,
        avatar: els.avatarInput.value,
      }));
      els.waitingAvatar.textContent = els.avatarInput.value;
      els.waitingRoom.textContent = room;
      els.joinPanel.classList.add("hidden");
      els.waitingPanel.classList.remove("hidden");
    };

    ws.onmessage = (evt) => {
      let msg;
      try { msg = JSON.parse(evt.data); } catch (err) { return; }
      if (msg.type === "room_update") {
        renderPlayers(msg.players || []);
      } else if (msg.type === "game_started") {
        els.startedBanner.classList.remove("hidden");
      } else if (msg.type === "error") {
        els.joinError.textContent = msg.detail || "Server rejected the connection.";
      }
    };

    ws.onclose = () => {
      if (!els.waitingPanel.classList.contains("hidden")) {
        els.waitingPanel.classList.add("hidden");
        els.joinPanel.classList.remove("hidden");
        els.joinError.textContent = "Lost connection to the lobby. Try again.";
      }
    };

    ws.onerror = () => ws.close();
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
      li.textContent = `${p.avatar || "🙂"} ${p.nickname}`;
      els.waitingPlayers.appendChild(li);
    });
  }
})();