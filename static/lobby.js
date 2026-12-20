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
    // Game screen (host view during a game)
    lobbyScreen: document.getElementById("lobby-screen"),
    gameScreen: document.getElementById("game-screen"),
    gameCastRow: document.getElementById("game-cast-row"),
    gameTtsSpeaker: document.getElementById("game-tts-speaker"),
    gameTtsStatus: document.getElementById("game-tts-status"),
    gameTtsEnable: document.getElementById("game-tts-enable"),
    gameTtsSkip: document.getElementById("game-tts-skip"),
    gameResetBtn: document.getElementById("game-reset-btn"),
    gameHint: document.getElementById("game-hint"),
    roundPanel: document.getElementById("round-panel"),
    roundBadge: document.getElementById("round-badge"),
    roundTitle: document.getElementById("round-title"),
    roundQuestion: document.getElementById("round-question"),
    roundPrompt: document.getElementById("round-prompt"),
    responsePanel: document.getElementById("response-panel"),
    responseAvatar: document.getElementById("response-avatar"),
    responseName: document.getElementById("response-name"),
    responseText: document.getElementById("response-text"),
    timerFill: document.getElementById("timer-fill"),
    timerSeconds: document.getElementById("timer-seconds"),
    leaderboardPanel: document.getElementById("leaderboard-panel"),
    leaderboardList: document.getElementById("leaderboard-list"),
    gallery: document.getElementById("gallery"),
    drawing: document.getElementById("gallery-drawing"),
    portrait: document.getElementById("gallery-portrait"),
    artist: document.getElementById("gallery-name"),
    label: document.getElementById("gallery-label"),
    line: document.getElementById("gallery-line"),
    result: document.getElementById("gallery-result"),
    ceremony: document.getElementById("ceremony-line"),
    playAgain: document.getElementById("play-again-btn"),
    finalPanel: document.getElementById("final-panel"),
    finalList: document.getElementById("final-list"),
  };

  let ws = null;
  let config = null;
  let gameActive = false;
  let roundTimerTotal = 0;
  let roundTimerDeadline = 0;
  let roundTimerInterval = null;
  // player_id -> { nickname, avatar } so the judging show can show a player's
  // portrait card while the narrator reads their submission.
  const playerInfo = {};

  // ---------- Screen switching (lobby vs. game) ----------
  // The host TV shows the lobby before a game and a dedicated game screen
  // (announcer + judges, round panel, scoreboard) while one is running.
  function setGameScreen(active) {
    gameActive = active;
    document.body.classList.toggle("in-game", active);
    els.lobbyScreen.classList.toggle("hidden", active);
    els.gameScreen.classList.toggle("hidden", !active);
    if (active) {
      els.gameHint.textContent = "Game in progress — watch the phones!";
    } else {
      hideRoundPanel();
      hideResponse();
      els.leaderboardPanel.classList.add("hidden");
      els.finalPanel.classList.add("hidden");
    }
  }

  // The announcer status line lives on whichever screen is showing.
  function ttsEls() {
    return gameActive
      ? { speaker: els.gameTtsSpeaker, status: els.gameTtsStatus, enable: els.gameTtsEnable }
      : { speaker: els.ttsSpeaker, status: els.ttsStatus, enable: els.ttsEnable };
  }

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
  // show_id of the judging show currently on air (set when a speak_batch with
  // a show_id arrives). When the queue fully drains we echo it back to the
  // server as tts_done so it knows the announcer is silent and can reveal the
  // scoreboard / start the next round.
  let activeShowId = null;
  // Last game phase the server told us (from game_state). Gates the
  // tts_queue_empty signal: the server only treats a queue-empty as "narrator
  // setup finished" once it knows we're in the judging phase, so a stale
  // queue-empty from the PREVIOUS round's show can't unblock the new round.
  let currentPhase = "idle";

  // ---------- WebSocket ----------
  function connect() {
    const wsProtocol = window.location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${wsProtocol}://${window.location.host}/ws/lobby/${ROOM}`);

    ws.onopen = () => {
      ttsEls().status.textContent = "Connected ✓";
    };

    ws.onmessage = (evt) => {
      let msg;
      try { msg = JSON.parse(evt.data); } catch (e) { return; }
      handleMessage(msg);
    };

    ws.onclose = () => {
      ttsEls().status.textContent = "Disconnected — retrying…";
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
      // A TV that (re)loads mid-game should land on the game screen; the
      // server follows up with a game_state to restore the live round.
      if (msg.game_started) setGameScreen(true);
    } else if (msg.type === "speak" || msg.type === "speak_batch") {
      handleSpeak(msg);
    } else if (msg.type === "game_started") {
      els.startBtn.disabled = true;
      els.startHint.textContent = "Game started! 🚀";
      setGameScreen(true);
    } else if (msg.type === "game_state") {
      if (msg.phase && msg.phase !== "idle") setGameScreen(true);
      applyGameState(msg);
    } else if (msg.type === "art_reveal") {
      if (pendingReveal && msg.show_id === activeShowId && msg.player_id === pendingReveal.id) {
        pendingReveal.finish(msg);
      }
    } else if (msg.type === "lobby_reset" || msg.type === "play_again") {
      clearAudioQueue();
      currentPhase = "idle";
      setGameScreen(false);
      els.startHint.textContent = "Lobby reset — new game ready!";
    } else if (msg.type === "error") {
      ttsEls().status.textContent = "Server: " + msg.detail;
    }
  }

  // ---------- Rendering ----------
  function renderPlayers(players) {
    els.playerCount.textContent = players.length;
    els.playerGrid.innerHTML = "";
    for (const k of Object.keys(playerInfo)) delete playerInfo[k];
    if (players.length === 0) {
      els.playerGrid.innerHTML = '<p class="empty-hint">No one here yet… share the URL above!</p>';
      return;
    }
    players.forEach((p) => {
      playerInfo[p.player_id] = { nickname: p.nickname || "Player", avatar: p.avatar || FALLBACK_AVATAR };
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
      const gel = document.getElementById("game-cast-name-" + i);
      if (gel && card.name) gel.textContent = card.name;
    });
  }

  function highlightSpeaker(role) {
    // Highlight the cast row that's currently on screen (lobby or game).
    const row = gameActive ? els.gameCastRow : els.castRow;
    row.querySelectorAll(".cast-avatar").forEach((a) => a.classList.remove("speaking"));
    if (!role) return;
    const el = row.querySelector(`[data-role="${role}"]`);
    if (el) el.classList.add("speaking");
  }

  // ---------- Player response display (judging show) ----------
  // While the narrator reads a player's submission, show that player's
  // portrait card + the full text so the room can read along. `item` is a
  // queued speak item; only reveal items carry player_id/display_text.
  function showResponse(item) {
    if (!item || !item.player_id) { hideResponse(); return; }
    const info = playerInfo[item.player_id] || {};
    els.responseAvatar.src = info.avatar || FALLBACK_AVATAR;
    els.responseAvatar.onerror = () => { els.responseAvatar.onerror = null; els.responseAvatar.src = FALLBACK_AVATAR; };
    els.responseName.textContent = item.player_name || info.nickname || "Player";
    els.responseText.textContent = item.display_text || item.text || "";
    els.responsePanel.classList.toggle("censored", !!item.censored);
    els.responsePanel.classList.toggle("playout", !!item.is_playout);
    els.responsePanel.classList.remove("hidden");
  }

  const arena = document.getElementById("brawl");

  function showBrawl(fighters) {
    arena.replaceChildren();
    fighters.forEach((fighter, index) => {
      if (index) {
        const vs = document.createElement("strong");
        vs.textContent = "VS";
        arena.append(vs);
      }
      const card = document.createElement("figure");
      card.dataset.player = fighter.player_id;
      const art = new Image();
      art.src = fighter.image;
      art.alt = fighter.player_name + "’s fighter";
      const caption = document.createElement("figcaption");
      const portrait = new Image();
      portrait.src = playerInfo[fighter.player_id]?.avatar || FALLBACK_AVATAR;
      portrait.alt = "";
      caption.append(portrait, fighter.player_name);
      card.append(art, caption);
      arena.append(card);
    });
    arena.classList.remove("hidden");
  }

  // The queued marker contains no secret. Request it after all three clips finish.
  let pendingReveal = null;
  function requestReveal(id) {
    return new Promise(resolve => {
      if (ws?.readyState !== WebSocket.OPEN) return resolve(null);
      const finish = msg => {
        clearTimeout(timer);
        pendingReveal = null;
        resolve(msg);
      };
      const timer = setTimeout(() => finish(null), 5000);
      pendingReveal = { id, finish };
      ws.send(JSON.stringify({ type: "art_reveal", player_id: id, show_id: activeShowId }));
    });
  }

  function showArtwork(item) {
    if (item.artwork) {
      els.drawing.src = item.artwork;
      els.portrait.src = playerInfo[item.player_id]?.avatar || FALLBACK_AVATAR;
      els.artist.textContent = item.player_name;
      els.result.textContent = "";
      els.gallery.classList.remove("hidden");
    }
    els.label.textContent = item.art_label;
    if (item.points != null) {
      if (item.display_text) els.line.textContent = item.display_text;
      els.result.textContent = "+" + item.points.toLocaleString() + " pts";
    } else {
      els.line.textContent = item.concept || item.text;
      if (item.scores) els.result.textContent = item.scores.map(score => score + "/10").join("  ·  ");
    }
  }

  function hideResponse() {
    els.gallery.classList.add("hidden");
    arena.classList.add("hidden");
    els.responsePanel.classList.add("hidden");
  }

  // Called at the start of each queued line: show the player's card + text
  // while the narrator reads their submission, otherwise hide the panel.
  function updateResponse(item) {
    if (item.ceremony) {
      els.ceremony.textContent = item.speaker + " — " + item.text;
      return;
    }
    if (item.art_label) return showArtwork(item);
    if (item.ends_debate) return; // Keep both fighters visible until the verdict.
    if (item.fighters) return showBrawl(item.fighters);
    if (item.winner_id) {
      for (const card of arena.querySelectorAll("figure")) {
        card.classList.toggle("winner", card.dataset.player === item.winner_id);
      }
      return;
    }
    if (!arena.classList.contains("hidden") && item.role?.startsWith("judge_")) return;
    if (item && item.player_id) showResponse(item);
    else hideResponse();
  }

  // ---------- Game state (TV) ----------
  // The server pushes one `game_state` message per phase change; it carries
  // the active scenario, timer deadline, and the current leaderboard, so the
  // TV can resume mid-round after a refresh just like the phones do.
  function applyGameState(msg) {
    const phase = msg.phase || "idle";
    currentPhase = phase;
    if (phase === "prompt" && msg.scenario) {
      els.leaderboardPanel.classList.add("hidden");
      els.finalPanel.classList.add("hidden");
      els.roundPanel.classList.remove("hidden");
      els.roundBadge.textContent = "Round " + msg.current_round;
      els.roundTitle.textContent = msg.scenario.round_title || "";
      // The big question on screen is the actual scenario (narrator_setup);
      // the short phone instruction is a secondary line underneath.
      els.roundQuestion.textContent = msg.scenario.narrator_setup || "";
      els.roundQuestion.classList.toggle("hidden", !msg.scenario.narrator_setup);
      els.roundPrompt.textContent = msg.scenario.phone_prompt || "";
      els.roundPrompt.classList.toggle("hidden", !msg.scenario.phone_prompt || msg.round_mode === "drawing");
      roundTimerTotal = msg.round_timer_seconds || 0;
      roundTimerDeadline = msg.timer_deadline || 0;
      if (roundTimerInterval) clearInterval(roundTimerInterval);
      tickRoundTimer();
      roundTimerInterval = setInterval(tickRoundTimer, 250);
      els.gameHint.textContent = msg.round_mode === "drawing" ? "Players are drawing…" : "Players are writing…";
    } else if (phase === "judging") {
      hideRoundPanel();
      els.leaderboardPanel.classList.add("hidden");
      els.finalPanel.classList.add("hidden");
      els.gameHint.textContent = "The judges are deliberating… ⚖️";
    } else if (phase === "leaderboard") {
      hideRoundPanel();
      els.finalPanel.classList.add("hidden");
      renderLeaderboard(msg.leaderboard);
      els.gameHint.textContent = "Next round coming up…";
    } else if (phase === "finished") {
      hideRoundPanel();
      els.leaderboardPanel.classList.add("hidden");
      renderFinalScores(msg.leaderboard);
      els.gameHint.textContent = "Game over! 🏁";
    } else {
      // idle: back to the lobby.
      setGameScreen(false);
    }
  }

  function renderFinalScores(board) {
    if (!board || !board.rows) return;
    els.finalPanel.classList.remove("hidden");
    els.ceremony.textContent = board.rows.length ? board.rows[0].nickname + " takes the crown!" : "";
    els.finalList.innerHTML = "";
    board.rows.forEach((row, i) => {
      const li = document.createElement("li");
      li.className = "lb-row" + (i === 0 ? " lb-winner" : "");

      const medal = document.createElement("span");
      medal.className = "lb-medal";
      medal.textContent = i === 0 ? "👑" : i === 1 ? "🥈" : i === 2 ? "🥉" : i + 1;
      li.appendChild(medal);

      const img = document.createElement("img");
      img.className = "lb-avatar";
      img.alt = (row.nickname || "Player") + "'s portrait";
      img.src = row.avatar || FALLBACK_AVATAR;
      img.onerror = () => { img.onerror = null; img.src = FALLBACK_AVATAR; };
      li.appendChild(img);

      const name = document.createElement("span");
      name.className = "lb-name";
      name.textContent = row.nickname || "Player";
      li.appendChild(name);

      const pts = document.createElement("span");
      pts.className = "lb-points";
      pts.textContent = row.score + " pts";
      li.appendChild(pts);

      els.finalList.appendChild(li);
    });
  }

  function tickRoundTimer() {
    if (!roundTimerDeadline) {
      // Timer is held while the narrator reads the setup out loud.
      els.timerSeconds.textContent = "…";
      els.timerFill.style.width = "100%";
      els.timerFill.classList.remove("timer-low");
      return;
    }
    const remainingMs = roundTimerDeadline - Date.now();
    const remaining = Math.max(0, remainingMs / 1000);
    els.timerSeconds.textContent = Math.ceil(remaining) + "s";
    const pct = roundTimerTotal > 0 ? (remaining / roundTimerTotal) * 100 : 0;
    els.timerFill.style.width = pct + "%";
    els.timerFill.classList.toggle("timer-low", remaining <= 10);
    if (remaining <= 0 && roundTimerInterval) {
      clearInterval(roundTimerInterval);
      roundTimerInterval = null;
    }
  }

  function hideRoundPanel() {
    if (roundTimerInterval) {
      clearInterval(roundTimerInterval);
      roundTimerInterval = null;
    }
    els.roundPanel.classList.add("hidden");
  }

  function renderLeaderboard(board) {
    if (!board || !board.rows) return;
    els.leaderboardPanel.classList.remove("hidden");
    els.leaderboardList.innerHTML = "";
    board.rows.forEach((row) => {
      const li = document.createElement("li");
      li.className = "lb-row";

      const img = document.createElement("img");
      img.className = "lb-avatar";
      img.alt = (row.nickname || "Player") + "'s portrait";
      img.src = row.avatar || FALLBACK_AVATAR;
      img.onerror = () => { img.onerror = null; img.src = FALLBACK_AVATAR; };
      li.appendChild(img);

      const name = document.createElement("span");
      name.className = "lb-name";
      name.textContent = row.nickname || "Player";
      li.appendChild(name);

      if (board.censored && board.censored[row.player_id]) {
        const buzz = document.createElement("span");
        buzz.className = "lb-buzz";
        buzz.textContent = "🚨";
        buzz.title = "Family-Friendly Buzzer!";
        li.appendChild(buzz);
      }

      const pts = document.createElement("span");
      pts.className = "lb-points";
      const gained = board.round_points && board.round_points[row.player_id];
      pts.textContent = row.score + (gained ? " (+" + gained + ")" : "") + " pts";
      li.appendChild(pts);

      els.leaderboardList.appendChild(li);
    });
  }

  // ---------- TTS audio queue ----------
  // Judge rounds are produced server-side against STANDARD_JUDGING_SCHEMA and
  // BRAWL_JUDGING_SCHEMA (see schemas.py); their judge_reviews entries arrive
  // as speak / speak_batch messages. Reviews that belong to a live argument
  // between two judges carry interrupt:true and may talk over the clip on
  // air — every other Kokoro clip plays strictly one at a time.
  function handleSpeak(msg) {
    const items = msg.type === "speak_batch" ? (msg.items || []) : [msg];
    if (msg.type === "speak_batch" && msg.show_id) {
      activeShowId = msg.show_id;
      // Tell the server we've received and queued the show batch. This gates
      // the show_id-agnostic tts_queue_empty fallback so a stale queue-empty
      // from the narrator setup can't unblock the judging task early.
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "show_received", data: { show_id: msg.show_id } }));
      }
    }
    items.forEach((item) => {
      // interrupt:true marks a judge-argument line: it may talk over the clip
      // currently on air. It is still QUEUED in order (not fired immediately)
      // so each interrupt overlaps only the line that was on air right before
      // it — never the narrator intro or an earlier judge.
      audioQueue.push({
        role: item.role || item.speaker || null,
        speaker: item.speaker_name || item.speaker || "Announcer",
        text: item.text || "",
        voice: item.voice || null,
        interrupt: !!item.interrupt,
        // Reveal metadata (only on the narrator's read-aloud of a submission):
        // lets the TV show the player's card + full text while it's spoken.
        artwork: item.artwork,
        art_label: item.art_label,
        reveal_for: item.reveal_for,
        points: item.points,
        ceremony: item.ceremony,
        ends_debate: item.ends_debate,
        fighters: item.fighters,
        winner_id: item.winner_id,
        player_id: item.player_id || null,
        player_name: item.player_name || null,
        display_text: item.display_text || null,
        censored: !!item.censored,
      });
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
        if (item.reveal_for) {
          const reveal = await requestReveal(item.reveal_for);
          if (currentPhase !== "judging") continue;
          if (reveal) Object.assign(item, reveal);
        }
        ttsEls().speaker.textContent = item.speaker;
        ttsEls().status.textContent = "Speaking…";
        highlightSpeaker(item.role);
        updateResponse(item);
        const next = audioQueue[0];
        const canPairInterrupt =
          item.role &&
          item.role.startsWith("judge_") &&
          next &&
          next.interrupt &&
          next.role &&
          next.role.startsWith("judge_");

        if (item.interrupt) {
          await playInterrupt(item);
          while (interruptClip && !interruptClip.done) {
            await new Promise((r) => setTimeout(r, 50));
          }
        } else if (canPairInterrupt) {
          audioQueue.shift();
          await playPair(item, next);
        } else {
          await playItem(item);
          while (interruptClip && audioQueue.length > 0 && !interruptClip.done) {
            await new Promise((r) => setTimeout(r, 50));
          }
        }
        if (audioQueue.length > 0) {
          await new Promise((r) => setTimeout(r, 600));
        }
      }
    } finally {
      isPlayingAudio = false;
      currentAudio = null;
      interruptClip = null;
      ttsEls().speaker.textContent = "—";
      ttsEls().status.textContent = "Idle";
      highlightSpeaker(null);
      hideResponse();
      if (activeShowId && ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "tts_done", data: { show_id: activeShowId } }));
        activeShowId = null;
      }
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "tts_queue_empty", data: { phase: currentPhase } }));
      }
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
      ttsEls().status.textContent = "TTS failed: " + err;
    }
  }

  // A normal line immediately followed by an interrupting judge: play the two
  // as a pair so the judge cuts in near the tail of the first line (the
  // argument), instead of firing the interrupt at the very start of the show.
  // The first clip plays through the main slot; the interrupt rides on top and
  // we wait for BOTH to finish before the next line starts.
  async function playPair(main, inter) {
    if (!main.text) {
      if (inter.text) await playInterrupt(inter, null);
      return;
    }
    let mainAudio = null;
    try {
      const resp = await fetch("/api/tts/speak", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: main.text, voice: main.voice, role: main.role }),
      });
      if (!resp.ok) throw new Error("TTS " + resp.status);
      const blob = await resp.blob();
      unlockAudio();
      mainAudio = new Audio(URL.createObjectURL(blob));
      currentAudio = mainAudio;
      activeAudios.push(mainAudio);
      let interruptStart = null;
      const fire = () => {
        if (!interruptStart) interruptStart = playInterrupt(inter, main.role);
      };
      // Cut in near the tail of longer lines. Short lines get a full reply on end.
      const check = () => {
        if (interruptStart || mainAudio.paused || mainAudio.ended) return;
        const d = mainAudio.duration;
        if (d && isFinite(d) && d > 2.0 && mainAudio.currentTime >= d - 1.1) {
          fire();
        }
      };
      mainAudio.ontimeupdate = check;
      mainAudio.onended = () => {
        fire();
        activeAudios = activeAudios.filter((a) => a !== mainAudio);
        if (currentAudio === mainAudio) currentAudio = null;
        URL.revokeObjectURL(mainAudio.src);
      };
      mainAudio.onerror = () => {
        activeAudios = activeAudios.filter((a) => a !== mainAudio);
        if (currentAudio === mainAudio) currentAudio = null;
      };
      const playOk = await mainAudio.play().then(() => true, () => false);
      if (!playOk) {
        // Autoplay blocked: drop the main clip so the wait loop below can exit.
        activeAudios = activeAudios.filter((a) => a !== mainAudio);
        if (currentAudio === mainAudio) currentAudio = null;
        showEnableSound();
      }
      while (activeAudios.includes(mainAudio)) {
        await new Promise((r) => setTimeout(r, 50));
      }
      // Kokoro may still be synthesizing the reply when the main clip ends.
      await interruptStart;
      while (interruptClip && !interruptClip.done) {
        await new Promise((r) => setTimeout(r, 50));
      }
    } catch (err) {
      ttsEls().status.textContent = "TTS failed: " + err;
    }
  }

  // The only exception to non-overlapping playback: an interrupting judge
  // argument starts a second clip on top of the one already on air.
  // `restoreRole` is the role to re-highlight once the interrupt ends (the
  // main speaker, when called from playPair).
  async function playInterrupt(item, restoreRole) {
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
      ttsEls().speaker.textContent = item.speaker;
      // Light up the interrupting judge's card while they talk over the main line.
      highlightSpeaker(item.role);
      audio.onended = () => {
        activeAudios = activeAudios.filter((a) => a !== audio);
        if (interruptClip && interruptClip.audio === audio) interruptClip.done = true;
        URL.revokeObjectURL(audio.src);
        // Judge is done: hand the highlight back to whoever was on air.
        highlightSpeaker(restoreRole || null);
      };
      audio.onerror = () => {
        activeAudios = activeAudios.filter((a) => a !== audio);
        if (interruptClip && interruptClip.audio === audio) interruptClip.done = true;
        highlightSpeaker(restoreRole || null);
      };
      await audio.play();
    } catch (err) {
      // Interrupts must never stall the main queue.
      if (interruptClip) interruptClip.done = true;
      highlightSpeaker(restoreRole || null);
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
    pendingReveal?.finish(null);
    audioQueue.length = 0;
    activeShowId = null;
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
    const t = ttsEls();
    if (!t.enable.classList.contains("hidden")) return;
    t.enable.classList.remove("hidden");
    t.status.textContent = "Click 🔊 Enable Sound to hear the announcer";
  }

  function onEnableSoundClick() {
    unlockAudio();
    const t = ttsEls();
    t.enable.classList.add("hidden");
    t.status.textContent = "Sound enabled — speaking next line";
    if (currentAudio) currentAudio.play().catch(() => {});
  }
  els.ttsEnable.addEventListener("click", onEnableSoundClick);
  els.gameTtsEnable.addEventListener("click", onEnableSoundClick);

  // Tail silence after a clip's 'ended' event before we resolve it. Kokoro
  // clips can lose their final syllable if the next clip (or the queue drain)
  // kicks in the instant 'ended' fires; a short buffer keeps the last words
  // audible. 400ms is long enough that the narrator's outcome line is fully
  // heard before judge_1's clip starts (the TTS cutoff fix).
  const TTS_TAIL_BUFFER_MS = 400;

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
      audio.onended = () => setTimeout(() => settle(true), TTS_TAIL_BUFFER_MS);
      audio.onerror = () => settle(false);
      audio.play()
        .catch((err) => {
          if (err && err.name === "NotAllowedError") settle(false);
        });
    });
  }

  // ---------- Buttons ----------
  els.playAgain.addEventListener("click", () => {
    if (currentPhase === "finished" && ws?.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "play_again" }));
    }
  });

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

  els.gameResetBtn.addEventListener("click", () => {
    if (!confirm("Reset the game? All players and scores will be cleared.")) return;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "reset" }));
    }
  });

  // Host-only manual override: skip the clip currently on air. This is the ONE
  // place audio is ever cut short — phase transitions never do it automatically.
  // The queue keeps draining and will echo tts_queue_empty when it's silent.
  els.gameTtsSkip.addEventListener("click", () => {
    skipCurrentAudio();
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
