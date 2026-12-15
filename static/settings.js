(function () {
  "use strict";

  const ROOM_LABEL = ["1: Crisis Mode", "2: Sketch Brawl", "3: Terrible Alibi", "4: Abstract Art", "5: Ruin the Moment", "6: Final Boss Arsenal"];
  const CAST_ROLES = [
    { key: 0, title: "Narrator" },
    { key: 1, title: "Judge 1" },
    { key: 2, title: "Judge 2" },
    { key: 3, title: "Judge 3" },
  ];

  const els = {
    llmBaseUrl: document.getElementById("llm-base-url"),
    llmModel: document.getElementById("llm-model"),
    fetchModelsBtn: document.getElementById("fetch-models-btn"),
    ttsBaseUrl: document.getElementById("tts-base-url"),
    castCards: document.getElementById("cast-cards"),
    roundToggles: document.getElementById("round-toggles"),
    gratedMode: document.getElementById("grated-mode"),
    roundTimer: document.getElementById("round-timer"),
    drawingTimer: document.getElementById("drawing-timer"),
    testConnBtn: document.getElementById("test-connections-btn"),
    connResults: document.getElementById("conn-results"),
    saveBtn: document.getElementById("save-btn"),
    saveStatus: document.getElementById("save-status"),
  };

  let config = null;
  const audioCache = {};

  async function loadConfig() {
    const resp = await fetch("/api/config");
    config = await resp.json();
    els.llmBaseUrl.value = config.llm_base_url || "";
    els.ttsBaseUrl.value = config.tts_base_url || "";
    els.gratedMode.checked = !!config.grated_mode;
    els.roundTimer.value = config.round_timer_seconds ?? 60;
    els.drawingTimer.value = config.drawing_timer_seconds ?? 30;
    renderModelSelect();
    renderCastCards();
    renderRoundToggles();
    fetchModels();
  }

  function renderModelSelect() {
    els.llmModel.innerHTML = "";
    const opt = document.createElement("option");
    opt.value = config.llm_model || "";
    opt.textContent = config.llm_model || "(current)";
    els.llmModel.appendChild(opt);
  }

  async function fetchModels() {
    els.fetchModelsBtn.disabled = true;
    els.fetchModelsBtn.textContent = "Fetching…";
    try {
      const base = els.llmBaseUrl.value.trim();
      const url = "/api/llm/models" + (base ? "?base_url=" + encodeURIComponent(base) : "");
      const resp = await fetch(url);
      const data = await resp.json();
      els.llmModel.innerHTML = "";
      const models = data.models || [];
      if (models.length === 0) {
        const opt = document.createElement("option");
        opt.value = config.llm_model || "";
        opt.textContent = (config.llm_model || "(unreachable)") + (data.error ? " — " + data.error : "");
        els.llmModel.appendChild(opt);
      } else {
        models.forEach((m) => {
          const opt = document.createElement("option");
          opt.value = m;
          opt.textContent = m;
          if (m === config.llm_model) opt.selected = true;
          els.llmModel.appendChild(opt);
        });
      }
    } catch (err) {
      els.connResults.textContent = "Model fetch failed: " + err;
    } finally {
      els.fetchModelsBtn.disabled = false;
      els.fetchModelsBtn.textContent = "Fetch Models";
    }
  }

  function renderCastCards() {
    els.castCards.innerHTML = "";
    config.cast_cards.forEach((card, i) => {
      const div = document.createElement("div");
      div.className = "cast-card";
      div.innerHTML =
        "<h3>" + CAST_ROLES[i].title + "</h3>" +
        '<label>Name</label><input type="text" data-role="' + i + '" data-field="name" value="' + escapeAttr(card.name) + '">' +
        '<label>Voice ID</label><input type="text" data-role="' + i + '" data-field="voice" value="' + escapeAttr(card.voice) + '">' +
        "<label>Personality</label><textarea data-role=\"" + i + '" data-field="prompt">' + escapeHtml(card.prompt) + "</textarea>" +
        '<div class="card-actions"><button class="btn btn-secondary" data-test="' + i + '">Test Voice 🔊</button></div>';
      els.castCards.appendChild(div);
    });

    els.castCards.querySelectorAll("button[data-test]").forEach((btn) => {
      btn.addEventListener("click", () => testVoice(parseInt(btn.dataset.test, 10), btn));
    });
    els.castCards.querySelectorAll("input, textarea").forEach((el) => {
      el.addEventListener("input", () => {
        const idx = parseInt(el.dataset.role, 10);
        config.cast_cards[idx][el.dataset.field] = el.value;
      });
    });
  }

  async function testVoice(index, btn) {
    const card = config.cast_cards[index];
    btn.disabled = true;
    btn.textContent = "Loading…";
    try {
      const resp = await fetch("/api/tts/test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: "Hello everyone, I'm " + card.name + ", and I can't wait to ruin some friendships!",
          voice: card.voice,
        }),
      });
      if (!resp.ok) throw new Error("TTS server returned " + resp.status);
      const blob = await resp.blob();
      const audio = new Audio(URL.createObjectURL(blob));
      audio.play();
      audio.onended = () => {
        btn.disabled = false;
        btn.textContent = "Test Voice 🔊";
      };
    } catch (err) {
      btn.textContent = "Failed ❌";
      setTimeout(() => {
        btn.disabled = false;
        btn.textContent = "Test Voice 🔊";
      }, 2500);
    }
  }

  function renderRoundToggles() {
    els.roundToggles.innerHTML = "";
    ROOM_LABEL.forEach((label, i) => {
      const lbl = document.createElement("label");
      lbl.className = "round-toggle";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = !!(config.rounds_enabled && config.rounds_enabled[i]);
      cb.addEventListener("change", () => {
        config.rounds_enabled[i] = cb.checked;
      });
      lbl.appendChild(cb);
      lbl.appendChild(document.createTextNode(label));
      els.roundToggles.appendChild(lbl);
    });
  }

  async function testConnections() {
    els.testConnBtn.disabled = true;
    els.connResults.textContent = "Pinging services…";
    try {
      const resp = await fetch("/api/test-connections", { method: "POST" });
      const data = await resp.json();
      const llm = data.llm.ok ? "✅" : "❌";
      const tts = data.tts.ok ? "✅" : "❌";
      els.connResults.textContent =
        llm + " LLM:  " + data.llm.detail + "\n" +
        tts + " TTS:  " + data.tts.detail;
    } catch (err) {
      els.connResults.textContent = "Connection test failed: " + err;
    } finally {
      els.testConnBtn.disabled = false;
    }
  }

  async function saveSettings() {
    els.saveBtn.disabled = true;
    els.saveStatus.textContent = "Saving…";
    try {
      const payload = {
        llm_base_url: els.llmBaseUrl.value.trim(),
        llm_model: els.llmModel.value,
        tts_base_url: els.ttsBaseUrl.value.trim(),
        cast_cards: config.cast_cards,
        grated_mode: els.gratedMode.checked,
        round_timer_seconds: parseInt(els.roundTimer.value, 10) || 60,
        drawing_timer_seconds: parseInt(els.drawingTimer.value, 10) || 30,
        rounds_enabled: Array.from(els.roundToggles.querySelectorAll("input")).map((cb) => cb.checked),
      };
      const resp = await fetch("/api/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) throw new Error("Server returned " + resp.status);
      els.saveStatus.textContent = "Saved ✓";
      setTimeout(() => (els.saveStatus.textContent = ""), 3000);
    } catch (err) {
      els.saveStatus.textContent = "Save failed: " + err;
      els.saveStatus.style.color = "var(--err)";
    } finally {
      els.saveBtn.disabled = false;
    }
  }

  function escapeHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function escapeAttr(s) {
    return String(s).replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  els.fetchModelsBtn.addEventListener("click", fetchModels);
  els.testConnBtn.addEventListener("click", testConnections);
  els.saveBtn.addEventListener("click", saveSettings);

  loadConfig();
})();