/* The browser renders telemetry; only the local Python runtime advances life. */
(() => {
  const el = (id) => document.getElementById(id);
  const esc = (value) =>
    String(value ?? "—").replace(
      /[&<>"']/g,
      (c) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[c],
    );
  const number = (v, d = 2) =>
    typeof v === "number" && Number.isFinite(v)
      ? v.toLocaleString("pt-BR", {
          maximumFractionDigits: d,
          minimumFractionDigits: d,
        })
      : "—";
  const labels = {
    MOVE_UP: "Mover ao norte",
    MOVE_DOWN: "Mover ao sul",
    MOVE_LEFT: "Mover a oeste",
    MOVE_RIGHT: "Mover a leste",
    STAY: "Permanecer",
    ORIENT_UP: "Olhar ao norte",
    ORIENT_DOWN: "Olhar ao sul",
    ORIENT_LEFT: "Olhar a oeste",
    ORIENT_RIGHT: "Olhar a leste",
    outside: "Fora do abrigo",
    entrance: "Entrada",
    interior: "Interior",
    deep: "Abrigo profundo",
    shelter_entrance: "Entrada",
    shelter_interior: "Interior",
    shelter_deep: "Abrigo profundo",
    PATROL: "Patrulha",
    CHASE: "Perseguição",
    INVESTIGATE: "Investigação",
    RECOVER: "Recuperação",
    AMBUSH: "Emboscada",
    WAIT: "Espera",
    health: "Saúde",
    hunger: "Fome",
    hunger_pressure: "Custo da fome",
    night_exposure: "Exposição noturna",
    homeostasis_penalty: "Desequilíbrio fisiológico",
    death_penalty: "Morte",
    resting: "Repouso",
    fatigue_pressure: "Custo da fadiga",
    sleep_debt_pressure: "Custo da falta de sono",
    food_progress: "Aproximação do alimento",
    shelter_progress: "Aproximação do abrigo",
    predator_escape: "Fuga do predador",
    day_exploration: "Exploração diurna",
    action_cost: "Custo da ação",
    terrain_cost: "Custo do terreno",
    shelter_entry: "Entrada no abrigo",
    night_shelter_bonus: "Proteção noturna",
    last_move_dx: "Deslocamento horizontal",
    last_move_dy: "Deslocamento vertical",
    fatigue: "Fadiga",
    sleep_debt: "Dívida de sono",
    food_eaten: "Alimentos consumidos",
    predator_contacts: "Contatos com predador",
    sleep_events: "Eventos de sono",
    rest_steps: "Passos em repouso",
    shelter_entries: "Entradas no abrigo",
    shelter_exits: "Saídas do abrigo",
    night_deep_steps: "Noite no abrigo profundo",
    updates: "Atualizações",
    td_error: "Erro temporal",
    learning_rate: "Taxa de aprendizagem",
    readout_delta_norm: "Mudança nos pesos",
    trainable_parameters: "Parâmetros aprendidos",
    exploration: "Temperatura de exploração",
    training_reward: "Recompensa de treino",
    survival_reward: "Bônus de sobrevivência",
    last_reward: "Última recompensa",
    cumulative_reward: "Recompensa acumulada",
    mean_reward: "Recompensa média",
    algorithm: "Algoritmo",
  };
  Object.assign(labels, {
    inside: "Interior",
    AWAKE: "Acordada",
    SETTLING: "Acomodando-se",
    RESTING: "Em repouso",
    DEEP_SLEEP: "Sono profundo",
    OPEN: "Aberto",
    CLUTTER: "Vegetação densa",
    NARROW: "Passagem estreita",
    BLOCKED: "Bloqueado",
    rest_streak: "Passos consecutivos em repouso",
    predator_sightings: "Avistamentos do predador",
    predator_escapes: "Escapes do predador",
    target: "Alvo",
    age: "Idade em passos",
    ttl: "Validade em passos",
    certainty: "Certeza",
    dx: "Direção lembrada · horizontal",
    dy: "Direção lembrada · vertical",
    lizard_patrol_target: "Alvo de patrulha",
    lizard_wait_target: "Alvo de espera",
    occluded: "Obstruído",
    night_ticks: "Passos à noite",
    night_shelter_ticks: "Noite no abrigo",
    night_still_ticks: "Noite sem movimento",
    night_role_ticks: "Passos por área à noite",
    night_role_distribution: "Ocupação noturna por área",
    predator_state_ticks: "Passos por estado do predador",
    predator_state_occupancy: "Ocupação por estado do predador",
    predator_mode_transitions: "Mudanças de estado do predador",
    dominant_predator_state: "Estado predominante do predador",
    predator_response_events: "Respostas ao predador",
    mean_predator_response_latency: "Tempo médio de resposta em passos",
    mean_sleep_debt: "Dívida média de sono",
    food_distance_delta: "Progresso até alimento",
    shelter_distance_delta: "Progresso até abrigo",
    alive_bonus: "Último bônus de vida",
    survival_reward: "Bônus por passo vivo",
    training: "Treino",
    evaluation: "Avaliação",
    mixed: "Treino e avaliação",
    rest_drive: "Pressão para repousar",
    food_smell_dx_pos: "Alimento · leste",
    food_smell_dx_neg: "Alimento · oeste",
    food_smell_dy_pos: "Alimento · sul",
    food_smell_dy_neg: "Alimento · norte",
    shelter_dx_pos: "Abrigo · leste",
    shelter_dx_neg: "Abrigo · oeste",
    shelter_dy_pos: "Abrigo · sul",
    shelter_dy_neg: "Abrigo · norte",
    escape_dx_pos: "Fuga · leste",
    escape_dx_neg: "Fuga · oeste",
    escape_dy_pos: "Fuga · sul",
    escape_dy_neg: "Fuga · norte",
    food_smell_strength: "Intensidade do cheiro de alimento",
    predator_smell_strength: "Intensidade do cheiro do predador",
    visual_predator_threat: "Ameaça visual",
    olfactory_predator_threat: "Ameaça pelo olfato",
    on_food: "Sobre alimento",
    on_shelter: "No abrigo",
    light: "Luz",
    night: "Noite",
    recent_pain: "Dor recente",
    recent_contact: "Contato recente",
    action_resolved: "Ação executada",
    movement_applied: "Deslocamento",
    predator_contact: "Contato com predador",
    predator_update: "Movimento do predador",
    predator_sighting: "Predador avistado",
    feeding: "Alimentação",
    sleep_reset_due_to_threat: "Sono interrompido por ameaça",
    idle_open_penalty: "Custo de permanecer exposta",
    health: "Saúde",
    damage: "Dano",
    reward: "Recompensa",
    penalty: "Custo",
    moved: "Moveu-se",
    spider_pos: "Posição",
    predator_distance: "Distância do predador",
    mode_before: "Estado anterior",
    mode_after: "Estado atual",
    sleep_phase: "Sono",
    action: "Ação",
    rest_blocked: "Repouso interrompido",
    sleep_reset_move: "Sono interrompido por movimento",
    predator_threat: "Ameaça do predador",
    shelter_role: "Área do abrigo",
    fatigue_before: "Fadiga anterior",
    transition: "Mudança de estado",
    moved_each: "Movimento por predador",
  });
  const human = (k) => labels[k] || String(k).replaceAll("_", " ");
  const format = (v) =>
    v === null || v === undefined
      ? "—"
      : typeof v === "boolean"
        ? v
          ? "Sim"
          : "Não"
        : typeof v === "number"
          ? number(v, Number.isInteger(v) ? 0 : 3)
          : Array.isArray(v)
            ? v
                .map((x) => (typeof x === "number" ? number(x, 2) : format(x)))
                .join(", ")
            : typeof v === "object"
              ? JSON.stringify(v)
              : human(String(v));
  const kv = (label, value) =>
    `<div class="kv"><span>${esc(label)}</span><span>${esc(format(value))}</span></div>`;
  const stat = (label, value) =>
    `<div class="stat"><span>${esc(label)}</span><strong>${esc(value)}</strong></div>`;
  function bar(label, value, color, raw = false) {
    const valid = typeof value === "number" && Number.isFinite(value);
    const bounded = valid ? Math.max(0, Math.min(1, value)) : 0;
    return `<div class="bar"><span>${esc(label)}</span><div class="track"><div class="fill" style="width:${bounded * 100}%;background:${color}"></div></div><span class="value">${valid ? (raw ? number(value, 3) : number(value * 100, 0) + "%") : "—"}</span></div>`;
  }
  const fields = (obj, keys) =>
    keys.map((k) => kv(human(k), obj?.[k])).join("");
  let packet = DATA,
    live = !!DATA.runtime?.live,
    playing = !!DATA.runtime?.running,
    busy = false,
    batch = false,
    cancelBatch = false;
  let pendingCommands = 0,
    commandQueue = Promise.resolve();
  let pendingTransport = 0,
    requestedRunning = playing,
    terminalPauseUntil = 0,
    lastTerminalEpisode = null;
  const frames = DATA.frames || [],
    token = DATA.runtime?.token;
  let world;
  try {
    world = createEcologyScene(el("view"), DATA.map);
  } catch (error) {
    el("scene-error").hidden = false;
    el("scene-error").textContent =
      "A cena 3D não pôde iniciar. Verifique WebGL e a conexão com as bibliotecas Three.js. O painel continua disponível.";
    console.error(error);
  }
  const slider = el("slider");
  slider.max = Math.max(0, frames.length - 1);
  slider.hidden = live;
  function drawHistory(rows) {
    const c = el("history"),
      ctx = c.getContext("2d"),
      w = c.width,
      h = c.height;
    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = "#283a40";
    ctx.lineWidth = 1;
    for (let i = 0; i < 4; i++) {
      const y = 12 + ((h - 24) * i) / 3;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
    for (const [key, color] of [
      ["health", "#8be1bc"],
      ["hunger", "#ecc584"],
      ["fatigue", "#80b9d5"],
      ["sleep_debt", "#b6a2d3"],
    ]) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      let active = false;
      rows.forEach((r, i) => {
        if (typeof r[key] !== "number") {
          active = false;
          return;
        }
        const x = 6 + (i * (w - 12)) / Math.max(1, rows.length - 1),
          y = 12 + (1 - Math.max(0, Math.min(1, r[key]))) * (h - 24);
        active ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
        active = true;
      });
      ctx.stroke();
    }
  }
  function drawRewardHistory(rows) {
    const canvas = el("reward-history"),
      ctx = canvas.getContext("2d"),
      w = canvas.width,
      h = canvas.height;
    const rewards = rows.map((r) => r.reward).filter(Number.isFinite);
    ctx.clearRect(0, 0, w, h);
    el("reward-range").textContent = rewards.length
      ? `${rewards.length} ${rewards.length === 1 ? "passo" : "passos"} · mínima ${number(Math.min(...rewards))} · máxima ${number(Math.max(...rewards))}`
      : "Sem histórico de recompensa neste episódio.";
    if (!rewards.length) return;
    const low = Math.min(0, ...rewards),
      high = Math.max(0, ...rewards),
      span = Math.max(0.01, high - low),
      y = (value) => 8 + ((high - value) / span) * (h - 16);
    ctx.strokeStyle = "#40535a";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, y(0));
    ctx.lineTo(w, y(0));
    ctx.stroke();
    ctx.strokeStyle = "#ecc584";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    rewards.forEach((reward, i) => {
      const x = 6 + (i * (w - 12)) / Math.max(1, rewards.length - 1);
      if (i) ctx.lineTo(x, y(reward));
      else ctx.moveTo(x, y(reward));
    });
    ctx.stroke();
  }
  function drawNeural(rows) {
    const c = el("neural-chart"),
      ctx = c.getContext("2d"),
      w = c.width,
      h = c.height;
    ctx.clearRect(0, 0, w, h);
    if (!rows.length) return;
    const max = Math.max(0.05, ...rows.map((r) => Math.abs(r.activity || 0))),
      bw = w / rows.length;
    rows.forEach((r, i) => {
      const height = (Math.abs(r.activity || 0) / max) * (h - 32);
      ctx.fillStyle = r.activity >= 0 ? "#8be1bc" : "#ecc584";
      ctx.fillRect(i * bw + 3, h - height - 20, bw - 6, height);
      ctx.fillStyle = "#91a6a9";
      ctx.font = "17px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(r.type || "", i * bw + bw / 2, h - 1, Math.max(30, bw - 6));
    });
  }
  function replaceDetails(id, html) {
    const container = el(id);
    const opened = new Set(
      [...container.querySelectorAll("details[open]")].map(
        (detail) => detail.querySelector("summary")?.textContent,
      ),
    );
    container.innerHTML = html;
    container.querySelectorAll("details").forEach((detail) => {
      detail.open = opened.has(detail.querySelector("summary")?.textContent);
    });
  }
  function eventMarkup(events) {
    const routine = new Set([
      "snapshot",
      "effects_applied",
      "contact_check",
      "autonomic_summary",
      "distance_deltas",
      "reward_summary",
      "postprocess_complete",
      "memory_refreshed",
      "tick_complete",
      "sleep_reset_off_shelter",
    ]);
    const meaningful = events.filter(
      (event) =>
        typeof event === "string" ||
        (!routine.has(event.name) &&
          !(event.name === "movement_applied" && !event.payload?.moved) &&
          !(
            event.name === "predator_update" &&
            !event.payload?.moved &&
            !event.payload?.transition
          )),
    );
    return (
      meaningful
        .slice(-12)
        .reverse()
        .map((event) => {
          if (typeof event === "string")
            return `<div class="event">${esc(event)}</div>`;
          const payload = event.payload || {};
          const text =
            event.name === "action_resolved"
              ? human(
                  payload.executed_action || payload.intended_action || "STAY",
                )
              : Object.entries(payload)
                  .filter(
                    ([key, value]) =>
                      !["event_log", "reward_components"].includes(key) &&
                      (value === null ||
                        typeof value !== "object" ||
                        Array.isArray(value)),
                  )
                  .slice(0, 4)
                  .map(([key, value]) => `${human(key)}: ${format(value)}`)
                  .join(" · ");
          return `<div class="event"><strong>${esc(human(event.name || event.stage || "Evento"))}</strong>${text ? `<br>${esc(text)}` : ""}</div>`;
        })
        .join("") ||
      '<p class="muted">Sem novos eventos relevantes neste passo.</p>'
    );
  }
  function showFrame(frame, p = packet) {
    if (!frame) return;
    if (!live) p = { ...p, ...frame };
    const state = p.state || frame.state || frame;
    const runtime = live
      ? p.runtime || {}
      : { done: frame.done, episode: frame.episode ?? 0 };
    const displayTick = frame.world_tick ?? state.tick ?? frame.tick ?? 0;
    const neural = frame.neural || {},
      diagnostics = p.diagnostics || {};
    world?.apply(frame, p);
    el("phase").textContent = frame.night
      ? "Noite · luz lunar"
      : "Dia · luz natural";
    el("action").textContent = human(frame.action || "STAY");
    el("position").textContent =
      `${frame.spider?.x ?? "—"}, ${frame.spider?.y ?? "—"}`;
    el("ticklabel").textContent = `Passo ${displayTick}`;
    el("episode").textContent = `Episódio ${(runtime.episode ?? 0) + 1}`;
    const dead = runtime.terminal_reason === "death" || frame.health <= 0;
    if (live && runtime.done && runtime.episode !== lastTerminalEpisode) {
      terminalPauseUntil = performance.now() + 1500;
      lastTerminalEpisode = runtime.episode;
    } else if (!runtime.done) {
      terminalPauseUntil = 0;
    }
    el("alive").textContent = dead
      ? "Morreu"
      : runtime.done
        ? "Limite atingido"
        : "Viva";
    el("alive").classList.toggle("dead", dead);
    const win = neural.winning_readout || {};
    el("winning").textContent = win.type
      ? `${win.type} · ${win.official_function || "leitura motora"}`
      : "Aguardando a primeira decisão";
    el("phys").innerHTML =
      bar("Saúde", frame.health, "var(--mint)") +
      bar("Fome", frame.hunger, "var(--amber)") +
      bar("Fadiga", frame.fatigue, "var(--blue)") +
      bar("Sono", frame.sleep_debt, "var(--purple)");
    el("survival").innerHTML =
      stat("Passos de vida", number(state.steps_alive ?? displayTick, 0)) +
      stat("Alimentos", number(state.food_eaten, 0)) +
      stat("Recompensa", number(frame.episode_reward, 1));
    el("signals").innerHTML =
      kv("Local", frame.shelter_role) +
      bar("Ameaça", frame.predator_smell, "var(--red)") +
      kv("Sono", state.sleep_phase) +
      (frame.ate
        ? '<p class="mint-text">Alimento consumido neste passo</p>'
        : "");
    const meta = p.observation?.meta || {},
      vision = meta.vision?.predator || {};
    el("perception").innerHTML =
      kv("Predador visível", vision.visible ?? meta.predator_visible) +
      kv("Certeza visual", vision.certainty) +
      kv("Oclusão", vision.occluded) +
      kv("Terreno", state.terrain);
    replaceDetails(
      "memories",
      ["food", "predator", "shelter", "escape"]
        .map((k, i) => {
          const m = state[k + "_memory"];
          const vector = meta.memory_vectors?.[k];
          return `<details><summary>${["Alimento", "Predador", "Abrigo", "Escape"][i]}</summary>${
            m
              ? Object.entries(m)
                  .map(([key, val]) => kv(human(key), val))
                  .join("")
              : '<p class="muted">Sem registro nesta gravação</p>'
          }${vector ? fields(vector, ["dx", "dy"]) : ""}</details>`;
        })
        .join(""),
    );
    el("rewards").innerHTML =
      kv("Última", frame.reward) +
      kv("Acumulada no episódio", frame.episode_reward) +
      Object.entries(frame.reward_components || {})
        .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
        .slice(0, 8)
        .map(([k, v]) => kv(human(k), v))
        .join("");
    el("predator").innerHTML =
      (frame.predators || [])
        .map((pred, i) =>
          kv(`Predador ${i + 1}`, `${human(pred.mode)} · ${pred.x}, ${pred.y}`),
        )
        .join("") +
      fields(state, [
        "predator_contacts",
        "predator_sightings",
        "predator_escapes",
        "shelter_entries",
        "rest_streak",
        "sleep_events",
      ]);
    el("predator-targets").innerHTML = fields(state, [
      "lizard_patrol_target",
      "lizard_wait_target",
    ]);
    replaceDetails(
      "metrics",
      Object.entries(p.metrics || {})
        .map(([k, v]) =>
          typeof v === "object" && v
            ? `<details><summary>${esc(human(k))}</summary>${Object.entries(v)
                .map(([a, b]) => kv(human(a), b))
                .join("")}</details>`
            : kv(human(k), v),
        )
        .join("") || '<p class="muted">Disponível no modo ao vivo</p>',
    );
    const episodeHistory = p.episode_history || [];
    el("episode-averages").innerHTML =
      ["training", "evaluation", "mixed"]
        .map((mode) => {
          const recent = episodeHistory
            .filter(
              (e) =>
                (e.mode || (e.training ? "training" : "evaluation")) === mode,
            )
            .slice(-20);
          if (!recent.length) return "";
          const mean = (key) => {
            const values = recent.map((e) => e[key]).filter(Number.isFinite);
            return values.length
              ? values.reduce((sum, value) => sum + value, 0) / values.length
              : undefined;
          };
        return `<p class="muted">${esc(human(mode))} · média de ${recent.length} ${recent.length === 1 ? "episódio concluído" : "episódios concluídos"}</p>${
            kv("Recompensa por episódio", mean("reward")) +
            kv("Passos por episódio", mean("steps")) +
            kv("Alimentos por episódio", mean("food_eaten"))
          }`;
        })
        .join("") ||
      '<p class="muted">As médias aparecem após o primeiro episódio.</p>';
    el("episodes").innerHTML =
      episodeHistory
        .slice(-8)
        .reverse()
        .map((e) =>
          kv(
            `Ep. ${e.episode + 1} · ${human(e.mode || "Registro")} · ${e.survived ? "sobreviveu ao limite" : "morreu"}`,
            `${e.steps} passos · ${e.food_eaten} alimentos`,
          ),
        )
        .join("") ||
      '<p class="muted">O primeiro episódio está em andamento.</p>';
    el("events").innerHTML = eventMarkup(p.events || frame.events || []);
    const graph = p.connectome || diagnostics.graph || {};
    const adjacency = graph.adjacency_status || p.adjacency_status || "unknown";
    el("provenance").textContent = adjacency.includes("fixture")
      ? "Amostra de teste: IDs e tipos MaleCNS oficiais, conexões artificiais."
      : adjacency.includes("no_synapses")
        ? "Metadados oficiais, sem conexões sinápticas carregadas."
        : adjacency === "unknown"
          ? "A origem do grafo não foi incluída nesta gravação."
          : "Subgrafo de conexões oficiais do MaleCNS";
    el("brain-stats").innerHTML =
      stat("Neurônios", number(graph.n_neurons, 0)) +
      stat("Conexões", number(graph.n_edges, 0)) +
      stat("Atualizações", number(p.learning?.updates, 0));
    el("source").textContent =
      graph.source ||
      p.source ||
      "Consulte o arquivo do grafo usado para gerar esta gravação.";
    el("learning").innerHTML =
      kv(
        "Modo",
        live
          ? p.settings?.training
            ? "Aprendendo"
            : "Avaliação, pesos congelados"
          : "Reprodução de gravação",
      ) +
      fields(p.learning, [
        "updates",
        "learning_rate",
        "readout_delta_norm",
        "td_error",
        "last_reward",
        "training_reward",
        "alive_bonus",
        "survival_reward",
        "cumulative_reward",
      ]);
    const decision = p.decision || {};
    el("actions").innerHTML =
      (decision.actions || Object.keys(diagnostics.readout_scores || {}))
        .map((a, i) =>
          bar(
            human(a),
            decision.policy?.[i],
            a === decision.executed_action ? "var(--mint)" : "#5d7d87",
          ),
        )
        .join("") ||
      '<p class="muted">Disponível após a primeira decisão ao vivo.</p>';
    const top = neural.top_active || diagnostics.graph?.top_active || [];
    el("neural").innerHTML =
      top
        .map(
          (r) =>
            `<tr><td>${esc(r.type)}<small>${esc(r.body_id)}</small></td><td>${number(r.activity, 4)}</td></tr>`,
        )
        .join("") || "<tr><td>Aguardando atividade</td><td>—</td></tr>";
    drawNeural(top);
    el("channels").innerHTML = Object.entries(
      neural.channels || diagnostics.channels || {},
    )
      .map(([k, v]) => kv(human(k), v))
      .join("");
    const history = (
      p.history || frames.slice(0, Number(slider.value) + 1)
    ).filter(
      (row) => row.episode === undefined || row.episode === runtime.episode,
    );
    drawHistory(history);
    drawRewardHistory(history);
    el("checkpoint").textContent =
      runtime.checkpoint_path || "Nenhum cérebro salvo nesta sessão.";
    el("connection").textContent = live
      ? busy
        ? "Processando"
        : "Conectado · local"
      : "Gravação";
    playing = live ? !!runtime.running : playing;
    if (!pendingTransport) requestedRunning = playing;
    el("play").textContent = playing ? "Pausar" : "Iniciar";
    el("play").setAttribute(
      "aria-label",
      playing ? "Pausar simulação" : "Iniciar simulação",
    );
    el("status").textContent = live
      ? `MaleCNS · ${p.settings?.training ? "Aprendizagem ativa" : "Pesos congelados"} · ${number(runtime.total_steps, 0)} passos totais${runtime.done ? " · " + (dead ? "morte registrada" : "limite do episódio atingido") + (playing ? "; próximo episódio em instantes" : "; iniciar continua em outro episódio") : ""}`
      : "Gravação de um episódio · Ajustes de câmera disponíveis · Para aprender, use o modo ao vivo";
  }
  function syncSettings(p) {
    const settings = p.settings || {};
    for (const [id, key] of [
      ["training", "training"],
      ["sample", "sample"],
      ["learning-rate", "learning_rate"],
      ["max-steps", "max_steps"],
      ["food-count", "food_count"],
      ["day-length", "day_length"],
      ["night-length", "night_length"],
    ]) {
      if (settings[key] !== undefined) {
        if (el(id).type === "checkbox") el(id).checked = settings[key];
        else el(id).value = settings[key];
      }
    }
  }
  function command(action, extra = {}) {
    if (!live) return Promise.resolve(null);
    const transport = [
      "play",
      "pause",
      "step",
      "reset",
      "train",
      "load",
    ].includes(action);
    if (transport) {
      pendingTransport++;
      requestedRunning = action === "play";
    }
    pendingCommands++;
    busy = true;
    el("connection").textContent = "Processando";
    const task = commandQueue.then(async () => {
      try {
        const response = await fetch("/api/control", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Session-Token": token,
          },
          body: JSON.stringify({ action, ...extra }),
        });
        const next = await response.json();
        if (!response.ok)
          throw new Error(next.error || `HTTP ${response.status}`);
        packet = next;
        showFrame(next.frame || next.frames?.[0], next);
        return next;
      } catch (error) {
        playing = false;
        el("play").textContent = "Iniciar";
        el("play").setAttribute("aria-label", "Iniciar simulação");
        el("connection").textContent = "Falha na operação";
        el("status").textContent = error.message;
        return null;
      } finally {
        pendingCommands--;
        if (transport) pendingTransport--;
        if (!pendingTransport) requestedRunning = playing;
        busy = pendingCommands > 0;
        if (!busy && el("connection").textContent === "Processando")
          el("connection").textContent = "Conectado · local";
      }
    });
    commandQueue = task;
    return task;
  }

  el("play").onclick = () => {
    if (batch) return;
    if (live) command(requestedRunning ? "pause" : "play");
    else {
      playing = !playing;
      showFrame(frames[Number(slider.value)]);
    }
  };
  el("step").onclick = () => {
    if (batch) return;
    if (live) command("step");
    else {
      playing = false;
      slider.value = Math.min(Number(slider.max), Number(slider.value) + 1);
      showFrame(frames[Number(slider.value)]);
    }
  };
  el("reset").onclick = () => {
    if (batch) return;
    if (live) command("reset");
    else {
      playing = false;
      slider.value = 0;
      showFrame(frames[0]);
    }
  };
  slider.oninput = () => {
    playing = false;
    showFrame(frames[Number(slider.value)]);
  };
  let lastAdvance = 0;
  function advance(now) {
    if (
      playing &&
      !busy &&
      !batch &&
      now >= terminalPauseUntil &&
      now - lastAdvance > 1000 / Number(el("speed").value)
    ) {
      lastAdvance = now;
      if (live) command("tick");
      else {
        const i = Number(slider.value) + 1;
        if (i >= frames.length) {
          playing = false;
          showFrame(frames[Number(slider.value)]);
        } else {
          slider.value = i;
          showFrame(frames[i]);
        }
      }
    }
    requestAnimationFrame(advance);
  }
  requestAnimationFrame(advance);
  document.querySelectorAll("[data-tab]").forEach(
    (btn) =>
      (btn.onclick = () => {
        document.querySelectorAll("[data-tab]").forEach((b) => {
          const selected = b === btn;
          b.classList.toggle("active", selected);
          b.setAttribute("aria-selected", String(selected));
          el("panel-" + b.dataset.tab).hidden = !selected;
        });
      }),
  );
  for (const mode of ["orbit", "follow", "top"])
    el(mode).onclick = () => {
      world?.setCamera(mode);
      for (const m of ["orbit", "follow", "top"])
        el(m).classList.toggle("active", m === mode);
    };
  for (const [id, name] of [
    ["show-trail", "trail"],
    ["show-senses", "senses"],
    ["show-grid", "grid"],
    ["show-roof", "roof"],
    ["show-shadows", "shadows"],
  ])
    el(id).onchange = () => world?.setOption(name, el(id).checked);
  el("exposure").oninput = () =>
    world?.setOption("exposure", el("exposure").value);
  el("apply-learning").onclick = async () => {
    const p = await command("settings", {
      settings: {
        training: el("training").checked,
        sample: el("sample").checked,
        learning_rate: Number(el("learning-rate").value),
      },
    });
    if (p) syncSettings(p);
  };
  el("apply-world").onclick = async () => {
    const p = await command("settings", {
      settings: {
        max_steps: Number(el("max-steps").value),
        food_count: Number(el("food-count").value),
        day_length: Number(el("day-length").value),
        night_length: Number(el("night-length").value),
      },
    });
    if (p) syncSettings(p);
  };
  el("save").onclick = () => command("save");
  el("load").onclick = async () => {
    const p = await command("load");
    if (p) syncSettings(p);
  };
  const mutationButtons = [
    "play",
    "step",
    "reset",
    "apply-learning",
    "apply-world",
    "save",
    "load",
    "train",
  ];
  el("train").onclick = async () => {
    if (batch || !live) return;
    batch = true;
    cancelBatch = false;
    mutationButtons.forEach((id) => (el(id).disabled = true));
    el("stop-training").disabled = false;
    let completed = 0;
    try {
      for (let i = 0; i < 10 && !cancelBatch; i++) {
        el("training-progress").textContent =
          `Treinando episódio ${i + 1} de 10…`;
        const p = await command("train", { episodes: 1 });
        if (!p) break;
        completed++;
        syncSettings(p);
      }
      el("training-progress").textContent =
        `${completed} episódios concluídos. ${cancelBatch ? "Lote interrompido." : completed === 10 ? "Pesos preservados." : "Lote encerrado após falha; verifique o status."}`;
    } finally {
      batch = false;
      mutationButtons.forEach((id) => (el(id).disabled = false));
      el("stop-training").disabled = true;
    }
  };
  el("stop-training").onclick = () => {
    cancelBatch = true;
    el("training-progress").textContent =
      "Interrompendo ao concluir o episódio atual…";
  };
  if (!live) {
    el("training").checked = false;
    el("sample").checked = false;
    el("offline-note").hidden = false;
    for (const id of [
      "training",
      "sample",
      "learning-rate",
      "max-steps",
      "food-count",
      "day-length",
      "night-length",
      "apply-learning",
      "apply-world",
      "train",
      "save",
      "load",
    ])
      el(id).disabled = true;
  }
  syncSettings(packet);
  showFrame(packet.frame || frames[0]);
})();
