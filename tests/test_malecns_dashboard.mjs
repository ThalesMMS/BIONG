import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = readFileSync(
  new URL(
    "../spider_cortex_sim/malecns/scene_assets/dashboard.js",
    import.meta.url,
  ),
  "utf8",
);
const flush = () => new Promise((resolve) => setImmediate(resolve));

function initialPacket(running = false) {
  return {
    map: { width: 2, height: 2, cells: [] },
    runtime: {
      live: true,
      running,
      episode: 0,
      total_steps: 1,
      token: "test-token",
    },
    frame: {
      tick: 1,
      action: "STAY",
      health: 1,
      hunger: 0.2,
      fatigue: 0.3,
      sleep_debt: 0.1,
      spider: { x: 0, y: 0 },
    },
    state: {
      rest_streak: 4,
      sleep_phase: "RESTING",
      food_eaten: 2,
      food_memory: { target: [1, 0], age: 2 },
    },
    settings: {
      training: true,
      sample: true,
      learning_rate: 0.01,
      food_count: 4,
      max_steps: 100,
      day_length: 18,
      night_length: 12,
    },
    events: [
      { name: "predator_contact", payload: { damage: 0.1, health: 0.9 } },
    ],
  };
}

function loadUI(data = initialPacket()) {
  const elements = new Map(),
    requests = [],
    animation = [],
    drawings = new Map();
  function element(id) {
    if (elements.has(id)) return elements.get(id);
    let html = "",
      details = [];
    const drawing = [];
    drawings.set(id, drawing);
    const context2d = new Proxy(
      {},
      {
        get:
          (_target, method) =>
          (...args) =>
            drawing.push({ method, args }),
      },
    );
    const value = {
      value: id === "speed" ? "4" : "0",
      checked: false,
      disabled: false,
      textContent: "",
      type: ["training", "sample"].includes(id) ? "checkbox" : "number",
      width: 640,
      height: 160,
      classList: { toggle() {} },
      setAttribute() {},
      getContext: () => context2d,
      querySelectorAll: (selector) =>
        selector === "details[open]" ? details.filter((d) => d.open) : details,
      get innerHTML() {
        return html;
      },
      set innerHTML(value) {
        html = value;
        details = [
          ...value.matchAll(/<details><summary>(.*?)<\/summary>/g),
        ].map((match) => ({
          open: false,
          querySelector: () => ({ textContent: match[1] }),
        }));
      },
    };
    elements.set(id, value);
    return value;
  }
  vm.runInNewContext(source, {
    DATA: data,
    console,
    performance: { now: () => 2000 },
    document: { getElementById: element, querySelectorAll: () => [] },
    createEcologyScene: () => ({ apply() {}, setCamera() {}, setOption() {} }),
    requestAnimationFrame: (callback) => animation.push(callback),
    fetch: (_url, options) =>
      new Promise((resolve) =>
        requests.push({ command: JSON.parse(options.body), resolve }),
      ),
  });
  return {
    el: element,
    requests,
    drawings,
    advance: (time) => animation.shift()(time),
    respond(index, packet, ok = true) {
      requests[index].resolve({ ok, json: async () => packet });
    },
  };
}

test("pause, settings and save wait for an in-flight tick without dropping user commands", async () => {
  const data = initialPacket(true),
    ui = loadUI(data);
  ui.advance(1000);
  await flush();
  ui.el("play").onclick();
  ui.el("food-count").value = "8";
  const settings = ui.el("apply-world").onclick();
  ui.el("save").onclick();
  await flush();
  assert.equal(ui.requests.length, 1);
  ui.respond(0, data);
  await flush();
  assert.equal(ui.requests[1].command.action, "pause");
  const paused = { ...data, runtime: { ...data.runtime, running: false } };
  ui.respond(1, paused);
  await flush();
  assert.equal(ui.requests[2].command.settings.food_count, 8);
  ui.respond(2, paused);
  await settings;
  await flush();
  ui.respond(3, paused);
  await flush();
  assert.deepEqual(
    ui.requests.map((r) => r.command.action),
    ["tick", "pause", "settings", "save"],
  );
  assert.equal(ui.el("play").textContent, "Iniciar");
});

test("rapid play toggles retain their intended order even before the first response", async () => {
  const data = initialPacket(),
    ui = loadUI(data);
  ui.el("play").onclick();
  ui.el("play").onclick();
  await flush();
  ui.respond(0, { ...data, runtime: { ...data.runtime, running: true } });
  await flush();
  assert.deepEqual(
    ui.requests.map((r) => r.command.action),
    ["play", "pause"],
  );
  ui.respond(1, data);
  await flush();
});

test("a failed tick does not turn a queued pause into play", async () => {
  const data = initialPacket(true),
    ui = loadUI(data);
  ui.advance(1000);
  await flush();
  ui.el("play").onclick();
  ui.respond(0, { error: "Failed tick" }, false);
  await flush();
  assert.equal(ui.requests[1].command.action, "pause");
  ui.respond(1, { ...data, runtime: { ...data.runtime, running: false } });
  await flush();
});

test("death remains visible before the next automatic episode and disclosures stay open", async () => {
  const data = initialPacket(true),
    ui = loadUI(data);
  ui.el("memories").querySelectorAll("details")[0].open = true;
  ui.advance(1000);
  await flush();
  ui.respond(0, {
    ...data,
    frame: { ...data.frame, health: 0 },
    runtime: { ...data.runtime, done: true, terminal_reason: "death" },
  });
  await flush();
  assert.equal(ui.el("alive").textContent, "Morreu");
  assert.equal(ui.el("memories").querySelectorAll("details")[0].open, true);
  assert.match(ui.el("predator").innerHTML, /Passos consecutivos em repouso/);
  assert.match(ui.el("signals").innerHTML, /Em repouso/);
  assert.match(ui.el("events").innerHTML, /Contato com predador/);
  assert.doesNotMatch(ui.el("events").innerHTML, /\{"name"|"payload"/);
  ui.advance(3000);
  await flush();
  assert.equal(ui.requests.length, 1);
  ui.advance(3600);
  await flush();
  assert.equal(ui.requests.length, 2);
  ui.respond(1, { ...data, runtime: { ...data.runtime, episode: 1 } });
  await flush();
});

test("recording controls display each selected frame telemetry and perform no mutation", () => {
  const data = initialPacket();
  delete data.runtime;
  delete data.frame;
  delete data.state;
  data.frames = [
    {
      tick: 0,
      world_tick: 1,
      health: 1,
      spider: { x: 0, y: 0 },
      state: { sleep_phase: "AWAKE" },
      reward: 0.1,
    },
    {
      tick: 1,
      world_tick: 2,
      health: 0.9,
      spider: { x: 1, y: 0 },
      state: { sleep_phase: "DEEP_SLEEP" },
      reward: 0.8,
      decision: { actions: ["STAY"], policy: [1], executed_action: "STAY" },
    },
  ];
  const ui = loadUI(data);
  ui.el("slider").value = "1";
  ui.el("slider").oninput();
  assert.match(ui.el("signals").innerHTML, /Sono profundo/);
  assert.match(ui.el("actions").innerHTML, /100%/);
  assert.match(ui.el("rewards").innerHTML, /0,800/);
  assert.equal(ui.el("ticklabel").textContent, "Passo 2");
  assert.equal(ui.requests.length, 0);
  assert.equal(ui.el("apply-world").disabled, true);
  assert.match(
    ui.el("reward-range").textContent,
    /2 passos.*mínima 0,10.*máxima 0,80/,
  );
  ui.el("slider").value = "0";
  ui.el("slider").oninput();
  assert.match(ui.el("reward-range").textContent, /1 passo.*máxima 0,10/);
});

test("dashboard shows observed memory vectors and predator targets from the selected state", () => {
  const data = initialPacket();
  data.state.lizard_patrol_target = [3, 4];
  data.state.lizard_wait_target = [5, 6];
  data.observation = {
    meta: { memory_vectors: { food: { dx: -0.5, dy: 0.25 } } },
  };
  const ui = loadUI(data);
  assert.match(
    ui.el("memories").innerHTML,
    /Direção lembrada · horizontal.*-0,500/,
  );
  assert.match(
    ui.el("memories").innerHTML,
    /Direção lembrada · vertical.*0,250/,
  );
  assert.match(
    ui.el("predator-targets").innerHTML,
    /Alvo de patrulha.*3,00, 4,00/,
  );
  assert.match(
    ui.el("predator-targets").innerHTML,
    /Alvo de espera.*5,00, 6,00/,
  );
});

test("reward history uses the current episode and keeps negative rewards below zero", () => {
  const data = initialPacket();
  data.runtime.episode = 1;
  data.history = [
    { episode: 0, reward: 100 },
    { episode: 1, reward: -2 },
    { episode: 1, reward: 0.5 },
  ];
  const ui = loadUI(data);
  assert.match(
    ui.el("reward-range").textContent,
    /2 passos.*mínima -2,00.*máxima 0,50/,
  );
  const path = ui.drawings
    .get("reward-history")
    .filter(({ method }) => ["moveTo", "lineTo"].includes(method));
  assert.equal(path.length, 4);
  assert.ok(
    path[2].args[1] > path[0].args[1],
    "negative reward is below the zero line",
  );
  assert.ok(
    path[3].args[1] < path[0].args[1],
    "positive reward is above the zero line",
  );
});

test("recent episode means keep training, evaluation and mixed episodes separate", () => {
  const data = initialPacket();
  data.episode_history = [
    { episode: 0, mode: "training", reward: 2, steps: 10, food_eaten: 1 },
    { episode: 1, mode: "evaluation", reward: -8, steps: 20, food_eaten: 0 },
    { episode: 2, mode: "training", reward: 4, steps: 30, food_eaten: 3 },
    { episode: 3, mode: "mixed", reward: 100, steps: 40, food_eaten: 2 },
  ];
  const ui = loadUI(data);
  const averages = ui.el("episode-averages").innerHTML;
  assert.match(
    averages,
    /Treino · média de 2 episódios concluídos.*Recompensa por episódio.*>3<.*Passos por episódio.*>20<.*Alimentos por episódio.*>2</,
  );
  assert.match(
    averages,
    /Avaliação · média de 1 episódio concluído.*Recompensa por episódio.*>-8</,
  );
  assert.match(
    averages,
    /Treino e avaliação · média de 1 episódio concluído.*Recompensa por episódio.*>100</,
  );
});
