"""Self-contained Plotly.js HTML for the experimental MaleCNS activity HUD."""

from __future__ import annotations

import json
from typing import Any, Mapping

_PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"

_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>BIONG MaleCNS viewer (experimental)</title>
  <script src="__PLOTLY_CDN__"></script>
  <style>
    :root {
      --bg: #070b14;
      --panel: #101826;
      --ink: #e8f1ff;
      --muted: #8aa0bf;
      --cyan: #39d7ff;
      --magenta: #ff4d9a;
      --amber: #ffc857;
      --line: #1c2a40;
    }
    * { box-sizing: border-box; }
    html, body { margin: 0; height: 100%; background: var(--bg); color: var(--ink);
      font-family: "Avenir Next", "Segoe UI", sans-serif; }
    .shell { display: grid; grid-template-columns: minmax(0, 1.7fr) minmax(320px, 0.9fr);
      min-height: 100%; }
    header { padding: 16px 20px 8px; }
    h1 { margin: 0; font-size: 1.15rem; letter-spacing: 0.04em; }
    .sub { color: var(--muted); font-size: 0.82rem; margin-top: 6px; line-height: 1.4; }
    .stats { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
    .pill { border: 1px solid var(--line); background: #0d1624; border-radius: 999px;
      padding: 3px 10px; font-size: 0.72rem; color: var(--muted); }
    .pill b { color: var(--ink); font-weight: 600; }
    .hud { border-left: 1px solid var(--line); background: linear-gradient(180deg, #0c1320, #0a101a);
      padding: 16px; overflow: auto; }
    .card { background: var(--panel); border: 1px solid var(--line); border-radius: 12px;
      padding: 12px 14px; margin-bottom: 12px; }
    .kicker { color: var(--cyan); font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase; }
    .action { font-size: 1.6rem; font-weight: 700; margin: 6px 0 2px; color: var(--amber); }
    .bar { display: grid; grid-template-columns: 132px 1fr 42px; gap: 8px; align-items: center;
      margin: 5px 0; font-size: 0.78rem; }
    .maprow { display: grid; grid-template-columns: 118px 1fr; gap: 8px; margin: 4px 0;
      font-size: 0.74rem; }
    .track { height: 7px; background: #1b2738; border-radius: 99px; overflow: hidden; }
    .fill { height: 100%; background: linear-gradient(90deg, var(--cyan), var(--magenta)); width: 0; }
    .stage-wrap { height: calc(100vh - 148px); display: grid; grid-template-rows: minmax(0, 1fr) 168px; }
    #stage { height: 100%; }
    #plane { height: 168px; border-top: 1px solid var(--line); }
    table { width: 100%; border-collapse: collapse; font-size: 0.78rem; }
    td, th { padding: 4px 0; border-bottom: 1px solid #1a2535; text-align: left; }
    .legend span { display: inline-block; margin-right: 10px; font-size: 0.75rem; color: var(--muted); }
    .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 5px; }
    .warn { color: var(--amber); font-size: 0.75rem; line-height: 1.35; }
    .controls { display: flex; gap: 8px; align-items: center; padding: 0 20px 12px; }
    button, input[type=range] { accent-color: var(--cyan); }
    button { background: #173044; color: var(--ink); border: 1px solid #2a4a63; border-radius: 8px;
      padding: 6px 12px; cursor: pointer; }
  </style>
</head>
<body>
  <div class="shell">
    <main>
      <header>
        <h1>MaleCNS retained graph · experimental spider policy</h1>
        <div class="sub">NeuroCraft-like inspectability: ecology channels stimulate mapped neurons,
        a retained-graph step runs, engineered readouts become BIONG actions.
        Wiring map ≠ uploaded mind. Spider body ≠ fly body.</div>
        <div class="stats" id="stats"></div>
      </header>
      <div class="controls">
        <button id="play" type="button">Play</button>
        <input id="slider" type="range" min="0" max="0" value="0" />
        <span id="ticklabel">tick 0</span>
        <span class="legend">
          <span><i class="dot" style="background:#39d7ff"></i>sensory</span>
          <span><i class="dot" style="background:#ffc857"></i>both</span>
          <span><i class="dot" style="background:#ff4d9a"></i>readout</span>
        </span>
      </div>
      <div class="stage-wrap">
        <div id="stage"></div>
        <div id="plane"></div>
      </div>
    </main>
    <aside class="hud">
      <div class="card">
        <div class="kicker">Chosen action</div>
        <div class="action" id="action">—</div>
        <div class="sub" id="winning">engineered readout</div>
      </div>
      <div class="card">
        <div class="kicker">BIONG ecology channels</div>
        <div id="channels"></div>
      </div>
      <div class="card">
        <div class="kicker">Engineered mapping labels</div>
        <div id="maps"></div>
      </div>
      <div class="card">
        <div class="kicker">Stimulated this tick</div>
        <table><thead><tr><th>type</th><th>channel</th><th>stim</th></tr></thead>
        <tbody id="stim"></tbody></table>
      </div>
      <div class="card">
        <div class="kicker">Top active neurons</div>
        <table><thead><tr><th>type</th><th>id</th><th>act</th></tr></thead>
        <tbody id="top"></tbody></table>
      </div>
      <div class="card">
        <div class="kicker">Layout</div>
        <div class="warn" id="layout"></div>
      </div>
      <div class="card">
        <div class="kicker">Mapping status</div>
        <div class="sub">Assignments are engineered hypotheses over official MaleCNS types.
        Highlighted rings mark stimulated sensory neurons and motor-ish readouts.</div>
      </div>
    </aside>
  </div>
  <script>
  const DATA = __DATA__;
  const roleColor = {sensory: "#39d7ff", both: "#ffc857", readout: "#ff4d9a", intermediate: "#7f93b0"};
  const neurons = DATA.neurons;
  const edges = DATA.edges;
  const frames = DATA.frames;
  const cmax = Number(DATA.activity_cmax) || 0.7;
  const slider = document.getElementById("slider");
  slider.max = Math.max(0, frames.length - 1);
  const colorscale = [[0, "#1a2a40"], [0.25, "#1f6feb"], [0.55, "#39d7ff"], [0.8, "#ffc857"], [1, "#ff4d9a"]];

  function hoverText(n, i, frame) {
    return `<b>${n.type}</b> · ${n.body_id}<br>${n.function || "unspecified"}<br>role ${n.role}`
      + `<br>map: ${n.label}<br>activity ${frame.activity[i].toFixed(3)} · stim ${frame.stim[i].toFixed(3)}`;
  }

  function edgeTrace(frame) {
    const x = [], y = [], z = [];
    const intens = [];
    for (const edge of edges) {
      const a = Math.abs(frame.activity[edge.i] || 0);
      const b = Math.abs(frame.activity[edge.j] || 0);
      const w = Math.min(1, (a + b) / Math.max(cmax, 1e-6) * 0.9 + 0.18);
      x.push(neurons[edge.i].x, neurons[edge.j].x, null);
      y.push(neurons[edge.i].y, neurons[edge.j].y, null);
      z.push(neurons[edge.i].z, neurons[edge.j].z, null);
      intens.push(w, w, 0);
    }
    return {
      type: "scatter3d", mode: "lines", x, y, z,
      line: {color: intens, colorscale: [[0, "rgba(57,215,255,0.12)"], [1, "rgba(255,77,154,0.95)"]], width: 6},
      hoverinfo: "skip", name: "synapses"
    };
  }

  function glowTrace(frame) {
    const keep = neurons.map((n, i) => (frame.stim[i] > 0.05 || n.role === "readout" || n.role === "both"));
    return {
      type: "scatter3d", mode: "markers",
      x: neurons.filter((_, i) => keep[i]).map(n => n.x),
      y: neurons.filter((_, i) => keep[i]).map(n => n.y),
      z: neurons.filter((_, i) => keep[i]).map(n => n.z),
      hoverinfo: "skip",
      marker: {
        size: neurons.map((n, i) => 22 + 16 * Math.abs(frame.activity[i] || 0)).filter((_, i) => keep[i]),
        color: neurons.map((n, i) => frame.stim[i] > 0.05 ? "rgba(57,215,255,0.22)" : "rgba(255,77,154,0.18)").filter((_, i) => keep[i]),
        opacity: 0.55
      },
      name: "highlights"
    };
  }

  function nodeTrace(frame) {
    const activity = frame.activity;
    const stim = frame.stim;
    return {
      type: "scatter3d", mode: "markers+text",
      x: neurons.map(n => n.x),
      y: neurons.map(n => n.y),
      z: neurons.map(n => n.z),
      text: neurons.map((n, i) => (n.role === "intermediate" && stim[i] <= 0.05) ? "" : n.type),
      textposition: "top center",
      textfont: {color: "#d7e6ff", size: 10},
      hovertext: neurons.map((n, i) => hoverText(n, i, frame)),
      hoverinfo: "text",
      marker: {
        size: neurons.map((n, i) => 13 + 20 * Math.abs(activity[i] || 0) + (stim[i] > 0.05 ? 5 : 0)),
        color: activity,
        cmin: 0, cmax: cmax,
        colorscale,
        colorbar: {title: {text: "activity", font: {color: "#8aa0bf", size: 11}},
          tickfont: {color: "#8aa0bf", size: 10}, bgcolor: "rgba(7,11,20,0.4)",
          outlinecolor: "#1c2a40", thickness: 12, len: 0.42, y: 0.78},
        line: {
          width: 3,
          color: neurons.map((n, i) => stim[i] > 0.05 ? "#39d7ff" : (n.role === "readout" ? "#ff4d9a" : roleColor[n.role] || "#7f93b0"))
        },
        opacity: 0.98
      },
      name: "neurons"
    };
  }

  function planeTraces(frame) {
    const z = frames.map((_, t) => neurons.map((__, i) => Number((frames[t].activity || [])[i] || 0)));
    const heatmap = {
      type: "heatmap", x: neurons.map(n => n.type), y: frames.map(f => f.tick),
      z, colorscale, zmin: 0, zmax: cmax, showscale: false, hoverinfo: "x+y+z", name: "history"
    };
    const cursor = {
      type: "scatter", mode: "markers",
      x: neurons.map(n => n.type),
      y: neurons.map(() => frame.tick),
      marker: {size: 9, color: "#ffc857", symbol: "line-ew-open", line: {width: 2, color: "#ffc857"}},
      hoverinfo: "skip", name: "cursor"
    };
    return [heatmap, cursor];
  }

  function renderHud(frame) {
    document.getElementById("ticklabel").textContent = "tick " + frame.tick;
    document.getElementById("action").textContent = frame.action || "—";
    const win = frame.winning_readout || {};
    document.getElementById("winning").textContent =
      (win.type || "readout") + (win.official_function ? " · " + win.official_function : "");
    const ch = frame.channels || {};
    document.getElementById("channels").innerHTML = Object.keys(ch).map(name => {
      const v = Math.max(0, Math.min(1, Number(ch[name]) || 0));
      return `<div class="bar"><div>${name}</div><div class="track"><div class="fill" style="width:${(v*100).toFixed(1)}%"></div></div><div>${v.toFixed(2)}</div></div>`;
    }).join("");
    const ranked = neurons.map((n, i) => ({n, a: Math.abs(frame.activity[i] || 0)}))
      .sort((p, q) => q.a - p.a).slice(0, 6);
    document.getElementById("top").innerHTML = ranked.map(row =>
      `<tr><td>${row.n.type}</td><td>${row.n.body_id}</td><td>${row.a.toFixed(3)}</td></tr>`
    ).join("");
    document.getElementById("layout").textContent = DATA.layout_status + " — " + DATA.layout_notes;
    const maps = DATA.mapping_table || [];
    document.getElementById("maps").innerHTML = maps.slice(0, 16).map(row => {
      const target = row.channel || row.action;
      const typ = (row.types || []).join(", ");
      return `<div class="maprow"><div>${target}</div><div class="sub">${typ} · ${row.official_function || ""}</div></div>`;
    }).join("");
    const stimRows = neurons.map((n, i) => ({n, s: Number(frame.stim[i] || 0)}))
      .filter(row => row.s > 0.02)
      .sort((a, b) => b.s - a.s)
      .slice(0, 6);
    document.getElementById("stim").innerHTML = (stimRows.length ? stimRows : [{n: {type: "—", label: ""}, s: 0}]).map(row =>
      `<tr><td>${row.n.type}</td><td>${row.n.label || ""}</td><td>${row.s.toFixed(3)}</td></tr>`
    ).join("");
    document.getElementById("stats").innerHTML = [
      ["dataset", DATA.dataset || "male-cns:v1.0"],
      ["neurons", String(neurons.length)],
      ["edges", String(edges.length)],
      ["ticks", String(frames.length)],
      ["layout", DATA.layout_status || ""],
    ].map(([k, v]) => `<span class="pill">${k} <b>${v}</b></span>`).join("");
  }

  function draw(idx) {
    const frame = frames[idx] || frames[0];
    if (!frame) return;
    Plotly.react("stage", [edgeTrace(frame), glowTrace(frame), nodeTrace(frame)], {
      paper_bgcolor: "#070b14",
      plot_bgcolor: "#070b14",
      showlegend: false,
      margin: {l: 0, r: 0, t: 8, b: 0},
      scene: {
        bgcolor: "#070b14",
        aspectmode: "data",
        xaxis: {title: (DATA.layout_axis_labels || ["X"])[0], color: "#8aa0bf", gridcolor: "#1c2a40", zeroline: false},
        yaxis: {title: (DATA.layout_axis_labels || ["Y"])[1], color: "#8aa0bf", gridcolor: "#1c2a40", zeroline: false},
        zaxis: {title: (DATA.layout_axis_labels || ["Z"])[2], color: "#8aa0bf", gridcolor: "#1c2a40", zeroline: false},
        camera: {eye: {x: 1.35, y: 1.05, z: 0.75}}
      }
    }, {displaylogo: false, responsive: true});
    Plotly.react("plane", planeTraces(frame), {
      paper_bgcolor: "#070b14",
      plot_bgcolor: "#0a101a",
      showlegend: false,
      margin: {l: 42, r: 16, t: 18, b: 48},
      title: {text: "activity over ticks (2D companion)", font: {color: "#8aa0bf", size: 11}, x: 0.01, xanchor: "left"},
      xaxis: {tickfont: {color: "#8aa0bf", size: 9}, tickangle: -35, gridcolor: "#1c2a40", color: "#8aa0bf"},
      yaxis: {tickfont: {color: "#8aa0bf", size: 10}, gridcolor: "#1c2a40", color: "#8aa0bf", autorange: "reversed"}
    }, {displaylogo: false, responsive: true});
    renderHud(frame);
  }

  slider.addEventListener("input", () => draw(Number(slider.value)));
  let timer = null;
  document.getElementById("play").addEventListener("click", () => {
    const btn = document.getElementById("play");
    if (timer) { clearInterval(timer); timer = null; btn.textContent = "Play"; return; }
    btn.textContent = "Pause";
    timer = setInterval(() => {
      const next = (Number(slider.value) + 1) % frames.length;
      slider.value = String(next);
      draw(next);
    }, 420);
  });
  draw(0);
  </script>
</body>
</html>
"""


def render_viewer_html(payload: Mapping[str, Any]) -> str:
    data = json.dumps(payload, separators=(",", ":"))
    return (
        _HTML.replace("__PLOTLY_CDN__", _PLOTLY_CDN)
        .replace("__DATA__", data)
    )
